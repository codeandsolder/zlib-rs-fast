use super::{
    GpuBatch, GpuMatchError, GpuMatchTable, GpuTranscodeOptions, GpuTranscodeResult, InputLayout,
    MAX_MATCH, PreparedGpuInput, ResidentSchedule, SearchGeometry, WORKGROUP_SIZE,
};
use core::fmt::Write as _;
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
        ValidAsZeroBits,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
pub(in crate::deflate) use resident::DEFAULT_WINDOW;
use std::sync::Arc;

mod admission;
use admission::{Capacity, CreationFailure, Pool};

pub(super) struct CudaBackend {
    stream: Arc<CudaStream>,
    geometry: SearchGeometry,
    packed: CudaFunction,
    aligned: CudaFunction,
    expand: CudaFunction,
    pool: Arc<Pool<Resource>>,
    resident: Option<Box<resident::ResidentPool>>,
}

// Derive element widths from the owning field declaration. A new field
// requires a named bound in every non-initial layout, rather than silently
// disappearing from a manually maintained byte sum.
macro_rules! scratch_bounds {
    (; $($field:ident : $ty:ty = $initial:expr),+) => {};
    ($name:ident; $($field:ident : $ty:ty = $initial:expr),+) => {
        #[derive(Clone, Copy, Debug)]
        struct $name { $($field: usize),+ }
        impl $name {
            const INITIAL: Self = Self { $($field: $initial),+ };
            fn bytes(self) -> Result<usize, GpuMatchError> {
                $crate::deflate::gpu_match::cuda::sum_allocation_bytes([
                    $($crate::deflate::gpu_match::cuda::allocation_bytes(self.$field.max($initial), core::mem::size_of::<$ty>())),+
                ])
            }
        }
    };
}

macro_rules! scratch_set {
    ($vis:vis struct $name:ident {
        $(nested { $($nested:ident : $nested_ty:ty),+ $(,)? })?
        buffers { $($field_vis:vis $field:ident : $ty:ty = $initial:expr),+ $(,)? }
    } $(bounds $bounds:ident)?) => {
        $vis struct $name {
            $($($nested: $nested_ty,)+)?
            $($field_vis $field: $crate::deflate::gpu_match::cuda::Scratch<$ty>),+
        }
        impl $name {
            $vis const fn empty() -> Self {
                Self {
                    $($($nested: <$nested_ty>::empty(),)+)?
                    $($field: $crate::deflate::gpu_match::cuda::Scratch::empty()),+
                }
            }
            $vis fn initialize(&mut self, stream: &Arc<CudaStream>) -> Result<(), GpuMatchError> {
                $($(self.$nested.initialize(stream)?;)+)?
                $(self.$field.initialize(stream, $initial)?;)+
                Ok(())
            }
            $vis fn discard_all(&mut self) -> Result<(), GpuMatchError> {
                let mut retirement = $crate::deflate::gpu_match::cuda::Retirement::default();
                $($(retirement.record(self.$nested.discard_all());)+)?
                $(retirement.record(self.$field.discard());)+
                retirement.check()
            }
            #[cfg(test)]
            $vis fn allocated_bytes(&self) -> usize {
                0 $($(+ self.$nested.allocated_bytes())+)? $(+ self.$field.allocated_bytes())+
            }
        }
        scratch_bounds! { $($bounds)?; $($field: $ty = $initial),+ }
    };
}

const INFLATE_INDEX_TILE_BITS: usize = 512;
const INFLATE_INDEX_MAX_TOKEN_BITS: usize = 48;

mod resident;

scratch_set! {
    struct Workspace {
        buffers {
            input: u32 = 1,
            aligned_input: u32 = 1,
            predecessors: u32 = 1,
            results: u32 = 1,
        }
    } bounds DenseBounds
}

/// Record the first cleanup failure, retaining its typed cause for subsequent
/// requests. A resource whose retirement cannot be confirmed is not reusable.
#[derive(Default)]
struct Retirement {
    error: Option<Arc<GpuMatchError>>,
}

impl Retirement {
    const fn is_healthy(&self) -> bool {
        self.error.is_none()
    }

    fn check(&self) -> Result<(), GpuMatchError> {
        if let Some(error) = &self.error {
            return Err(GpuMatchError::caused_by(
                "CUDA workspace retirement failed",
                Arc::clone(error),
            ));
        }
        Ok(())
    }

    fn record(&mut self, result: Result<(), GpuMatchError>) {
        if let Err(error) = result
            && self.error.is_none()
        {
            self.error = Some(Arc::new(error));
        }
    }
}

/// Bind the owning context on the retirement thread, drop the allocation(s),
/// and wait for queued frees. No extra synchronization on the success path.
fn retire_workspace(
    stream: &CudaStream,
    discard: impl FnOnce() -> Result<(), GpuMatchError>,
) -> Result<(), GpuMatchError> {
    let deferred = stream.context().check_err().map_err(failure);
    let bind = stream.context().bind_to_thread().map_err(failure);
    let retired = discard();
    let completion = stream.synchronize().map_err(failure);
    deferred.and(bind).and(retired).and(completion)
}

fn failure(error: impl core::error::Error + Send + Sync + 'static) -> GpuMatchError {
    GpuMatchError::caused_by("CUDA match search", error)
}

// Small allocations still grow geometrically. Large allocations use
// eight steps per power-of-two interval so adding a history halo does
// not double a large window's capacity.
fn allocation_capacity(len: usize) -> Result<usize, GpuMatchError> {
    let len = len.max(1);
    let power = len
        .checked_next_power_of_two()
        .ok_or_else(allocation_overflow)?;
    len.checked_next_multiple_of((power / 8).max(1))
        .ok_or_else(allocation_overflow)
}

fn allocation_bytes(len: usize, width: usize) -> Result<usize, GpuMatchError> {
    allocation_capacity(len)?
        .checked_mul(width)
        .ok_or_else(allocation_overflow)
}

fn sum_allocation_bytes<const N: usize>(
    sizes: [Result<usize, GpuMatchError>; N],
) -> Result<usize, GpuMatchError> {
    sizes.into_iter().try_fold(0usize, |total, size| {
        total.checked_add(size?).ok_or_else(allocation_overflow)
    })
}

fn allocation_overflow() -> GpuMatchError {
    GpuMatchError::Message("CUDA scratch allocation size overflow".into())
}

// Every scratch allocation belongs to exactly one stream. Growth discards
// contents: all subsequent reads are preceded by a complete write or zeroing.
// Retire the old allocation before requesting its replacement, so queued
// frees and allocations are ordered on the same stream. A failed allocation
// leaves the slot empty; a failed zeroing retains the allocation for cleanup.
// In either case the enclosing operation retires the workspace.
struct Scratch<T> {
    allocation: Option<CudaSlice<T>>,
    retirement: Retirement,
}

impl<T: DeviceRepr + ValidAsZeroBits> Scratch<T> {
    const fn empty() -> Self {
        Self {
            allocation: None,
            retirement: Retirement { error: None },
        }
    }

    fn initialize(&mut self, stream: &Arc<CudaStream>, len: usize) -> Result<(), GpuMatchError> {
        self.retirement.check()?;
        if self.allocation.is_none() {
            self.allocate_zeroed(stream, len)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.allocation.as_ref().map_or(0, CudaSlice::num_bytes)
    }

    fn read(&self) -> Result<&CudaSlice<T>, GpuMatchError> {
        self.allocation.as_ref().ok_or_else(missing_scratch)
    }

    fn write(&mut self) -> Result<&mut CudaSlice<T>, GpuMatchError> {
        self.allocation.as_mut().ok_or_else(missing_scratch)
    }

    fn reserve(&mut self, len: usize) -> Result<(), GpuMatchError> {
        let buffer = self.read()?;
        if buffer.len() >= len {
            return Ok(());
        }
        let capacity = allocation_capacity(len)?;
        capacity
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        let stream = Arc::clone(buffer.stream());
        self.discard()?;
        self.allocate_zeroed(&stream, capacity)
    }

    #[expect(
        unsafe_code,
        reason = "the scratch owner retains an uninitialized allocation until zeroing succeeds"
    )]
    fn allocate_zeroed(
        &mut self,
        stream: &Arc<CudaStream>,
        capacity: usize,
    ) -> Result<(), GpuMatchError> {
        // SAFETY: this new allocation is immediately installed in the
        // exclusive owner, then zeroed on its own stream before any use.
        // If zeroing fails, the enclosing lease retires the allocation.
        self.allocation = Some(unsafe { stream.alloc(capacity) }.map_err(failure)?);
        stream.memset_zeros(self.write()?).map_err(failure)
    }

    #[expect(
        unsafe_code,
        reason = "fallible retirement of exclusively stream-owned CUDA allocations"
    )]
    fn discard(&mut self) -> Result<(), GpuMatchError> {
        self.retirement.check()?;
        let Some(buffer) = self.allocation.as_ref() else {
            return Ok(());
        };
        let stream = Arc::clone(buffer.stream());
        stream.context().bind_to_thread().map_err(failure)?;
        let asynchronous = stream.context().has_async_alloc();
        if !asynchronous {
            stream.synchronize().map_err(failure)?;
        }
        let buffer = self.allocation.take().ok_or_else(missing_scratch)?;
        let pointer = buffer.leak();
        // SAFETY: leak transfers sole ownership of the original allocation.
        // Event tracking is disabled in this private backend; all uses and
        // allocation/free commands are on its original stream. Synchronous
        // allocations were synchronized above. Neither path retries a failed
        // free, whose completion cannot be inferred from its error.
        let result = unsafe {
            if asynchronous {
                cudarc::driver::result::free_async(pointer, stream.cu_stream())
            } else {
                cudarc::driver::result::free_sync(pointer)
            }
        }
        .map_err(failure);
        self.retirement.record(result);
        self.retirement.check()
    }
}

fn missing_scratch() -> GpuMatchError {
    GpuMatchError::Message("CUDA scratch allocation is absent".into())
}

fn retire_dense_workspace(
    stream: &CudaStream,
    mut workspace: Workspace,
) -> Result<(), GpuMatchError> {
    retire_workspace(stream, move || workspace.discard_all())
}

impl DenseBounds {
    const fn fits(self, requested: Self) -> bool {
        self.input >= requested.input
            && self.aligned_input >= requested.aligned_input
            && self.predecessors >= requested.predecessors
            && self.results >= requested.results
    }

    fn for_batch(batch: &GpuBatch) -> Result<Self, GpuMatchError> {
        let bounds = batch
            .inputs
            .iter()
            .fold(Self::INITIAL, |mut bounds, input| {
                let len = input.input_len as usize;
                bounds.input = bounds.input.max(input.input_words.len());
                bounds.predecessors = bounds.predecessors.max(input.predecessors.len());
                bounds.results = bounds.results.max(len);
                if input.input_layout == InputLayout::Aligned {
                    bounds.aligned_input = bounds.aligned_input.max(len);
                }
                bounds
            });
        // Cache identity is the actual rounded capacity, not the last input
        // length. Nearby requests reuse buffers within the same size class.
        Ok(Self {
            input: allocation_capacity(bounds.input)?,
            aligned_input: allocation_capacity(bounds.aligned_input)?,
            predecessors: allocation_capacity(bounds.predecessors)?,
            results: allocation_capacity(bounds.results)?,
        })
    }

    const fn worst_case(len: usize) -> Self {
        Self {
            input: len.div_ceil(4),
            aligned_input: len,
            predecessors: len.saturating_sub(2).div_ceil(2),
            results: len,
        }
    }
}

/// The capacity tag and resource variant are established together by the
/// two acquisition entry points. Both use the same retirement machinery.
enum Resource {
    Dense {
        stream: Arc<CudaStream>,
        workspace: Box<Workspace>,
    },
    Resident(Box<resident::ResidentEncoder>),
}

impl Resource {
    fn retire(self) -> Result<(), GpuMatchError> {
        match self {
            Self::Dense { stream, workspace } => retire_dense_workspace(&stream, *workspace),
            Self::Resident(encoder) => encoder.retire(),
        }
    }

    fn dense(stream: &Arc<CudaStream>) -> Result<Self, CreationFailure> {
        let mut workspace = Workspace::empty();
        if let Err(primary) = workspace.initialize(stream) {
            let cleanup = retire_dense_workspace(stream, workspace);
            return Err(CreationFailure { primary, cleanup });
        }
        Ok(Self::Dense {
            stream: Arc::clone(stream),
            workspace: Box::new(workspace),
        })
    }
}

/// Bound all four retained dense scratch allocations using the same
/// capacity rounding as `Scratch::reserve`. The aligned layout is the worst
/// case; predecessor words hold two distances and exclude the final pair.
fn dense_geometry(total_bytes: usize, max_grid_x: u32) -> Result<SearchGeometry, GpuMatchError> {
    if DenseBounds::INITIAL.bytes()? > total_bytes {
        return Err(GpuMatchError::Message(
            "CUDA memory cannot hold the initial match-search workspace".into(),
        ));
    }
    let grid_positions = u64::from(max_grid_x) * u64::from(WORKGROUP_SIZE);
    let limit = usize::try_from(grid_positions.min(u64::from(u32::MAX))).unwrap_or(usize::MAX);
    let fits = |len: usize| {
        DenseBounds::worst_case(len)
            .bytes()
            .is_ok_and(|bytes| bytes <= total_bytes)
    };
    let mut low = 0;
    let mut high = limit;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    if low < 4 {
        return Err(GpuMatchError::Message(
            "CUDA limits cannot represent a match-search dispatch".into(),
        ));
    }
    // Dense CUDA reuses one scratch workspace and executes inputs serially.
    // Limit host preparation groups by the same input-position bound rather
    // than by unrelated Vulkan buffer-binding limits. This is a hardware
    // ceiling, not a reservation of currently free GPU memory.
    Ok(SearchGeometry {
        max_part_len: low,
        max_group_bytes: (low as u64) * 4,
        alignment: 1,
    })
}

impl CudaBackend {
    pub(super) const fn geometry(&self) -> SearchGeometry {
        self.geometry
    }

    pub(super) fn stats(&self) -> Result<super::GpuCudaStats, GpuMatchError> {
        self.pool.stats()
    }

    #[expect(
        unsafe_code,
        reason = "cudarc requires unsafe dynamic library availability probes"
    )]
    pub(super) fn new(ordinal: i32, use_resident: bool) -> Result<(Self, String), GpuMatchError> {
        let ordinal = usize::try_from(ordinal)
            .map_err(|error| GpuMatchError::caused_by("negative CUDA device ordinal", error))?;
        // SAFETY: these probes only load and immediately close the named
        // CUDA driver/NVRTC libraries; no device pointers or kernels are used.
        if !unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        } {
            return Err(GpuMatchError::Message(
                "CUDA driver or NVRTC runtime library not found".into(),
            ));
        }
        let ctx = CudaContext::new(ordinal).map_err(failure)?;
        // SAFETY: all device allocations in this private context are
        // exclusively owned by one workspace and never cross streams.
        // The dense matcher always uses its own default stream. Each
        // resident lane allocates, uses and releases its buffers on its
        // own nonblocking stream, under the lane lease. Stream ordering
        // covers allocation, reuse and free; no inter-stream buffer
        // dependencies exist. Avoid redundant events on every argument.
        unsafe { ctx.disable_event_tracking() };

        let adapter_name = ctx.name().map_err(failure)?;
        let stream = ctx.default_stream();
        let (major, minor) = ctx.compute_capability().map_err(failure)?;
        let mut source = format!(
            "#define MATCH_LIMIT {MAX_MATCH}u\n#define GROUP_SIZE {WORKGROUP_SIZE}u\n{}",
            include_str!("search.cu")
        );
        if use_resident {
            source.push_str(include_str!("resident.cu"));
            source.push_str(include_str!("resident_parallel.cu"));
            source.push_str(include_str!("../../inflate/gpu/inflate.cu"));
            writeln!(source, "\n#define INFLATE_SEGMENT_TARGET {}u\n#define INFLATE_INDEX_TILE_BITS {INFLATE_INDEX_TILE_BITS}u\n#define INFLATE_INDEX_MAX_TOKEN_BITS {INFLATE_INDEX_MAX_TOKEN_BITS}u", crate::inflate::gpu_index::INDEX_SEGMENT_TARGET_BYTES).map_err(failure)?;
            source.push_str(include_str!("../../inflate/gpu/index.cu"));
        }
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                options: vec![
                    "--std=c++17".into(),
                    format!("--gpu-architecture=compute_{major}{minor}"),
                ],
                ..CompileOptions::default()
            },
        )
        .map_err(failure)?;
        let module = ctx.load_module(ptx).map_err(failure)?;
        let packed = module.load_function("search_packed").map_err(failure)?;
        let aligned = module.load_function("search_aligned").map_err(failure)?;
        let expand = module.load_function("expand_aligned").map_err(failure)?;
        ctx.bind_to_thread().map_err(failure)?;
        let (free, _) = cudarc::driver::result::mem_get_info().map_err(failure)?;
        let geometry = dense_geometry(
            free,
            u32::try_from(
                ctx.attribute(
                    cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                )
                .map_err(failure)?,
            )
            .map_err(failure)?,
        )?;
        let pool = Arc::new(Pool::new(free, Resource::retire));
        let resident = if use_resident {
            let multiprocessors = u32::try_from(ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).map_err(failure)?).map_err(failure)?;
            Some(Box::new(resident::ResidentPool::new(
                &ctx,
                &module,
                Arc::clone(&pool),
                multiprocessors,
            )))
        } else {
            None
        };
        Ok((
            Self {
                stream,
                geometry,
                packed,
                aligned,
                expand,
                pool,
                resident,
            },
            adapter_name,
        ))
    }

    pub(super) fn supports_resident(&self, config: crate::DeflateConfig) -> bool {
        self.resident.is_some() && resident::supports(config)
    }

    pub(super) fn compress_resident(
        &self,
        input: &[u8],
        limit: usize,
        config: crate::DeflateConfig,
        budget: u32,
        schedule: ResidentSchedule,
        distance: u32,
    ) -> Result<(Vec<u8>, crate::ReturnCode), GpuMatchError> {
        self.resident
            .as_ref()
            .ok_or_else(|| GpuMatchError::Message("resident CUDA encoder not selected".into()))?
            .compress(input, limit, config, budget, schedule, distance)
    }

    pub(super) fn decompress_zlib_exact(
        &self,
        source: &[u8],
        expected: usize,
    ) -> Result<Vec<u8>, GpuMatchError> {
        self.resident
            .as_ref()
            .ok_or_else(|| GpuMatchError::Message("resident CUDA decoder not selected".into()))?
            .decompress_zlib_exact(source, expected)
    }

    pub(super) fn recompress_zlib(
        &self,
        input: &[u8],
        options: GpuTranscodeOptions,
        distance: u32,
    ) -> Result<Option<GpuTranscodeResult>, GpuMatchError> {
        self.resident
            .as_ref()
            .ok_or_else(|| GpuMatchError::Message("resident CUDA encoder not selected".into()))?
            .recompress_zlib(input, options, distance)
    }

    pub(super) fn execute(&self, batch: &mut GpuBatch) -> Result<(), GpuMatchError> {
        let capacity = Capacity::Dense(DenseBounds::for_batch(batch)?);
        self.pool
            .acquire(capacity, || Resource::dense(&self.stream))?
            .run(|resource| {
                let Resource::Dense { workspace, .. } = resource else {
                    return Err(GpuMatchError::Message(
                        "dense lease has incorrect resource kind".into(),
                    ));
                };
                for input in &batch.inputs {
                    batch.tables[input.input_index] = self.search(workspace, input)?;
                }
                Ok(())
            })
    }

    #[expect(
        unsafe_code,
        reason = "CUDA kernel launch requires explicit host-side buffer and ABI proof"
    )]
    fn search(
        &self,
        workspace: &mut Workspace,
        input: &PreparedGpuInput,
    ) -> Result<GpuMatchTable, GpuMatchError> {
        let len = input.input_len as usize;
        workspace.input.reserve(input.input_words.len())?;
        workspace.predecessors.reserve(input.predecessors.len())?;
        workspace.results.reserve(len)?;
        self.stream
            .memcpy_htod(&input.input_words, workspace.input.write()?)
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&input.predecessors, workspace.predecessors.write()?)
            .map_err(failure)?;
        let [size, distance, cooperative, budget] = input.params;
        let geometry = LaunchConfig {
            grid_dim: (size.div_ceil(WORKGROUP_SIZE), 1, 1),
            block_dim: (WORKGROUP_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let (function, input_buffer) = match input.input_layout {
            InputLayout::Packed => (&self.packed, workspace.input.read()?),
            InputLayout::Aligned => {
                workspace.aligned_input.reserve(len)?;
                let mut expand = self.stream.launch_builder(&self.expand);
                expand.arg(workspace.input.read()?);
                expand.arg(workspace.aligned_input.write()?);
                expand.arg(&size);
                // SAFETY: packed input has ceil(size/4) words; the expansion
                // writes one aligned word for each position, padding its tail.
                unsafe { expand.launch(geometry) }.map_err(failure)?;
                (&self.aligned, workspace.aligned_input.read()?)
            }
        };
        let mut launch = self.stream.launch_builder(function);
        launch.arg(input_buffer);
        launch.arg(workspace.predecessors.read()?);
        launch.arg(workspace.results.write()?);
        launch.arg(&size);
        launch.arg(&distance);
        launch.arg(&cooperative);
        launch.arg(&budget);
        // SAFETY: the two functions have the same seven argument ABI.
        // PreparedGpuInput owns the correctly padded input and predecessor
        // arrays; buffers are at least their sizes. One lane writes each
        // result position below size; all reads are bounded by size and
        // the predecessor/window contract. The stream orders upload,
        // launch and download and the workspace lock excludes reuse.
        unsafe { launch.launch(geometry) }.map_err(failure)?;
        let entries = self
            .stream
            .clone_dtoh(&workspace.results.read()?.slice(..len))
            .map_err(failure)?;
        GpuMatchTable::from_device_entries(entries, size, distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_geometry_derives_grid_and_scratch_limits() -> Result<(), GpuMatchError> {
        let small_grid = dense_geometry(usize::MAX, 7)?;
        assert_eq!(small_grid.max_part_len, 7 * WORKGROUP_SIZE as usize);
        let bounded = dense_geometry(1024 * 1024, u32::MAX)?;
        let len = bounded.max_part_len;
        let bytes = |len: usize| DenseBounds::worst_case(len).bytes();
        assert!(bytes(len)? <= 1024 * 1024);
        assert!(bytes(len + 1)? > 1024 * 1024);
        assert!(dense_geometry(1, 7).is_err());
        assert!(dense_geometry(1024, 0).is_err());
        Ok(())
    }

    #[test]
    fn dense_batch_bounds_cover_every_layout_and_round_once() -> Result<(), GpuMatchError> {
        let input = b"abc".repeat(344);
        let packed = super::super::prepare_input(
            0,
            &input,
            7,
            super::super::DEFAULT_MAX_DIST,
            super::super::InputPreparation::ForcedCuda(InputLayout::Packed),
        )?;
        let aligned = super::super::prepare_input(
            1,
            &input[..1025],
            7,
            super::super::DEFAULT_MAX_DIST,
            super::super::InputPreparation::ForcedCuda(InputLayout::Aligned),
        )?;
        let batch = GpuBatch::new(vec![packed, aligned])?;
        let bounds = DenseBounds::for_batch(&batch)?;
        assert_eq!(bounds.results, allocation_capacity(input.len())?);
        assert_eq!(bounds.aligned_input, allocation_capacity(1025)?);
        for input in &batch.inputs {
            assert!(bounds.input >= input.input_words.len());
            assert!(bounds.predecessors >= input.predecessors.len());
        }
        assert_eq!(
            bounds.bytes()?,
            (bounds.input + bounds.aligned_input + bounds.predecessors + bounds.results)
                * size_of::<u32>()
        );
        Ok(())
    }

    #[test]
    fn scratch_capacity_rounding_is_checked() -> Result<(), GpuMatchError> {
        for (requested, rounded) in [
            (0, 1),
            (1, 1),
            (7, 7),
            (8, 8),
            (9, 10),
            (17, 20),
            (1024, 1024),
            (1025, 1280),
        ] {
            assert_eq!(allocation_capacity(requested)?, rounded);
        }
        assert!(allocation_capacity(usize::MAX).is_err());
        assert!(allocation_bytes(1 << (usize::BITS - 1), 8).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_scratch_growth_discards_contents_and_reuses_capacity() -> Result<(), GpuMatchError> {
        let (backend, _) = CudaBackend::new(0, false)?;
        let mut scratch = Scratch::<u32>::empty();
        scratch.initialize(&backend.stream, 1)?;
        backend
            .stream
            .memcpy_htod(&[0xdead_beef], scratch.write()?)
            .map_err(failure)?;
        scratch.reserve(1025)?;
        let capacity = scratch.read()?.len();
        assert_eq!(capacity, allocation_capacity(1025)?);
        assert!(
            backend
                .stream
                .clone_dtoh(scratch.read()?)
                .map_err(failure)?
                .iter()
                .all(|&word| word == 0)
        );
        backend
            .stream
            .memcpy_htod(&[17], scratch.write()?)
            .map_err(failure)?;
        scratch.reserve(1024)?;
        assert_eq!(scratch.read()?.len(), capacity);
        assert_eq!(
            backend
                .stream
                .clone_dtoh(&scratch.read()?.slice(..1))
                .map_err(failure)?,
            [17]
        );
        assert!(scratch.reserve(usize::MAX).is_err());
        assert_eq!(scratch.read()?.len(), capacity);
        retire_workspace(&backend.stream, || scratch.discard())?;
        assert!(scratch.read().is_err());
        scratch.discard()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_dense_workspace_retires_failed_device_operation() -> Result<(), GpuMatchError> {
        let (backend, _) = CudaBackend::new(0, false)?;
        let bounds = DenseBounds {
            results: 1 << 20,
            ..DenseBounds::INITIAL
        };
        let result = backend
            .pool
            .acquire(Capacity::Dense(bounds), || Resource::dense(&backend.stream))?
            .run(|resource| {
                let Resource::Dense { workspace, .. } = resource else {
                    return Err(GpuMatchError::Message("expected dense fixture".into()));
                };
                workspace.results.reserve(1 << 20)?;
                assert_eq!(workspace.allocated_bytes(), bounds.bytes()?);
                Err::<(), _>(GpuMatchError::Message(
                    "injected device operation failure".into(),
                ))
            });
        assert!(result.is_err());
        assert_eq!(backend.pool.stats()?.reserved_bytes, 0);
        let input = b"abc".repeat(8192);
        let prepared = super::super::prepare_input(
            0,
            &input,
            128,
            super::super::DEFAULT_MAX_DIST,
            super::super::InputPreparation::ForcedCuda(InputLayout::Packed),
        )?;
        let mut batch = GpuBatch::new(vec![prepared])?;
        assert_eq!(batch.inputs.len(), 1);
        backend.execute(&mut batch)?;
        assert_eq!(
            batch.tables[0].get(3),
            Some(super::super::GpuMatch {
                length: MAX_MATCH,
                start: 0
            })
        );
        Ok(())
    }
}
