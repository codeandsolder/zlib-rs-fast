//! Whole GPU-resident DEFLATE windows. The only host-device payloads are
//! decoded input, compact compressed output and four metadata words.
use super::{
    Retirement, Scratch, allocation_bytes, failure, retire_workspace, sum_allocation_bytes,
};
use crate::{
    DeflateConfig, ReturnCode,
    deflate::gpu_match::{GpuMatchError, MAX_MATCH, ResidentSchedule, WORKGROUP_SIZE},
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::sync::{Arc, Condvar, Mutex};

const MIB: usize = 1024 * 1024;
pub(in crate::deflate) const DEFAULT_WINDOW: usize = 16 * MIB;
const MAX_WINDOW: usize = 64 * MIB;
const MIN_MATCH_TILE: u32 = 16 * 1024;
// Local head positions are one-based u16 values.
const MAX_MATCH_TILE: u32 = 32 * 1024;
const SEGMENT: u32 = 8 * 1024;
const HASH_COUNT: u32 = 1 << 16;
const LITERAL_SYMBOLS: u32 = 286;
const DISTANCE_SYMBOLS: u32 = 30;
const HIST_WORDS: u32 = LITERAL_SYMBOLS + DISTANCE_SYMBOLS + 1;
const BLOCK_WORDS: u32 = LITERAL_SYMBOLS + DISTANCE_SYMBOLS + 5;
const ARENA_STRIDE: u32 = SEGMENT + MAX_MATCH.next_multiple_of(4) + 12;
const MAX_BLOCK_SPAN: u32 = 4 * 1024 * 1024;
const ADLER_MOD: u64 = 65_521;

#[derive(Clone, Copy)]
enum Wrapper {
    Raw,
    Zlib(u8),
    Gzip,
}

impl Wrapper {
    fn from_bits(bits: i32) -> Option<Self> {
        match bits {
            -15..=-9 => Some(Self::Raw),
            8..=15 => Some(Self::Zlib(u8::try_from(bits.max(9)).ok()?)),
            25..=31 => Some(Self::Gzip),
            _ => None,
        }
    }

    const fn checksum_kind(self) -> u32 {
        match self {
            Self::Raw => 0,
            Self::Zlib(_) => 1,
            Self::Gzip => 2,
        }
    }
}

fn supported_wrapper(config: DeflateConfig) -> Option<Wrapper> {
    use crate::deflate::{Method, Strategy};
    if matches!(config.level, -1 | 1..=9)
        && config.method == Method::Deflated
        && (1..=9).contains(&config.mem_level)
        && matches!(
            config.strategy,
            Strategy::Default | Strategy::Filtered | Strategy::Fixed
        )
    {
        Wrapper::from_bits(config.window_bits)
    } else {
        None
    }
}

pub(super) fn supports(config: DeflateConfig) -> bool {
    supported_wrapper(config).is_some()
}

/// Validated encoding parameters, shared by every window of a member.
#[derive(Clone, Copy)]
struct ResidentConfig {
    wrapper: Wrapper,
    level: i32,
    distance: u32,
    budget: u32,
    target_tokens: u32,
    strategy: u32,
}

impl ResidentConfig {
    fn new(config: DeflateConfig, budget: u32, distance: u32) -> Result<Self, GpuMatchError> {
        let wrapper = supported_wrapper(config).ok_or_else(|| {
            GpuMatchError::Message("unsupported resident CUDA compression configuration".into())
        })?;
        let max_distance = crate::deflate::batch::configured_max_dist(config)
            .ok_or_else(|| GpuMatchError::Message("invalid resident CUDA window".into()))?;
        if !(1..=max_distance).contains(&distance) || budget == 0 {
            return Err(GpuMatchError::Message(
                "invalid resident CUDA search parameters".into(),
            ));
        }
        Ok(Self {
            wrapper,
            level: config.level,
            distance,
            budget,
            target_tokens: (1u32 << (config.mem_level + 6)) - 1,
            strategy: config.strategy as u32,
        })
    }

    const fn history(self) -> usize {
        self.distance as usize - 1
    }
}

macro_rules! kernel_set {
    ($($name:ident),+ $(,)?) => {
        struct Kernels { $($name: CudaFunction),+ }
        impl Kernels {
            fn new(module: &Arc<CudaModule>) -> Result<Self, GpuMatchError> {
                Ok(Self { $($name: module.load_function(stringify!($name)).map_err(failure)?),+ })
            }
        }
    };
}

kernel_set! {
    resident_expand, resident_index, resident_index_bridge, resident_match, resident_choices,
    resident_mark_paths, resident_transitions, resident_scan_paths, resident_parse_paths,
    resident_partition, resident_histogram, resident_tree, resident_segment_bits,
    resident_bit_offsets, resident_write_segments, resident_write_stored,
    resident_adler, resident_crc, resident_parallel_offsets, resident_parallel_compact,
}

// A single field declaration drives allocation, growth, retirement and
// retained-capacity accounting. Geometry bounds all products.
macro_rules! resident_buffers {
    ($g:ident; $($field:ident : $ty:ty => $count:expr),+ $(,)?) => {
        scratch_set! { struct Buffers { buffers { $($field: $ty = 1),+ } } }
        impl Buffers {
            fn prepare(&mut self, $g: Geometry) -> Result<(), GpuMatchError> {
                $(self.$field.reserve($count as usize)?;)+
                Ok(())
            }
            fn upper_bound($g: Geometry) -> Result<usize, GpuMatchError> {
                sum_allocation_bytes([$(allocation_bytes($count as usize, core::mem::size_of::<$ty>())),+])
            }
        }
    };
}

resident_buffers! {
    g;
    aligned: u32 => g.size,
    heads: u16 => g.index_tiles * HASH_COUNT,
    predecessors: u16 => g.size.next_multiple_of(2),
    matches: u32 => g.core,
    exits: u32 => g.segments,
    transitions: u16 => g.segments * MAX_MATCH,
    entries: u32 => g.segments + 1,
    counts: u32 => g.segments,
    block_ids: u32 => g.segments,
    blocks: u32 => g.segments * BLOCK_WORDS,
    block_count: u32 => 1,
    hist: u32 => g.segments * HIST_WORDS,
    arena: u32 => g.arena_bytes() / 4,
    bits: u32 => g.segments,
    bit_offsets: u32 => g.segments,
    checksums: u32 => g.tiles * 2,
    offsets: u32 => g.segments,
    meta: u32 => 5,
    compact: u8 => g.arena_bytes(),
}

#[derive(Clone, Copy)]
struct Geometry {
    size: u32,
    core: u32,
    history: u32,
    distance: u32,
    budget: u32,
    tile: u32,
    tiles: u32,
    index_tiles: u32,
    segments: u32,
    target_tokens: u32,
    final_window: u32,
    strategy: u32,
    checksum_kind: u32,
}

impl Geometry {
    fn new(
        input_len: usize,
        history: usize,
        final_window: bool,
        settings: ResidentConfig,
    ) -> Result<Self, GpuMatchError> {
        if history > settings.history() {
            return Err(GpuMatchError::Message(
                "resident CUDA history exceeds configured search window".into(),
            ));
        }
        let size = u32::try_from(input_len).map_err(failure)?;
        let history = u32::try_from(history).map_err(failure)?;
        let core = size
            .checked_sub(history)
            .filter(|&n| n != 0 && n as usize <= MAX_WINDOW)
            .ok_or_else(|| GpuMatchError::Message("invalid resident CUDA core window".into()))?;
        Ok(Self {
            size,
            core,
            history,
            distance: settings.distance,
            budget: settings.budget,
            tile: MAX_MATCH_TILE,
            tiles: core.div_ceil(MAX_MATCH_TILE),
            index_tiles: size.div_ceil(MAX_MATCH_TILE),
            segments: core.div_ceil(SEGMENT),
            target_tokens: settings.target_tokens,
            final_window: u32::from(final_window),
            strategy: settings.strategy,
            checksum_kind: settings.wrapper.checksum_kind(),
        })
    }

    // Target enough independent index warps to distribute four per SM.
    // Limit the lower end to avoid excessive duplicated history/hash heads.
    // Geometry affects throughput only: each tile sees exact history and lookahead.
    fn with_index_tiles(mut self, target: u32) -> Self {
        self.tile = self
            .core
            .div_ceil(target.max(1))
            .next_power_of_two()
            .clamp(MIN_MATCH_TILE, MAX_MATCH_TILE);
        self.tiles = self.core.div_ceil(self.tile);
        self.index_tiles = self.size.div_ceil(self.tile);
        self
    }

    const fn arena_bytes(self) -> u32 {
        self.segments * ARENA_STRIDE
    }
}

pub(super) struct ResidentEncoder {
    stream: Arc<CudaStream>,
    kernels: Kernels,
    buffers: Mutex<Buffers>,
    host_input: Mutex<Scratch<u8>>,
    decoder: inflate::Decoder,
}

/// Account for retained workspace capacities, not only the current job.
/// A size class bounds every allocation of any job admitted to that lane.
#[derive(Clone, Copy, Debug)]
struct LaneCapacity {
    window: usize,
    decode_window: usize,
    source: usize,
}

impl LaneCapacity {
    fn compression(window: usize) -> Self {
        Self {
            window: window.clamp(MIB, MAX_WINDOW).next_power_of_two(),
            decode_window: 0,
            source: 0,
        }
    }

    fn transcode(window: usize, source: usize) -> Self {
        let mut capacity = Self::compression(window);
        capacity.decode_window = capacity.window;
        capacity.source = if source == 0 {
            0
        } else {
            source.max(64 * 1024).next_power_of_two()
        };
        capacity
    }

    const fn fits(self, requested: Self) -> bool {
        self.window >= requested.window
            && self.decode_window >= requested.decode_window
            && self.source >= requested.source
    }

    fn bytes(self) -> Result<usize, GpuMatchError> {
        let settings =
            ResidentConfig::new(DeflateConfig::new(9), 1, super::super::DEFAULT_MAX_DIST)?;
        let history = settings.history();
        let mut worst = Geometry::new(self.window + history, history, false, settings)?;
        // Smaller adaptive tiles may need more head tables than a larger
        // job at the same size class. Bound all geometries in the class.
        worst.tile = MIN_MATCH_TILE;
        worst.tiles = worst.core.div_ceil(MIN_MATCH_TILE);
        worst.index_tiles = worst.size.div_ceil(MIN_MATCH_TILE);
        sum_allocation_bytes([
            allocation_bytes(worst.size.next_multiple_of(4) as usize, 1),
            Buffers::upper_bound(worst),
            inflate::Decoder::upper_bound(self.decode_window, self.source),
        ])
    }
}

struct CachedLane<T> {
    encoder: T,
    capacity: LaneCapacity,
    bytes: usize,
}

struct LaneState<T> {
    idle: Vec<CachedLane<T>>,
    active: usize,
    reserved: usize,
    peak_reserved: usize,
    peak_active: usize,
    retirement: Retirement,
}

impl<T> Default for LaneState<T> {
    fn default() -> Self {
        Self {
            idle: Vec::new(),
            active: 0,
            reserved: 0,
            peak_reserved: 0,
            peak_active: 0,
            retirement: Retirement::default(),
        }
    }
}

impl<T> LaneState<T> {
    fn retire(
        &mut self,
        cached: CachedLane<T>,
        retire: impl FnOnce(T) -> Result<(), GpuMatchError>,
    ) {
        let result = retire(cached.encoder);
        if result.is_ok() {
            self.reserved -= cached.bytes;
        }
        // If asynchronous frees could not be confirmed, keep the reservation
        // and stop admissions rather than reporting memory as available.
        self.retirement.record(result);
    }

    fn release(
        &mut self,
        cached: CachedLane<T>,
        reusable: bool,
        retire: impl FnOnce(T) -> Result<(), GpuMatchError>,
    ) {
        self.active -= 1;
        if reusable && self.retirement.is_healthy() {
            self.idle.push(cached);
        } else {
            self.retire(cached, retire);
        }
    }
}

/// Independent CUDA streams share a VRAM budget. Small jobs can occupy
/// more lanes than maximum-sized jobs; idle oversized workspaces are
/// reclaimed before admitting new work.
pub(super) struct ResidentPool {
    context: Arc<CudaContext>,
    module: Arc<CudaModule>,
    budget: usize,
    state: Mutex<LaneState<Box<ResidentEncoder>>>,
    ready: Condvar,
    index_tiles: u32,
}

const MAX_LANES: usize = 8;

struct Lane<'a, T> {
    state: &'a Mutex<LaneState<T>>,
    ready: &'a Condvar,
    cached: Option<CachedLane<T>>,
    retire: fn(T) -> Result<(), GpuMatchError>,
    reusable: bool,
}

impl<T> core::ops::Deref for Lane<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self
            .cached
            .as_ref()
            .unwrap_or_else(|| unreachable!("live lease owns its workspace"))
            .encoder
    }
}

impl<'a, T> Lane<'a, T> {
    const fn new(
        state: &'a Mutex<LaneState<T>>,
        ready: &'a Condvar,
        cached: CachedLane<T>,
        retire: fn(T) -> Result<(), GpuMatchError>,
    ) -> Self {
        Self {
            state,
            ready,
            cached: Some(cached),
            retire,
            reusable: false,
        }
    }

    fn run<R>(
        mut self,
        operation: impl FnOnce(&T) -> Result<R, GpuMatchError>,
    ) -> Result<R, GpuMatchError> {
        let result = operation(&self);
        self.reusable = result.is_ok();
        result
    }
}

impl<T> Drop for Lane<'_, T> {
    fn drop(&mut self) {
        if let Some(cached) = self.cached.take() {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.release(cached, self.reusable, self.retire);
            drop(state);
            self.ready.notify_all();
        }
    }
}

impl Drop for ResidentPool {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(cached) = state.idle.pop() {
            state.retire(cached, ResidentEncoder::retire);
        }
    }
}

impl ResidentPool {
    pub(super) fn new(
        context: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        multiprocessors: u32,
    ) -> Result<Self, GpuMatchError> {
        context.bind_to_thread().map_err(failure)?;
        let (free, _) = cudarc::driver::result::mem_get_info().map_err(failure)?;
        Ok(Self {
            context: Arc::clone(context),
            module: Arc::clone(module),
            budget: free.saturating_sub(free / 4),
            state: Mutex::default(),
            ready: Condvar::new(),
            index_tiles: multiprocessors.saturating_mul(4).max(1),
        })
    }

    pub(super) fn stats(&self) -> crate::GpuResidentStats {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::GpuResidentStats {
            memory_budget_bytes: self.budget,
            reserved_bytes: state.reserved,
            peak_reserved_bytes: state.peak_reserved,
            active_lanes: state.active,
            idle_lanes: state.idle.len(),
            peak_active_lanes: state.peak_active,
        }
    }

    fn acquire(
        &self,
        capacity: LaneCapacity,
    ) -> Result<Lane<'_, Box<ResidentEncoder>>, GpuMatchError> {
        let bytes = capacity.bytes()?;
        let mut state = self.state.lock().map_err(GpuMatchError::poisoned)?;
        loop {
            state.retirement.check()?;
            if let Some((index, _)) = state
                .idle
                .iter()
                .enumerate()
                .filter(|(_, lane)| lane.capacity.fits(capacity))
                .min_by_key(|(_, lane)| lane.bytes)
            {
                let cached = state.idle.swap_remove(index);
                state.active += 1;
                state.peak_active = state.peak_active.max(state.active);
                return Ok(Lane::new(
                    &self.state,
                    &self.ready,
                    cached,
                    ResidentEncoder::retire,
                ));
            }
            if state.active < MAX_LANES {
                // An incompatible idle lane cannot service this request.
                // Reclaim it only when necessary for the byte or lane cap.
                while (state.reserved.saturating_add(bytes) > self.budget
                    || state.active + state.idle.len() >= MAX_LANES)
                    && !state.idle.is_empty()
                {
                    let Some((index, _)) = state
                        .idle
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, lane)| lane.bytes)
                    else {
                        break;
                    };
                    let lane = state.idle.swap_remove(index);
                    state.retire(lane, ResidentEncoder::retire);
                    self.ready.notify_all();
                    state.retirement.check()?;
                }
                // Permit one oversized request on small devices, preserving
                // the existing single-lane behavior instead of waiting forever.
                if state.reserved.saturating_add(bytes) <= self.budget || state.active == 0 {
                    let encoder = self.create_encoder(&mut state, bytes)?;
                    state.reserved += bytes;
                    state.active += 1;
                    state.peak_active = state.peak_active.max(state.active);
                    state.peak_reserved = state.peak_reserved.max(state.reserved);
                    return Ok(Lane::new(
                        &self.state,
                        &self.ready,
                        CachedLane {
                            encoder,
                            capacity,
                            bytes,
                        },
                        ResidentEncoder::retire,
                    ));
                }
            }
            state = self.ready.wait(state).map_err(GpuMatchError::poisoned)?;
        }
    }

    fn create_encoder(
        &self,
        state: &mut LaneState<Box<ResidentEncoder>>,
        bytes: usize,
    ) -> Result<Box<ResidentEncoder>, GpuMatchError> {
        let stream = self.context.new_stream().map_err(failure)?;
        let mut encoder = match ResidentEncoder::new(Arc::clone(&stream), &self.module) {
            Ok(encoder) => Box::new(encoder),
            Err(error) => {
                let cleanup = retire_workspace(&stream, || Ok(()));
                self.failed_creation(state, bytes, cleanup);
                return Err(error);
            }
        };
        if let Err(error) = encoder.initialize() {
            let cleanup = encoder.retire();
            self.failed_creation(state, bytes, cleanup);
            return Err(error);
        }
        Ok(encoder)
    }

    fn failed_creation(
        &self,
        state: &mut LaneState<Box<ResidentEncoder>>,
        bytes: usize,
        cleanup: Result<(), GpuMatchError>,
    ) {
        if cleanup.is_err() {
            state.reserved += bytes;
            state.peak_reserved = state.peak_reserved.max(state.reserved);
        }
        state.retirement.record(cleanup);
        self.ready.notify_all();
    }

    fn window(
        &self,
        input: &[u8],
        g: Geometry,
        limit: usize,
    ) -> Result<WindowOutput, GpuMatchError> {
        self.acquire(LaneCapacity::compression(g.core as usize))?
            .run(|encoder| encoder.window(input, g, limit))
    }
}

// All launches within a lane share one stream and a locked buffer set. Each kernel's ABI
// is declared in resident.cu / resident_parallel.cu. Geometry::new and
// Buffers::prepare establish the exact index, token, tree and arena bounds.
// Input/output buffers use the element widths expected by those kernels.
macro_rules! launch {
    ($this:expr, $name:ident, $grid:expr, $threads:expr; $($arg:expr),* $(,)?) => {{
        let mut args = $this.stream.launch_builder(&$this.kernels.$name);
        $(args.arg($arg);)*
        // SAFETY: the phase-specific arguments match the CUDA kernel ABI;
        // all device pointers refer to the validated exclusive workspace.
        unsafe { args.launch(LaunchConfig {
            grid_dim: $grid, block_dim: ($threads, 1, 1), shared_mem_bytes: 0,
        }) }.map_err(failure)?;
    }};
}

mod inflate;

// Immutable packed input in a CUDA allocation. The logical window can begin
// at any byte offset; keeping the base pointer aligned preserves word loads.
#[derive(Clone, Copy)]
struct DeviceInput<'a> {
    bytes: &'a CudaSlice<u8>,
    offset: u32,
    geometry: Geometry,
}

fn padded_input_end(offset: usize, size: u32) -> Result<usize, GpuMatchError> {
    let offset = u32::try_from(offset).map_err(failure)?;
    // The CUDA ABI computes byte positions in u32 before the packed loads.
    let end = offset
        .checked_add(size)
        .ok_or_else(|| GpuMatchError::Message("resident input range overflow".into()))?;
    (end as usize)
        .checked_next_multiple_of(4)
        .ok_or_else(|| GpuMatchError::Message("resident input padding overflow".into()))
}

impl<'a> DeviceInput<'a> {
    fn new(
        bytes: &'a CudaSlice<u8>,
        offset: usize,
        geometry: Geometry,
    ) -> Result<Self, GpuMatchError> {
        if padded_input_end(offset, geometry.size)? > bytes.len() {
            return Err(GpuMatchError::Message(
                "resident input exceeds padded allocation".into(),
            ));
        }
        Ok(Self {
            bytes,
            offset: u32::try_from(offset).map_err(failure)?,
            geometry,
        })
    }
}

impl ResidentEncoder {
    /// Retire all stream-owned allocations before releasing the pool's
    /// reservation. cudarc may enqueue frees rather than perform them inline.
    fn retire(mut self: Box<Self>) -> Result<(), GpuMatchError> {
        let stream = Arc::clone(&self.stream);
        retire_workspace(&stream, move || {
            let mut retirement = Retirement::default();
            retirement.record(
                self.buffers
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .discard_all(),
            );
            retirement.record(
                self.host_input
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .discard(),
            );
            retirement.record(self.decoder.discard_all());
            retirement.check()
        })
    }

    pub(super) fn new(
        stream: Arc<CudaStream>,
        module: &Arc<CudaModule>,
    ) -> Result<Self, GpuMatchError> {
        let buffers = Mutex::new(Buffers::empty());
        let host_input = Mutex::new(Scratch::empty());
        let decoder = inflate::Decoder::new(Arc::clone(&stream), module)?;
        Ok(Self {
            stream,
            kernels: Kernels::new(module)?,
            buffers,
            host_input,
            decoder,
        })
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> Result<usize, GpuMatchError> {
        let buffers = self
            .buffers
            .lock()
            .map_err(GpuMatchError::poisoned)?
            .allocated_bytes();
        let host_input = self
            .host_input
            .lock()
            .map_err(GpuMatchError::poisoned)?
            .allocated_bytes();
        sum_allocation_bytes([Ok(buffers), Ok(host_input), self.decoder.allocated_bytes()])
    }

    fn initialize(&mut self) -> Result<(), GpuMatchError> {
        self.buffers
            .get_mut()
            .map_err(GpuMatchError::poisoned)?
            .initialize(&self.stream)?;
        self.host_input
            .get_mut()
            .map_err(GpuMatchError::poisoned)?
            .initialize(&self.stream, 1)?;
        self.decoder.initialize()
    }

    #[expect(unsafe_code, reason = "validated CUDA index and match kernel ABI")]
    fn index_and_match(
        &self,
        b: &mut Buffers,
        input: DeviceInput<'_>,
    ) -> Result<(), GpuMatchError> {
        let g = input.geometry;
        launch!(self, resident_expand, (g.size.div_ceil(WORKGROUP_SIZE), 1, 1), WORKGROUP_SIZE;
            input.bytes, b.aligned.write()?, &g.size, &input.offset);
        launch!(self, resident_index, (g.index_tiles.div_ceil(WORKGROUP_SIZE / 32), 1, 1), WORKGROUP_SIZE;
            b.aligned.read()?, b.heads.write()?, b.predecessors.write()?, &g.size,
            &g.tile, &g.distance, &g.index_tiles);
        if g.index_tiles > 1 && g.distance > 1 {
            launch!(self, resident_index_bridge, (g.tile.min(g.distance - 1).div_ceil(WORKGROUP_SIZE), g.index_tiles, 1), WORKGROUP_SIZE;
                b.aligned.read()?, b.heads.read()?, b.predecessors.write()?, &g.size, &g.tile, &g.distance);
        }
        launch!(self, resident_match, (g.core.div_ceil(WORKGROUP_SIZE), 1, 1), WORKGROUP_SIZE;
            b.aligned.read()?, b.predecessors.read()?, b.matches.write()?, &g.size, &g.history,
            &g.distance, &g.budget);
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "validated CUDA path-reconciliation and partition kernel ABI"
    )]
    fn parse(&self, b: &mut Buffers, input: DeviceInput<'_>) -> Result<(), GpuMatchError> {
        let g = input.geometry;
        let segment_grid = (g.segments.div_ceil(32), 1, 1);
        // The aligned match-search input is dead after resident_match.
        // Reuse that allocation for choices; original literals, stored
        // blocks and checksum kernels read the compact immutable input.
        launch!(self, resident_choices, (g.core.div_ceil(WORKGROUP_SIZE), 1, 1), WORKGROUP_SIZE;
            input.bytes, b.matches.read()?, b.aligned.write()?, &g.core, &g.history, &g.strategy, &input.offset);
        launch!(self, resident_mark_paths, segment_grid, 32;
            b.aligned.write()?, b.exits.write()?, &g.core, &SEGMENT, &g.segments);
        launch!(self, resident_transitions, (g.segments, 1, 1), 256;
            b.aligned.read()?, b.exits.read()?, b.transitions.write()?, &g.core, &SEGMENT);
        launch!(self, resident_scan_paths, (1, 1, 1), 1;
            b.transitions.read()?, b.entries.write()?, &g.segments);
        launch!(self, resident_parse_paths, segment_grid, 32;
            b.aligned.read()?, b.matches.write()?, b.entries.read()?, b.counts.write()?, &g.core, &SEGMENT, &g.segments);
        launch!(self, resident_partition, (1, 1, 1), 1;
            b.counts.read()?, b.block_ids.write()?, b.blocks.write()?, b.block_count.write()?,
            &g.segments, &g.target_tokens, &(MAX_BLOCK_SPAN / SEGMENT));
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "validated CUDA histogram, Huffman and bit emission kernel ABI"
    )]
    fn encode(&self, b: &mut Buffers, input: DeviceInput<'_>) -> Result<(), GpuMatchError> {
        let g = input.geometry;
        let segment_grid = (g.segments.div_ceil(32), 1, 1);
        let all_segments = (g.segments, 1, 1);
        self.stream
            .memset_zeros(
                &mut b
                    .hist
                    .write()?
                    .slice_mut(..(g.segments * HIST_WORDS) as usize),
            )
            .map_err(failure)?;
        self.stream
            .memset_zeros(&mut b.arena.write()?.slice_mut(..(g.arena_bytes() / 4) as usize))
            .map_err(failure)?;
        launch!(self, resident_histogram, all_segments, WORKGROUP_SIZE;
            b.matches.read()?, b.counts.read()?, b.block_ids.read()?, b.hist.write()?, &SEGMENT);
        launch!(self, resident_tree, segment_grid, 32;
            b.blocks.write()?, b.block_count.read()?, b.hist.write()?, b.arena.write()?, b.entries.read()?,
            &g.core, &SEGMENT, &ARENA_STRIDE, &g.final_window, &g.strategy);
        launch!(self, resident_segment_bits, all_segments, WORKGROUP_SIZE;
            b.matches.read()?, b.counts.read()?, b.block_ids.read()?, b.blocks.read()?, b.bits.write()?, &SEGMENT);
        launch!(self, resident_bit_offsets, segment_grid, 32;
            b.blocks.read()?, b.block_count.read()?, b.bits.read()?, b.bit_offsets.write()?);
        launch!(self, resident_write_segments, segment_grid, 32;
            b.matches.read()?, b.counts.read()?, b.block_ids.read()?, b.blocks.read()?, b.bit_offsets.read()?,
            b.arena.write()?, &SEGMENT, &ARENA_STRIDE, &g.segments);
        launch!(self, resident_write_stored, all_segments, WORKGROUP_SIZE;
            input.bytes, b.block_ids.read()?, b.blocks.read()?, b.arena.write()?, b.entries.read()?,
            &g.core, &g.history, &SEGMENT, &ARENA_STRIDE, &input.offset);
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "validated CUDA checksum and output compaction kernel ABI"
    )]
    fn compact(&self, b: &mut Buffers, input: DeviceInput<'_>) -> Result<(), GpuMatchError> {
        let g = input.geometry;
        if g.checksum_kind == 1 {
            launch!(self, resident_adler, (g.tiles, 1, 1), WORKGROUP_SIZE;
                input.bytes, b.checksums.write()?, &g.size, &g.history, &g.tile, &g.distance, &input.offset);
        } else if g.checksum_kind == 2 {
            launch!(self, resident_crc, (g.tiles, 1, 1), WORKGROUP_SIZE;
                input.bytes, b.checksums.write()?, &g.size, &g.history, &g.tile, &g.distance, &input.offset);
        }
        launch!(self, resident_parallel_offsets, (1, 1, 1), 1;
            b.blocks.read()?, b.block_count.read()?, b.checksums.read()?, b.offsets.write()?, b.meta.write()?,
            &g.core, &g.tile, &g.tiles, &g.checksum_kind);
        launch!(self, resident_parallel_compact, (g.segments, 1, 1), WORKGROUP_SIZE;
            b.blocks.read()?, b.block_count.read()?, b.offsets.read()?, b.arena.read()?, b.compact.write()?, &ARENA_STRIDE);
        Ok(())
    }

    fn window(
        &self,
        input: &[u8],
        g: Geometry,
        limit: usize,
    ) -> Result<WindowOutput, GpuMatchError> {
        if input.len() != g.size as usize {
            return Err(GpuMatchError::Message(
                "resident host input length does not match geometry".into(),
            ));
        }
        let mut device = self.host_input.lock().map_err(GpuMatchError::poisoned)?;
        device.reserve(padded_input_end(0, g.size)?)?;
        self.stream
            .memcpy_htod(input, device.write()?)
            .map_err(failure)?;
        let source = DeviceInput::new(device.read()?, 0, g)?;
        let mut b = self.buffers.lock().map_err(GpuMatchError::poisoned)?;
        self.submit_window(&mut b, source)?;
        let result = self.read_window(&b, g, limit, false);
        drop(b);
        drop(device);
        result
    }

    fn submit_window(&self, b: &mut Buffers, input: DeviceInput<'_>) -> Result<(), GpuMatchError> {
        b.prepare(input.geometry)?;
        self.index_and_match(b, input)?;
        self.parse(b, input)?;
        self.encode(b, input)?;
        self.compact(b, input)
    }

    fn read_window(
        &self,
        b: &Buffers,
        g: Geometry,
        limit: usize,
        check_inflate: bool,
    ) -> Result<WindowOutput, GpuMatchError> {
        let meta = self
            .stream
            .clone_dtoh(&b.meta.read()?.slice(..if check_inflate { 5 } else { 4 }))
            .map_err(failure)?;
        if check_inflate && meta[4] != 0 {
            return Err(GpuMatchError::Message(format!(
                "CUDA inflate segment validation failed: {}",
                meta[4]
            )));
        }
        let [len, a, checksum_b, blocks] = <[u32; 4]>::try_from(&meta[..4]).map_err(failure)?;
        if len > g.arena_bytes() || blocks == 0 || blocks > g.segments {
            return Err(GpuMatchError::Message(
                "invalid resident CUDA output metadata".into(),
            ));
        }
        let count = (len as usize).min(limit);
        let output = if count == 0 {
            Vec::new()
        } else {
            self.stream
                .clone_dtoh(&b.compact.read()?.slice(..count))
                .map_err(failure)?
        };
        Ok(WindowOutput {
            output,
            complete: count == len as usize,
            a,
            b: checksum_b,
        })
    }
}

impl ResidentPool {
    pub(super) fn compress(
        &self,
        input: &[u8],
        limit: usize,
        config: DeflateConfig,
        budget: u32,
        schedule: ResidentSchedule,
        distance: u32,
    ) -> Result<(Vec<u8>, ReturnCode), GpuMatchError> {
        let settings = ResidentConfig::new(config, budget, distance)?;
        let wrapper = settings.wrapper;
        let mut output = Vec::new();
        let (header, header_len) = stream_header(wrapper, settings.level);
        if !append(&mut output, &header[..header_len], limit) {
            return Ok((output, ReturnCode::BufError));
        }
        let mut checksum = Checksum::new(wrapper);
        if input.is_empty() && !append(&mut output, &[3, 0], limit) {
            return Ok((output, ReturnCode::BufError));
        }
        let window = schedule.window.get().min(MAX_WINDOW);
        // Each window is an independent byte-aligned DEFLATE fragment with
        // real preceding history. Reuse the caller's Rayon pool to pipeline
        // a bounded pair, never spawn a second worker pool or threads.
        let pipeline = cfg!(feature = "parallel")
            && schedule.parallel
            && LaneCapacity::compression(window).bytes()?.saturating_mul(2) <= self.budget;
        let mut start = 0;
        while start < input.len() {
            if output.len() == limit {
                return Ok((output, ReturnCode::BufError));
            }
            let remaining = limit - output.len();
            let end = start.saturating_add(window).min(input.len());
            let run = |start: usize, end: usize| {
                let origin = start.saturating_sub(settings.history());
                let g = Geometry::new(end - origin, start - origin, end == input.len(), settings)?
                    .with_index_tiles(self.index_tiles);
                self.window(&input[origin..end], g, remaining)
            };
            let second_end = if pipeline {
                end.saturating_add(window).min(input.len())
            } else {
                end
            };
            #[cfg(feature = "parallel")]
            let (first, second) = if second_end > end {
                let (a, b) = rayon_core::join(|| run(start, end), || run(end, second_end));
                (a, Some(b))
            } else {
                (run(start, end), None)
            };
            #[cfg(not(feature = "parallel"))]
            let (first, second) = (run(start, end), None::<Result<WindowOutput, GpuMatchError>>);
            let first = first?;
            if !append(&mut output, &first.output, limit) || !first.complete {
                return Ok((output, ReturnCode::BufError));
            }
            checksum.update(&first, end - start);
            if let Some(second) = second {
                if output.len() == limit {
                    return Ok((output, ReturnCode::BufError));
                }
                // Commit only in logical input order. The second fragment
                // was bounded to the prior remaining capacity; truncate
                // to the new remaining capacity if the first consumed it.
                let second = second?;
                if !append(&mut output, &second.output, limit) || !second.complete {
                    return Ok((output, ReturnCode::BufError));
                }
                checksum.update(&second, second_end - end);
            }
            start = second_end;
        }
        let (trailer, trailer_len) = checksum.trailer(input.len());
        let code = if append(&mut output, &trailer[..trailer_len], limit) {
            ReturnCode::Ok
        } else {
            ReturnCode::BufError
        };
        Ok((output, code))
    }
}

struct WindowOutput {
    output: Vec<u8>,
    complete: bool,
    a: u32,
    b: u32,
}

fn append(output: &mut Vec<u8>, bytes: &[u8], limit: usize) -> bool {
    let count = bytes.len().min(limit - output.len());
    output.extend_from_slice(&bytes[..count]);
    count == bytes.len()
}

const fn stream_header(wrapper: Wrapper, level: i32) -> ([u8; 10], usize) {
    let mut header = [0; 10];
    let len = match wrapper {
        Wrapper::Raw => 0,
        Wrapper::Zlib(bits) => {
            let cmf = ((bits - 8) << 4) | 8;
            let level_bits = match level {
                0..=1 => 0,
                2..=5 => 1,
                -1 | 6 => 2,
                _ => 3,
            };
            let flg = level_bits << 6;
            let combined = u16::from_be_bytes([cmf, flg]);
            header[0] = cmf;
            header[1] = flg | ((31 - combined % 31) % 31).to_le_bytes()[0];
            2
        }
        Wrapper::Gzip => {
            header = [
                31,
                139,
                8,
                0,
                0,
                0,
                0,
                0,
                match level {
                    1 => 4,
                    9 => 2,
                    _ => 0,
                },
                255,
            ];
            10
        }
    };
    (header, len)
}

enum Checksum {
    None,
    Adler { a: u64, b: u64 },
    Crc(u32),
}

impl Checksum {
    const fn new(wrapper: Wrapper) -> Self {
        match wrapper {
            Wrapper::Raw => Self::None,
            Wrapper::Zlib(_) => Self::Adler { a: 1, b: 0 },
            Wrapper::Gzip => Self::Crc(0),
        }
    }

    fn update(&mut self, result: &WindowOutput, length: usize) {
        match self {
            Self::None => {}
            Self::Adler { a, b } => {
                *b = (*b + u64::from(result.b) + length as u64 * *a) % ADLER_MOD;
                *a = (*a + u64::from(result.a)) % ADLER_MOD;
            }
            Self::Crc(crc) => *crc = crate::crc32::crc32_combine(*crc, result.a, length as u64),
        }
    }

    fn trailer(self, len: usize) -> ([u8; 8], usize) {
        let mut bytes = [0; 8];
        let size = match self {
            Self::None => 0,
            Self::Adler { a, b } => {
                let combined = ((b << 16) | a).to_be_bytes();
                bytes[..4].copy_from_slice(&combined[4..]);
                4
            }
            Self::Crc(crc) => {
                bytes[..4].copy_from_slice(&crc.to_le_bytes());
                bytes[4..].copy_from_slice(&len.to_le_bytes()[..4]);
                8
            }
        };
        (bytes, size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deflate::gpu_match::{GpuMatchSearcher, build_predecessors, predecessor_distance};
    use std::num::NonZeroUsize;

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_resident_concurrent_windows_match_serial() -> Result<(), Box<dyn std::error::Error>> {
        let (backend, _) = super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        let mut seed = 0x1234_5678u32;
        let random = (0..100_013)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed.to_le_bytes()[0]
            })
            .collect::<Vec<_>>();
        let repeated = b"PDF resident concurrent CUDA windows/".repeat(20_000);
        let periodic = random[..32_503].repeat(8);
        let inputs = [random, repeated, periodic, vec![0; 300_013]];
        let window = NonZeroUsize::new(65_537).ok_or("window")?;
        let compress = |input: &[u8]| {
            pool.compress(
                input,
                input.len() + 512,
                DeflateConfig::new(9),
                128,
                ResidentSchedule {
                    window,
                    parallel: false,
                },
                32_506,
            )
        };
        let serial = inputs
            .iter()
            .map(|input| compress(input))
            .collect::<Result<Vec<_>, _>>()?;
        let parallel = std::thread::scope(|scope| {
            // Collect the handles before joining: joining inside the spawn
            // iterator would serialize the hardware concurrency test.
            #[expect(
                clippy::needless_collect,
                reason = "spawn all workers before joining any"
            )]
            let workers = inputs
                .iter()
                .map(|input| scope.spawn(|| compress(input)))
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .map_err(|_| "resident worker panicked")?
                        .map_err(|_| "resident compression failed")
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        assert_eq!(serial, parallel);
        #[cfg(feature = "parallel")]
        {
            let workers = rayon_core::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()?;
            for (input, (full, code)) in inputs.iter().zip(&serial) {
                assert_eq!(*code, ReturnCode::Ok);
                for cap in [0, 1, full.len() / 2, full.len(), full.len() + 1] {
                    let actual = workers.install(|| {
                        pool.compress(
                            input,
                            cap,
                            DeflateConfig::new(9),
                            128,
                            ResidentSchedule {
                                window,
                                parallel: true,
                            },
                            32_506,
                        )
                    })?;
                    assert_eq!(actual.0, full[..cap.min(full.len())]);
                    assert_eq!(
                        actual.1,
                        if cap < full.len() {
                            ReturnCode::BufError
                        } else {
                            ReturnCode::Ok
                        }
                    );
                }
            }
        }

        Ok(())
    }

    // Exercise the real lease destructor and accounting without CUDA libraries.
    struct TestWorkspace {
        retired: Arc<std::sync::atomic::AtomicUsize>,
        fail_retirement: bool,
    }

    fn retire_test_workspace(workspace: TestWorkspace) -> Result<(), GpuMatchError> {
        let TestWorkspace {
            retired,
            fail_retirement,
        } = workspace;
        retired.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        drop(retired);
        if fail_retirement {
            return Err(GpuMatchError::Message("injected free failure".into()));
        }
        Ok(())
    }

    fn test_lease<'a>(
        state: &'a Mutex<LaneState<TestWorkspace>>,
        ready: &'a Condvar,
        retired: &Arc<std::sync::atomic::AtomicUsize>,
        fail_retirement: bool,
    ) -> Result<Lane<'a, TestWorkspace>, GpuMatchError> {
        let mut current = state.lock().map_err(GpuMatchError::poisoned)?;
        current.active += 1;
        current.reserved += 123;
        drop(current);
        Ok(Lane::new(
            state,
            ready,
            CachedLane {
                encoder: TestWorkspace {
                    retired: Arc::clone(retired),
                    fail_retirement,
                },
                capacity: LaneCapacity::compression(MIB),
                bytes: 123,
            },
            retire_test_workspace,
        ))
    }

    #[test]
    fn lane_reuses_only_successful_operations() -> Result<(), GpuMatchError> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let state = Mutex::new(LaneState::default());
        let ready = Condvar::new();
        let retired = Arc::new(AtomicUsize::new(0));
        test_lease(&state, &ready, &retired, false)?.run(|_| Ok(()))?;
        assert_eq!(state.lock().map_err(GpuMatchError::poisoned)?.idle.len(), 1);
        assert_eq!(retired.load(Ordering::Relaxed), 0);
        let result = test_lease(&state, &ready, &retired, false)?
            .run(|_| Err::<(), _>(GpuMatchError::Message("injected operation failure".into())));
        assert!(result.is_err());
        let unwind = std::panic::catch_unwind(|| {
            // Deliberately resume an unwind to exercise the lease destructor,
            // without installing or modifying the process-wide panic hook.
            test_lease(&state, &ready, &retired, false)?
                .run::<()>(|_| std::panic::resume_unwind(Box::new("injected operation unwind")))
        });
        assert!(unwind.is_err());
        let mut current = state.lock().map_err(GpuMatchError::poisoned)?;
        assert_eq!(
            (current.active, current.idle.len(), current.reserved),
            (0, 1, 123)
        );
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        let idle = current
            .idle
            .pop()
            .ok_or_else(|| GpuMatchError::Message("missing reusable test workspace".into()))?;
        current.retire(idle, retire_test_workspace);
        assert_eq!(current.reserved, 0);
        current.retirement.check()?;
        drop(current);
        assert_eq!(retired.load(Ordering::Relaxed), 3);
        Ok(())
    }

    #[test]
    fn failed_lane_retirement_preserves_reservation_and_blocks_admission()
    -> Result<(), GpuMatchError> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let state = Mutex::new(LaneState::default());
        let ready = Condvar::new();
        let retired = Arc::new(AtomicUsize::new(0));
        let pending = test_lease(&state, &ready, &retired, false)?;
        drop(test_lease(&state, &ready, &retired, true)?);
        assert!(
            state
                .lock()
                .map_err(GpuMatchError::poisoned)?
                .retirement
                .check()
                .is_err()
        );
        pending.run(|_| Ok(()))?;
        let current = state.lock().map_err(GpuMatchError::poisoned)?;
        assert_eq!(
            (current.active, current.idle.len(), current.reserved),
            (0, 0, 123)
        );
        let Err(error) = current.retirement.check() else {
            return Err(GpuMatchError::Message("retirement failure was lost".into()));
        };
        drop(current);
        assert!(core::error::Error::source(&error).is_some());
        assert_eq!(retired.load(Ordering::Relaxed), 2);
        Ok(())
    }

    #[test]
    fn resident_geometry_enforces_configuration_and_extent() -> Result<(), GpuMatchError> {
        let config = DeflateConfig::new(6);
        let distance = super::super::super::DEFAULT_MAX_DIST;
        assert!(ResidentConfig::new(config, 0, distance).is_err());
        assert!(ResidentConfig::new(config, 1, 0).is_err());
        assert!(ResidentConfig::new(config, 1, distance + 1).is_err());
        for mem_level in [i32::MIN, 0, 10, i32::MAX] {
            assert!(
                ResidentConfig::new(
                    DeflateConfig {
                        mem_level,
                        ..config
                    },
                    1,
                    distance
                )
                .is_err()
            );
        }
        let narrow = DeflateConfig {
            window_bits: 9,
            ..config
        };
        assert!(ResidentConfig::new(narrow, 1, distance).is_err());
        let settings = ResidentConfig::new(config, 1, distance)?;
        let history = settings.history();
        assert!(Geometry::new(history, history, false, settings).is_err());
        assert!(Geometry::new(history + 2, history + 1, false, settings).is_err());
        assert!(Geometry::new(MAX_WINDOW + history + 1, history, false, settings).is_err());
        let maximum = Geometry::new(MAX_WINDOW + history, history, false, settings)?;
        assert_eq!(maximum.core as usize, MAX_WINDOW);
        assert_eq!(padded_input_end(3, 5)?, 8);
        assert_eq!(padded_input_end(3, 6)?, 12);
        assert!(padded_input_end(usize::MAX, 1).is_err());
        assert!(padded_input_end(u32::MAX as usize, 1).is_err());
        Ok(())
    }

    #[test]
    fn resident_reservation_bounds_are_monotone() -> Result<(), GpuMatchError> {
        for source in [0, 64 * 1024, MIB, 8 * MIB] {
            let mut previous = 0;
            for window in [
                MIB,
                2 * MIB,
                4 * MIB,
                8 * MIB,
                16 * MIB,
                32 * MIB,
                MAX_WINDOW,
            ] {
                let compressed = LaneCapacity::compression(window).bytes()?;
                let transcode = LaneCapacity::transcode(window, source).bytes()?;
                assert!(transcode >= compressed);
                assert!(transcode >= previous);
                previous = transcode;
            }
        }
        Ok(())
    }

    fn assert_idle_allocation_bounds(pool: &ResidentPool) -> Result<(), GpuMatchError> {
        let state = pool.state.lock().map_err(GpuMatchError::poisoned)?;
        for lane in &state.idle {
            assert!(
                lane.encoder.allocated_bytes()? <= lane.bytes,
                "retained allocations exceed {:?}",
                lane.capacity
            );
        }
        drop(state);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_resident_bounds_cover_actual_retained_allocations()
    -> Result<(), Box<dyn std::error::Error>> {
        let (backend, _) = super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        let window = NonZeroUsize::new(MIB).ok_or("window")?;
        let config = DeflateConfig::new(6);
        for size in [MIB / 8, MIB + 33_019] {
            let input = b"bounded CUDA workspace growth with history"
                .iter()
                .copied()
                .cycle()
                .take(size)
                .collect::<Vec<_>>();
            let limit = crate::compress_bound(input.len());
            let (source, code) = pool.compress(
                &input,
                limit,
                config,
                128,
                ResidentSchedule {
                    window,
                    parallel: false,
                },
                32_506,
            )?;
            assert_eq!(code, ReturnCode::Ok);
            assert_idle_allocation_bounds(pool)?;
            let options = crate::GpuTranscodeOptions {
                output_limit: limit,
                decoded_limit: u32::try_from(size)?,
                minimum_decoded_len: 0,
                config,
                search_budget: 128,
                window,
            };
            let result = pool
                .recompress_zlib(&source, options, 32_506)?
                .ok_or("transcode result")?;
            assert_eq!(result.code, ReturnCode::Ok);
            assert_eq!(result.decoded_len, Some(size));
            assert_idle_allocation_bounds(pool)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_resident_failed_lease_releases_reservation_and_reacquires()
    -> Result<(), Box<dyn std::error::Error>> {
        let (backend, _) = super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        let capacity = LaneCapacity::compression(MIB);
        let result = pool.acquire(capacity)?.run(|encoder| {
            let mut input = encoder.host_input.lock().map_err(GpuMatchError::poisoned)?;
            input.reserve(MIB)?;
            drop(input);
            Err::<(), _>(GpuMatchError::Message(
                "injected resident operation failure".into(),
            ))
        });
        assert!(result.is_err());
        let stats = pool.stats();
        assert_eq!(
            (stats.active_lanes, stats.idle_lanes, stats.reserved_bytes),
            (0, 0, 0)
        );
        let input = b"resident retry after retirement".repeat(2048);
        let (output, code) = pool.compress(
            &input,
            crate::compress_bound(input.len()),
            DeflateConfig::new(6),
            128,
            ResidentSchedule {
                window: NonZeroUsize::new(MIB).ok_or("window")?,
                parallel: false,
            },
            32_506,
        )?;
        assert_eq!(code, ReturnCode::Ok);
        let mut decoded = vec![0; input.len()];
        let (actual, code) =
            crate::decompress_slice(&mut decoded, &output, crate::InflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        assert_eq!(actual, input);
        let stats = pool.stats();
        assert_eq!(
            (stats.active_lanes, stats.idle_lanes, stats.reserved_bytes),
            (0, 1, capacity.bytes()?)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_resident_admission_reclaims_idle_size_classes() -> Result<(), Box<dyn std::error::Error>>
    {
        let (backend, _) = super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        let small = LaneCapacity::compression(MIB);
        let small_bytes = small.bytes()?;
        let count = (pool.budget / small_bytes).clamp(1, MAX_LANES);
        let leases = (0..count)
            .map(|_| pool.acquire(small))
            .collect::<Result<Vec<_>, _>>()?;
        let stats = pool.stats();
        assert_eq!(stats.active_lanes, count);
        assert_eq!(stats.peak_active_lanes, count);
        assert_eq!(stats.reserved_bytes, count * small_bytes);
        for lease in leases {
            lease.run(|_| Ok(()))?;
        }
        assert_eq!(pool.stats().idle_lanes, count);
        let large = LaneCapacity::transcode(16 * MIB, 8 * MIB);
        let lease = pool.acquire(large)?;
        let stats = pool.stats();
        assert_eq!(stats.active_lanes, 1);
        assert!(stats.reserved_bytes <= pool.budget || stats.idle_lanes == 0);
        assert!(stats.idle_lanes < MAX_LANES);
        assert!(
            lease
                .cached
                .as_ref()
                .is_some_and(|cached| cached.capacity.fits(large))
        );
        lease.run(|_| Ok(()))?;
        assert_eq!(pool.stats().active_lanes, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_resident_index_and_parse_are_exact() -> Result<(), Box<dyn std::error::Error>> {
        let (backend, _) = super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        let encoder = pool.acquire(LaneCapacity::compression(MIB))?;
        let reference = GpuMatchSearcher::new(Some("cuda-match:0"))?;
        let mut seed = 0x9e37_79b9u32;
        let random = (0..70_013)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed.to_le_bytes()[0] & 31
            })
            .collect::<Vec<_>>();
        let mut input = random.repeat(3);
        input.extend(b"abc".repeat(55_013));
        input.extend(random.iter().copied());
        let history = 30_017;
        let distance = 32_506;
        let budget = 128;
        let config = DeflateConfig::new(9);
        let settings = ResidentConfig::new(config, budget, distance)?;
        let g =
            Geometry::new(input.len(), history, true, settings)?.with_index_tiles(pool.index_tiles);
        let mut b = encoder.buffers.lock().map_err(GpuMatchError::poisoned)?;
        b.prepare(g)?;
        let mut device = encoder.host_input.lock().map_err(GpuMatchError::poisoned)?;
        let mut padded = vec![0x65; 3];
        padded.extend_from_slice(&input);
        device.reserve(padded.len().next_multiple_of(4))?;
        encoder
            .stream
            .memcpy_htod(&padded, device.write()?)
            .map_err(failure)?;
        let source = DeviceInput::new(device.read()?, 3, g)?;
        encoder.index_and_match(&mut b, source)?;
        let pred = encoder
            .stream
            .clone_dtoh(&b.predecessors.read()?.slice(..g.size as usize))
            .map_err(failure)?;
        let matches = encoder
            .stream
            .clone_dtoh(&b.matches.read()?.slice(..g.core as usize))
            .map_err(failure)?;
        let expected = build_predecessors(&input, distance)?;
        for (position, &value) in pred.iter().take(input.len() - 2).enumerate() {
            assert_eq!(
                usize::from(value),
                predecessor_distance(&expected, position),
                "position {position}"
            );
        }
        let dense = reference.search_with_max_dist(&input, budget, distance)?;
        assert_eq!(matches, dense.entries[history..]);
        encoder.parse(&mut b, source)?;
        let counts = encoder
            .stream
            .clone_dtoh(&b.counts.read()?.slice(..g.segments as usize))
            .map_err(failure)?;
        let actual = encoder
            .stream
            .clone_dtoh(&b.matches.read()?.slice(..g.core as usize))
            .map_err(failure)?;
        drop(b);
        drop(device);
        let mut expected = Vec::new();
        let mut pos = 0;
        while pos < matches.len() {
            let current = matches[pos];
            let len = current & 65535;
            let next = matches.get(pos + 1).copied().unwrap_or(0) & 65535;
            if len >= 3 && next <= len {
                expected.push(current);
                pos += len as usize;
            } else {
                expected.push(u32::from(input[history + pos]));
                pos += 1;
            }
        }
        let tokens = counts
            .iter()
            .enumerate()
            .flat_map(|(segment, &count)| {
                let start = segment * SEGMENT as usize;
                actual[start..start + count as usize].iter().copied()
            })
            .collect::<Vec<_>>();
        assert_eq!(tokens, expected);
        Ok(())
    }
}
