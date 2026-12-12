//! Vulkan resource ownership, command execution and shader specialization.

use std::{
    fmt,
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, Mutex, OnceLock, mpsc},
};

use bytemuck::cast_slice;
use wgpu::{
    Adapter, Backends, BindGroupDescriptor, BindGroupEntry, BindingResource, Buffer, BufferBinding,
    BufferUsages, CommandBuffer, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
    ComputePipelineDescriptor, Device, DeviceDescriptor, DeviceLostReason, DeviceType, ErrorFilter,
    ExperimentalFeatures, Features, Instance, InstanceDescriptor, Limits, MemoryHints,
    PipelineCompilationOptions, Queue, ShaderModuleDescriptor, Trace,
};

use super::{
    COOPERATIVE_SPAN, GpuBatch, GpuMatchError, GpuMatchTable, InputLayout, MAX_MATCH,
    PreparedGpuInput, SearchGeometry, WORKGROUP_SIZE, allocate_aligned,
};

const SHADER: &str = include_str!("vulkan.wgsl");

/// Construct a two-dimensional grid within the device's per-axis limit.
/// Every nonempty input byte maps to exactly one invocation; the shader
/// discards the padded final row and the padded final workgroup.
fn dispatch_grid(input_len: u32, max_dimension: u32) -> Result<(u32, u32), GpuMatchError> {
    let groups = input_len.div_ceil(WORKGROUP_SIZE);
    let columns = groups.min(max_dimension);
    if columns == 0 {
        return Err(GpuMatchError::Message(
            "GPU dispatch requires a nonempty input and grid".into(),
        ));
    }
    let rows = groups.div_ceil(columns);
    if rows > max_dimension {
        return Err(GpuMatchError::Message(format!(
            "GPU match dispatch requires {groups} workgroups, device grid is limited to {max_dimension} per axis"
        )));
    }
    Ok((columns, rows))
}

fn geometry(limits: &Limits) -> Result<SearchGeometry, GpuMatchError> {
    let params_bytes = size_of::<[u32; 4]>() as u64;
    let axis = u64::from(limits.max_compute_workgroups_per_dimension);
    let grid_positions = axis
        .saturating_mul(axis)
        .saturating_mul(u64::from(WORKGROUP_SIZE));
    let binding_positions = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        / size_of::<u32>() as u64;
    let max_part_len = usize::try_from(
        grid_positions
            .min(binding_positions)
            .min(u64::from(u32::MAX)),
    )
    .unwrap_or(usize::MAX);
    if max_part_len == 0
        || limits.max_buffer_size < params_bytes
        || limits.max_uniform_buffer_binding_size < params_bytes
    {
        return Err(GpuMatchError::Message(
            "GPU limits cannot represent a match-search dispatch".into(),
        ));
    }
    Ok(SearchGeometry {
        max_part_len,
        max_group_bytes: limits.max_buffer_size,
        alignment: u64::from(
            limits
                .min_storage_buffer_offset_alignment
                .max(limits.min_uniform_buffer_offset_alignment)
                .max(1),
        ),
    })
}

/// A native device loss is reported separately from wgpu's error scopes.
#[derive(Clone, Debug)]
struct VulkanDeviceLost {
    reason: DeviceLostReason,
    message: String,
}

impl fmt::Display for VulkanDeviceLost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Vulkan device lost ({:?}): {}",
            self.reason, self.message
        )
    }
}

impl core::error::Error for VulkanDeviceLost {}

struct VulkanDevice {
    raw: Device,
    lost: Arc<OnceLock<VulkanDeviceLost>>,
}

impl VulkanDevice {
    fn new(raw: Device) -> Self {
        let lost = Arc::new(OnceLock::new());
        let notification = Arc::clone(&lost);
        raw.set_device_lost_callback(move |reason, message| {
            let _ = notification.set(VulkanDeviceLost { reason, message });
        });
        Self { raw, lost }
    }

    fn check_alive(&self) -> Result<(), GpuMatchError> {
        if let Some(error) = self.lost.get() {
            return Err(GpuMatchError::caused_by(
                "Vulkan device unavailable",
                error.clone(),
            ));
        }
        Ok(())
    }

    /// Native wgpu scopes are thread-local and their pop futures are ready
    /// immediately. Check each phase before using any returned GPU handles.
    /// Drain all three scopes in reverse order, even after an error; prefer
    /// resource/driver errors over secondary invalid-resource validation.
    fn checked<T>(
        &self,
        context: &'static str,
        operation: impl FnOnce(&Device) -> T,
    ) -> Result<T, GpuMatchError> {
        self.check_alive()?;
        let validation = self.raw.push_error_scope(ErrorFilter::Validation);
        let internal = self.raw.push_error_scope(ErrorFilter::Internal);
        let memory = self.raw.push_error_scope(ErrorFilter::OutOfMemory);
        let value = operation(&self.raw);
        let (memory, internal, validation) = pollster::block_on(async {
            (
                memory.pop().await,
                internal.pop().await,
                validation.pop().await,
            )
        });
        if let Some(error) = memory.or(internal).or(validation) {
            return Err(GpuMatchError::caused_by(context, error));
        }
        self.check_alive()?;
        Ok(value)
    }

    fn create_buffer(
        &self,
        label: &'static str,
        usage: BufferUsages,
        capacity: u64,
    ) -> Result<Buffer, GpuMatchError> {
        self.checked("Vulkan buffer allocation failed", |device| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity,
                usage,
                mapped_at_creation: false,
            })
        })
    }

    fn poll(&self) -> Result<(), GpuMatchError> {
        self.check_alive()?;
        let result = self.raw.poll(wgpu::PollType::wait_indefinitely());
        self.check_alive()?;
        result.map_err(|error| GpuMatchError::caused_by("GPU poll failed", error))?;
        Ok(())
    }
}

/// A GPU work failure followed by a failed queue drain.
/// Preserve the original operation as the source and report the drain error
/// as well: the queue can no longer be trusted to release staged resources.
#[derive(Debug)]
struct VulkanWorkCleanupError {
    primary: GpuMatchError,
    cleanup: GpuMatchError,
}

impl fmt::Display for VulkanWorkCleanupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}; draining queued work also failed: {}",
            self.primary, self.cleanup
        )
    }
}

impl core::error::Error for VulkanWorkCleanupError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        Some(&self.primary)
    }
}

struct ReusableBuffer {
    buffer: Buffer,
    capacity: u64,
    usage: BufferUsages,
    label: &'static str,
}

impl ReusableBuffer {
    fn new(
        device: &VulkanDevice,
        label: &'static str,
        usage: BufferUsages,
    ) -> Result<Self, GpuMatchError> {
        let capacity = 4;
        let buffer = device.create_buffer(label, usage, capacity)?;
        Ok(Self {
            buffer,
            capacity,
            usage,
            label,
        })
    }

    fn ensure_capacity(
        &mut self,
        device: &VulkanDevice,
        required: u64,
        max_buffer_size: u64,
    ) -> Result<(), GpuMatchError> {
        if required <= self.capacity {
            return Ok(());
        }
        if required > max_buffer_size {
            return Err(GpuMatchError::Message(format!(
                "GPU {} buffer requires {required} bytes, device limit is {max_buffer_size}",
                self.label
            )));
        }
        let grown = required
            .checked_next_power_of_two()
            .unwrap_or(required)
            .min(max_buffer_size);
        let capacity = grown.max(required);
        self.buffer = device.create_buffer(self.label, self.usage, capacity)?;
        self.capacity = capacity;
        Ok(())
    }
}

impl PreparedGpuInput {
    const fn input_size(&self) -> u64 {
        (self.input_words.len() * size_of::<u32>()) as u64
    }

    const fn predecessors_size(&self) -> u64 {
        size_of_val(self.predecessors.as_slice()) as u64
    }

    fn result_size(&self) -> u64 {
        u64::from(self.input_len) * size_of::<u32>() as u64
    }
}

/// Exact buffer extents of one submission, established before locking
/// the reusable GPU workspace. Storage and uniform offsets are independent
/// because their device alignments can differ.
#[derive(Default)]
struct BatchLayout {
    input: u64,
    predecessors: u64,
    results: u64,
    params: u64,
    download: u64,
}

struct GpuDispatch<'a> {
    input: &'a PreparedGpuInput,
    grid: (u32, u32),
    input_offset: u64,
    predecessors_offset: u64,
    result_offset: u64,
    params_offset: u64,
    download: Range<usize>,
}

impl BatchLayout {
    fn place<'a>(
        &mut self,
        input: &'a PreparedGpuInput,
        limits: &Limits,
    ) -> Result<GpuDispatch<'a>, GpuMatchError> {
        let storage_alignment = u64::from(limits.min_storage_buffer_offset_alignment.max(1));
        let uniform_alignment = u64::from(limits.min_uniform_buffer_offset_alignment.max(1));
        for (name, size) in [
            ("input", input.input_size()),
            ("predecessors", input.predecessors_size()),
            ("results", input.result_size()),
        ] {
            if size > limits.max_storage_buffer_binding_size {
                return Err(GpuMatchError::Message(format!(
                    "GPU {name} binding for input {} requires {size} bytes, device limit is {}",
                    input.input_index, limits.max_storage_buffer_binding_size
                )));
            }
        }
        let params_size = size_of_val(&input.params) as u64;
        if params_size > limits.max_uniform_buffer_binding_size {
            return Err(GpuMatchError::Message(format!(
                "GPU parameter binding requires {params_size} bytes, device limit is {}",
                limits.max_uniform_buffer_binding_size
            )));
        }
        let input_offset =
            allocate_aligned(&mut self.input, input.input_size(), storage_alignment)?;
        let predecessors_offset = allocate_aligned(
            &mut self.predecessors,
            input.predecessors_size(),
            storage_alignment,
        )?;
        let result_offset =
            allocate_aligned(&mut self.results, input.result_size(), storage_alignment)?;
        let params_offset = allocate_aligned(&mut self.params, params_size, uniform_alignment)?;
        let start = self.download;
        self.download = start.checked_add(input.result_size()).ok_or_else(|| {
            GpuMatchError::Message("GPU download buffer layout overflowed".into())
        })?;
        // Reject host-address-space overflow before mapping a GPU buffer.
        let host_index = |offset| {
            usize::try_from(offset).map_err(|error| {
                GpuMatchError::caused_by("GPU readback exceeds host address space", error)
            })
        };
        let download = host_index(start)?..host_index(self.download)?;
        Ok(GpuDispatch {
            input,
            grid: dispatch_grid(input.input_len, limits.max_compute_workgroups_per_dimension)?,
            input_offset,
            predecessors_offset,
            result_offset,
            params_offset,
            download,
        })
    }
}

/// Vulkan-specific placement borrows the prepared inputs, without copying
/// their packed buffers or predecessors into a second owned batch.
struct VulkanBatch<'a> {
    layout: BatchLayout,
    dispatches: Vec<GpuDispatch<'a>>,
}

impl<'a> VulkanBatch<'a> {
    fn plan(inputs: &'a [PreparedGpuInput], limits: &Limits) -> Result<Self, GpuMatchError> {
        let mut layout = BatchLayout::default();
        let dispatches = inputs
            .iter()
            .map(|input| layout.place(input, limits))
            .collect::<Result<Vec<_>, _>>()?;
        // Validate total buffer extents as well as individual bindings
        // before acquiring the shared workspace or issuing GPU commands.
        if [
            layout.input,
            layout.predecessors,
            layout.results,
            layout.params,
            layout.download,
        ]
        .into_iter()
        .any(|size| size > limits.max_buffer_size)
        {
            return Err(GpuMatchError::Message(
                "GPU batch layout exceeds device buffer size".into(),
            ));
        }
        Ok(Self { layout, dispatches })
    }
}

struct GpuWorkspace {
    input: ReusableBuffer,
    predecessors: ReusableBuffer,
    results: ReusableBuffer,
    params: ReusableBuffer,
    download: ReusableBuffer,
}

impl GpuWorkspace {
    fn new(device: &VulkanDevice) -> Result<Self, GpuMatchError> {
        Ok(Self {
            input: ReusableBuffer::new(
                device,
                "match input workspace",
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            )?,
            predecessors: ReusableBuffer::new(
                device,
                "match predecessor workspace",
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            )?,
            results: ReusableBuffer::new(
                device,
                "match result workspace",
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            )?,
            params: ReusableBuffer::new(
                device,
                "match parameter workspace",
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            )?,
            download: ReusableBuffer::new(
                device,
                "match download workspace",
                BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            )?,
        })
    }

    fn ensure_batch(
        &mut self,
        device: &VulkanDevice,
        layout: &BatchLayout,
        max_buffer_size: u64,
    ) -> Result<(), GpuMatchError> {
        for (buffer, size) in [
            (&mut self.input, layout.input),
            (&mut self.predecessors, layout.predecessors),
            (&mut self.results, layout.results),
            (&mut self.params, layout.params),
            (&mut self.download, layout.download),
        ] {
            buffer.ensure_capacity(device, size, max_buffer_size)?;
        }
        Ok(())
    }

    fn upload(&self, queue: &Queue, dispatches: &[GpuDispatch<'_>]) {
        for dispatch in dispatches {
            queue.write_buffer(
                &self.input.buffer,
                dispatch.input_offset,
                cast_slice(&dispatch.input.input_words),
            );
            queue.write_buffer(
                &self.predecessors.buffer,
                dispatch.predecessors_offset,
                cast_slice(&dispatch.input.predecessors),
            );
            queue.write_buffer(
                &self.params.buffer,
                dispatch.params_offset,
                cast_slice(&dispatch.input.params),
            );
        }
    }

    fn readback(
        &self,
        device: &VulkanDevice,
        batch: &VulkanBatch<'_>,
        tables: &mut [GpuMatchTable],
    ) -> Result<(), GpuMatchError> {
        let download = &self.download.buffer;
        let slice = download.slice(0..batch.layout.download);
        let (sender, receiver) = mpsc::sync_channel(1);
        device.checked("Vulkan map request failed", |_| {
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        })?;
        device.poll()?;
        // The native wait invokes callbacks before returning. Do not block
        // forever if a backend unexpectedly failed to deliver the callback.
        receiver
            .try_recv()
            .map_err(|error| {
                GpuMatchError::caused_by("GPU download callback did not complete", error)
            })?
            .map_err(|error| GpuMatchError::caused_by("GPU result download failed", error))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMatchError::caused_by("GPU mapped range failed", error))?;
        for dispatch in &batch.dispatches {
            let words = mapped[dispatch.download.clone()].as_chunks::<4>().0;
            tables[dispatch.input.input_index] = GpuMatchTable::from_device_words(
                words,
                dispatch.input.input_len,
                dispatch.input.params[1],
            )?;
        }
        drop(mapped);
        device.checked("Vulkan unmap failed", |_| download.unmap())
    }
}

/// Only a complete submission/readback returns a workspace to this slot.
/// If staged resources cannot be drained, prevent further allocation on the
/// same queue instead of allowing an unbounded sequence of failed batches.
enum VulkanWorkspaceSlot {
    Vacant,
    Ready(Box<GpuWorkspace>),
    Retired(Arc<VulkanWorkCleanupError>),
}

impl VulkanWorkspaceSlot {
    fn take(&mut self, device: &VulkanDevice) -> Result<Box<GpuWorkspace>, GpuMatchError> {
        match core::mem::replace(self, Self::Vacant) {
            Self::Ready(workspace) => Ok(workspace),
            Self::Vacant => GpuWorkspace::new(device).map(Box::new),
            Self::Retired(error) => {
                let result =
                    GpuMatchError::caused_by("Vulkan workspace retired", Arc::clone(&error));
                *self = Self::Retired(error);
                Err(result)
            }
        }
    }

    fn work_failed(
        &mut self,
        primary: GpuMatchError,
        cleanup: Result<(), GpuMatchError>,
    ) -> GpuMatchError {
        match cleanup {
            Ok(()) => primary,
            Err(cleanup) => {
                let error = Arc::new(VulkanWorkCleanupError { primary, cleanup });
                *self = Self::Retired(Arc::clone(&error));
                GpuMatchError::caused_by("Vulkan work and cleanup failed", error)
            }
        }
    }
}

pub(super) struct VulkanBackend {
    device: VulkanDevice,
    geometry: SearchGeometry,
    queue: Queue,
    packed_pipeline: ComputePipeline,
    aligned_pipeline: ComputePipeline,
    workspace: Mutex<VulkanWorkspaceSlot>,
}

impl VulkanBackend {
    pub(super) const fn geometry(&self) -> SearchGeometry {
        self.geometry
    }

    pub(super) fn limits(&self) -> Limits {
        self.device.raw.limits()
    }

    pub(super) fn new(adapter_filter: Option<&str>) -> Result<(Self, String), GpuMatchError> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::VULKAN,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = select_adapter(&instance, adapter_filter)?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            required_features: Features::default(),
            required_limits: Limits::default(),
            default_queue: wgpu::QueueDescriptor::default(),
            memory_hints: MemoryHints::default(),
            experimental_features: ExperimentalFeatures::disabled(),
            trace: Trace::default(),
            label: Some("zlib-rs gpu match search"),
        }))
        .map_err(|error| GpuMatchError::caused_by("failed to create GPU device", error))?;

        let geometry = geometry(&device.limits())?;
        let device = VulkanDevice::new(device);
        let create_pipeline = |aligned: bool| -> Result<ComputePipeline, GpuMatchError> {
            // Generate a constant-specialized module, rather than leaving
            // per-candidate layout branches or driver override resolution.
            let module = device.checked("Vulkan shader creation failed", |device| device.create_shader_module(ShaderModuleDescriptor {
                label: Some("zlib whole-input match search"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("const aligned_input: bool = {aligned};\nconst max_match: u32 = {MAX_MATCH}u;\nconst group_size: u32 = {WORKGROUP_SIZE}u;\nconst cooperative_span: u32 = {COOPERATIVE_SPAN}u;\n{SHADER}").into(),
                ),
            }))?;
            device.checked("Vulkan pipeline creation failed", |device| {
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some("whole-input match search"),
                    layout: None,
                    module: &module,
                    entry_point: Some("search"),
                    compilation_options: PipelineCompilationOptions::default(),
                    cache: None,
                })
            })
        };
        let packed_pipeline = create_pipeline(false)?;
        let aligned_pipeline = create_pipeline(true)?;

        let workspace = Mutex::new(VulkanWorkspaceSlot::Ready(Box::new(GpuWorkspace::new(
            &device,
        )?)));
        Ok((
            Self {
                device,
                geometry,
                queue,
                packed_pipeline,
                aligned_pipeline,
                workspace,
            },
            adapter_name,
        ))
    }

    pub(super) fn execute(&self, batch: &mut GpuBatch) -> Result<(), GpuMatchError> {
        let limits = self.limits();
        let plan = VulkanBatch::plan(&batch.inputs, &limits)?;
        let mut reusable = self.workspace.lock().map_err(GpuMatchError::poisoned)?;
        let mut workspace = reusable.take(&self.device)?;
        self.device.check_alive()?;
        workspace.ensure_batch(&self.device, &plan.layout, limits.max_buffer_size)?;
        // Record commands before staging writes so an encoding failure
        // cannot strand pending writes in the queue.
        let commands = self
            .device
            .checked("Vulkan command encoding failed", |device| {
                self.encode_batch(device, &workspace, &plan.dispatches)
            })?;
        let submitted = self
            .device
            .checked("Vulkan upload failed", |_| {
                workspace.upload(&self.queue, &plan.dispatches);
            })
            .and_then(|()| {
                self.device.checked("Vulkan queue submission failed", |_| {
                    self.queue.submit(Some(commands))
                })
            });
        if let Err(primary) = submitted {
            // Some writes may already be staged even if upload or submit
            // failed. Flush them without dispatching further compute work,
            // and wait for retirement before releasing their workspace.
            let cleanup = self
                .device
                .checked("Vulkan staged-write cleanup failed", |_| {
                    self.queue.submit([])
                })
                .and_then(|_| self.device.poll());
            return Err(reusable.work_failed(primary, cleanup));
        }
        // A map request can fail before the submitted work has finished.
        // Drain that work too, rather than freeing the slot for an unlimited
        // sequence of failed in-flight workspaces. Dropping the workspace
        // cancels any remaining mapping; only complete readback permits reuse.
        if let Err(primary) = workspace.readback(&self.device, &plan, &mut batch.tables) {
            return Err(reusable.work_failed(primary, self.device.poll()));
        }
        *reusable = VulkanWorkspaceSlot::Ready(workspace);
        drop(reusable);
        Ok(())
    }

    fn encode_batch(
        &self,
        device: &Device,
        workspace: &GpuWorkspace,
        dispatches: &[GpuDispatch<'_>],
    ) -> CommandBuffer {
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("whole-input match batch command encoder"),
        });
        let packed_layout = self.packed_pipeline.get_bind_group_layout(0);
        let aligned_layout = self.aligned_pipeline.get_bind_group_layout(0);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("whole-input match batch"),
            timestamp_writes: None,
        });
        for dispatch in dispatches {
            let item = dispatch.input;
            let (pipeline, layout) = match item.input_layout {
                InputLayout::Packed => (&self.packed_pipeline, &packed_layout),
                InputLayout::Aligned => (&self.aligned_pipeline, &aligned_layout),
            };
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("whole-input packed match buffers"),
                layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &workspace.input.buffer,
                            offset: dispatch.input_offset,
                            size: NonZeroU64::new(item.input_size()),
                        }),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &workspace.predecessors.buffer,
                            offset: dispatch.predecessors_offset,
                            size: NonZeroU64::new(item.predecessors_size()),
                        }),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &workspace.results.buffer,
                            offset: dispatch.result_offset,
                            size: NonZeroU64::new(item.result_size()),
                        }),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &workspace.params.buffer,
                            offset: dispatch.params_offset,
                            size: NonZeroU64::new(size_of_val(&item.params) as u64),
                        }),
                    },
                ],
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch.grid.0, dispatch.grid.1, 1);
        }
        drop(pass);
        for dispatch in dispatches {
            encoder.copy_buffer_to_buffer(
                &workspace.results.buffer,
                dispatch.result_offset,
                &workspace.download.buffer,
                dispatch.download.start as u64,
                dispatch.input.result_size(),
            );
        }
        encoder.finish()
    }
}

fn select_adapter(instance: &Instance, filter: Option<&str>) -> Result<Adapter, GpuMatchError> {
    let adapters = pollster::block_on(instance.enumerate_adapters(Backends::VULKAN));
    let adapter = if let Some(filter) = filter {
        let filter = filter.to_ascii_lowercase();
        adapters.into_iter().find(|adapter| {
            adapter
                .get_info()
                .name
                .to_ascii_lowercase()
                .contains(&filter)
        })
    } else {
        adapters
            .into_iter()
            .max_by_key(|adapter| device_type_rank(adapter.get_info().device_type))
    };
    adapter.ok_or_else(|| {
        GpuMatchError::Message(format!(
            "no Vulkan adapter matched {}",
            filter.unwrap_or("the default selection")
        ))
    })
}

const fn device_type_rank(device_type: DeviceType) -> u8 {
    match device_type {
        DeviceType::DiscreteGpu => 5,
        DeviceType::IntegratedGpu => 4,
        DeviceType::VirtualGpu => 3,
        DeviceType::Cpu => 2,
        DeviceType::Other => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        DEFAULT_MAX_DIST, InputPreparation, PreparedSearch, prepare_input, prepare_serial,
    };
    use super::*;

    #[test]
    fn batch_plan_retains_local_slots_and_aligned_gpu_ranges() -> Result<(), GpuMatchError> {
        let limits = Limits {
            min_storage_buffer_offset_alignment: 256,
            min_uniform_buffer_offset_alignment: 512,
            ..Limits::default()
        };
        let make = || -> Result<Vec<PreparedSearch>, GpuMatchError> {
            Ok(vec![
                prepare_input(0, b"", 32, DEFAULT_MAX_DIST, InputPreparation::Vulkan)?,
                prepare_input(
                    1,
                    &[b'a'; 127],
                    32,
                    DEFAULT_MAX_DIST,
                    InputPreparation::Forced(InputLayout::Packed),
                )?,
                prepare_input(2, b"abc", 32, DEFAULT_MAX_DIST, InputPreparation::Vulkan)?,
                prepare_input(
                    3,
                    &[b'b'; 131],
                    32,
                    DEFAULT_MAX_DIST,
                    InputPreparation::Forced(InputLayout::Aligned),
                )?,
            ])
        };
        let batch = GpuBatch::new(make()?)?;
        let plan = VulkanBatch::plan(&batch.inputs, &limits)?;
        assert_eq!(batch.tables.len(), 4);
        assert_eq!(batch.tables[2].entries, [0; 3]);
        assert_eq!(plan.dispatches.len(), 2);
        let first = &plan.dispatches[0];
        let second = &plan.dispatches[1];
        assert_eq!(first.input.input_index, 1);
        assert_eq!(second.input.input_index, 3);
        assert_eq!(first.download, 0..127 * 4);
        assert_eq!(second.download, 127 * 4..258 * 4);
        assert_eq!(plan.layout.download, 258 * 4);
        for offset in [
            second.input_offset,
            second.predecessors_offset,
            second.result_offset,
        ] {
            assert_ne!(offset, 0);
            assert_eq!(offset % 256, 0);
        }
        assert_eq!(second.params_offset, 512);
        assert!(plan.layout.input >= second.input_offset + second.input.input_size());
        assert!(plan.layout.results >= second.result_offset + second.input.result_size());
        assert!(
            VulkanBatch::plan(
                &batch.inputs,
                &Limits {
                    max_buffer_size: 512,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            VulkanBatch::plan(
                &batch.inputs,
                &Limits {
                    max_storage_buffer_binding_size: 64,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            VulkanBatch::plan(
                &batch.inputs,
                &Limits {
                    max_uniform_buffer_binding_size: 8,
                    ..limits
                }
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn dispatch_grid_covers_workgroup_boundaries() -> Result<(), GpuMatchError> {
        let group = WORKGROUP_SIZE;
        for (length, x, y) in [
            (1, 1, 1),
            (group, 1, 1),
            (group + 1, 2, 1),
            (group * 7, 7, 1),
            (group * 7 + 1, 7, 2),
            (group * 49, 7, 7),
        ] {
            assert_eq!(dispatch_grid(length, 7)?, (x, y));
        }
        assert!(dispatch_grid(0, 7).is_err());
        assert!(dispatch_grid(1, 0).is_err());
        assert!(dispatch_grid(group * 49 + 1, 7).is_err());
        let (x, y) = dispatch_grid(u32::MAX, u16::MAX.into())?;
        assert!(u16::try_from(x).is_ok() && u16::try_from(y).is_ok());
        assert!(x * y >= u32::MAX.div_ceil(group));
        assert!((x - 1) + (y - 1) * x < u32::MAX / group + x);
        Ok(())
    }

    fn assert_vulkan_validation_error<T>(
        result: Result<T, GpuMatchError>,
        operation: &'static str,
    ) -> Result<(), GpuMatchError> {
        use core::error::Error;
        let error = result
            .err()
            .ok_or_else(|| GpuMatchError::Message(format!("{operation} unexpectedly succeeded")))?;
        assert!(
            matches!(&error, GpuMatchError::Operation { context, .. } if *context == operation),
            "{error}"
        );
        assert!(matches!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<wgpu::Error>()),
            Some(wgpu::Error::Validation { .. })
        ));
        Ok(())
    }

    #[test]
    fn vulkan_failed_staging_cleanup_retires_slot() {
        use core::error::Error;
        let mut slot = VulkanWorkspaceSlot::Vacant;
        let primary = GpuMatchError::Message("upload fixture".into());
        let error = slot.work_failed(primary, Ok(()));
        assert!(matches!(&error, GpuMatchError::Message(message) if message == "upload fixture"));
        assert!(matches!(slot, VulkanWorkspaceSlot::Vacant));
        let error = slot.work_failed(error, Err(GpuMatchError::Message("cleanup fixture".into())));
        let VulkanWorkspaceSlot::Retired(retirement) = slot else {
            unreachable!("failed drain must retire slot");
        };
        assert_eq!(retirement.primary.to_string(), "upload fixture");
        assert_eq!(retirement.cleanup.to_string(), "cleanup fixture");
        assert!(
            error
                .source()
                .and_then(Error::source)
                .is_some_and(|source| source.to_string() == "upload fixture")
        );
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn vulkan_resource_errors_preserve_sources_and_scope_balance() -> Result<(), GpuMatchError> {
        let (backend, _) = VulkanBackend::new(None)?;
        let device = &backend.device;
        // Storage plus MAP_READ requires an optional feature not enabled by
        // this backend. Exercise a real backend validation error, not a
        // mocked result or an allocation that might exhaust physical VRAM.
        assert_vulkan_validation_error(
            device.create_buffer(
                "invalid mapped storage",
                BufferUsages::STORAGE | BufferUsages::MAP_READ,
                4,
            ),
            "Vulkan buffer allocation failed",
        )?;
        assert_vulkan_validation_error(
            device.checked("Vulkan shader creation failed", |raw| {
                raw.create_shader_module(ShaderModuleDescriptor {
                    label: Some("invalid shader fixture"),
                    source: wgpu::ShaderSource::Wgsl("not a shader".into()),
                })
            }),
            "Vulkan shader creation failed",
        )?;
        let valid = device.create_buffer("valid storage", BufferUsages::STORAGE, 4)?;
        assert_eq!(valid.size(), 4);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn vulkan_failed_batch_retires_workspace_and_recovers() -> Result<(), GpuMatchError> {
        enum Failure {
            Encoding,
            Upload,
            Map,
        }
        let (backend, _) = VulkanBackend::new(None)?;
        let input = b"Vulkan workspace failure recovery".repeat(128);
        let make_batch = || {
            GpuBatch::new(prepare_serial(
                &[&input],
                7,
                DEFAULT_MAX_DIST,
                InputPreparation::Forced(InputLayout::Packed),
            )?)
        };
        let mut valid = make_batch()?;
        backend.execute(&mut valid)?;
        let expected = valid.tables[0].entries.clone();
        for (phase, context) in [
            (Failure::Encoding, "Vulkan command encoding failed"),
            (Failure::Upload, "Vulkan upload failed"),
            (Failure::Map, "Vulkan map request failed"),
        ] {
            let mut invalid = make_batch()?;
            {
                let mut slot = backend.workspace.lock().map_err(GpuMatchError::poisoned)?;
                let VulkanWorkspaceSlot::Ready(workspace) = &mut *slot else {
                    return Err(GpuMatchError::Message(
                        "expected reusable Vulkan workspace".into(),
                    ));
                };
                match phase {
                    Failure::Encoding => {
                        // This resource can be uploaded but cannot be bound as storage.
                        workspace.input.buffer = backend.device.create_buffer(
                            "unbound input fixture",
                            BufferUsages::COPY_DST,
                            workspace.input.capacity,
                        )?;
                    }
                    // Read-only storage is valid for binding but not upload.
                    // Other queued writes must be drained before recovery.
                    Failure::Upload => {
                        workspace.input.buffer = backend.device.create_buffer(
                            "non-uploadable input fixture",
                            BufferUsages::STORAGE,
                            workspace.input.capacity,
                        )?;
                    }
                    // Copy is valid but mapping must be rejected before wait.
                    Failure::Map => {
                        workspace.download.buffer = backend.device.create_buffer(
                            "unmappable download fixture",
                            BufferUsages::COPY_DST,
                            workspace.download.capacity,
                        )?;
                    }
                }
                drop(slot);
            }
            assert_vulkan_validation_error(backend.execute(&mut invalid), context)?;
            assert!(matches!(
                *backend.workspace.lock().map_err(GpuMatchError::poisoned)?,
                VulkanWorkspaceSlot::Vacant
            ));
            let mut valid = make_batch()?;
            backend.execute(&mut valid)?;
            assert_eq!(valid.tables[0].entries, expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn vulkan_destroyed_device_retains_loss_reason() -> Result<(), GpuMatchError> {
        use core::error::Error;
        let (backend, _) = VulkanBackend::new(None)?;
        backend.device.raw.destroy();
        let error = backend.device.poll().err().ok_or_else(|| {
            GpuMatchError::Message("destroyed device was not reported lost".into())
        })?;
        assert!(matches!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<VulkanDeviceLost>()),
            Some(VulkanDeviceLost {
                reason: DeviceLostReason::Destroyed,
                ..
            })
        ));
        let error = backend
            .device
            .create_buffer("rejected after destruction", BufferUsages::STORAGE, 4)
            .err()
            .ok_or_else(|| GpuMatchError::Message("destroyed device accepted allocation".into()))?;
        assert!(matches!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<VulkanDeviceLost>()),
            Some(VulkanDeviceLost {
                reason: DeviceLostReason::Destroyed,
                ..
            })
        ));
        Ok(())
    }
}
