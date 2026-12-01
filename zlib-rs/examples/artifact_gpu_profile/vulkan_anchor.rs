use std::{error::Error, sync::mpsc};
use wgpu::{util::DeviceExt, *};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_BATCH: usize = 64 * 1024 * 1024;
const GRID: u32 = 32768;

pub(super) struct VulkanAnchors {
    device: Device,
    queue: Queue,
    build: ComputePipeline,
    query: ComputePipeline,
}
fn u32_word(value: usize) -> Result<u32> {
    Ok(u32::try_from(value)?)
}
fn padded(arena: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let start = arena.len();
    arena.extend_from_slice(bytes);
    arena.resize(arena.len().next_multiple_of(4) + 4, 0);
    start
}
impl VulkanAnchors {
    pub(super) fn new(filter: &str) -> Result<Self> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::VULKAN,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.enumerate_adapters(Backends::VULKAN))
            .into_iter()
            .find(|a| {
                a.get_info().device_type != DeviceType::Cpu
                    && a.get_info()
                        .name
                        .to_lowercase()
                        .contains(&filter.to_lowercase())
            })
            .ok_or("no matching hardware Vulkan adapter")?;
        eprintln!("vulkan_anchor_adapter={}", adapter.get_info().name);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("artifact reference search"),
            required_features: Features::empty(),
            required_limits: Limits::default(),
            memory_hints: MemoryHints::default(),
            experimental_features: ExperimentalFeatures::disabled(),
            trace: Trace::default(),
        }))?;
        let scope = device.push_error_scope(ErrorFilter::Validation);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("artifact anchors"),
            source: ShaderSource::Wgsl(include_str!("vulkan_anchor.wgsl").into()),
        });
        let make = |name| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let build = make("index_batch");
        let query = make("query_batch");
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.into());
        }
        Ok(Self {
            device,
            queue,
            build,
            query,
        })
    }
    pub(super) fn candidates(&self, pairs: &[(&[u8], &[u8])], bits: u32) -> Result<Vec<Vec<u32>>> {
        if !(1..=4).contains(&bits) {
            return Err("invalid density".into());
        }
        let mut bases = Vec::new();
        let mut targets = Vec::new();
        let mut jobs = Vec::new();
        let mut itasks = Vec::new();
        let mut qtasks = Vec::new();
        let mut slots = 0usize;
        let mut words = 0usize;
        let mut extents = Vec::new();
        for (i, &(base, target)) in pairs.iter().enumerate() {
            if base.len() + target.len() > MAX_BATCH {
                return Err("artifact too large".into());
            }
            let count = base
                .len()
                .div_ceil(1usize << bits)
                .max(1)
                .next_power_of_two()
                * 2;
            let n = target.len().div_ceil(32) * 2;
            for x in [
                padded(&mut bases, base),
                base.len(),
                padded(&mut targets, target),
                target.len(),
                slots,
                count - 1,
                words,
                bits as usize,
            ] {
                jobs.push(u32_word(x)?);
            }
            extents.push(words..words + n);
            slots += count;
            words += n;
            for pos in (0..base.len()).step_by(256) {
                itasks.extend([u32_word(i)?, u32_word(pos)?]);
            }
            for pos in (0..target.len()).step_by(256) {
                qtasks.extend([u32_word(i)?, u32_word(pos)?]);
            }
        }
        if words == 0 {
            return Ok(vec![Vec::new(); pairs.len()]);
        }
        if bases.len() + targets.len() > MAX_BATCH || slots * 4 > 128 * 1024 * 1024 {
            return Err("Vulkan batch limit".into());
        }
        let dev = &self.device;
        let scope = dev.push_error_scope(ErrorFilter::Validation);
        let init = |label, bytes: &[u8]| {
            dev.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: BufferUsages::STORAGE,
            })
        };
        let buffer = |label, size, usage| {
            dev.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                mapped_at_creation: false,
                usage,
            })
        };
        let base = init("base", &bases);
        let target = init("target", &targets);
        let descriptor = init("jobs", bytemuck::cast_slice(&jobs));
        let table = buffer("atomic offsets", (slots * 4) as u64, BufferUsages::STORAGE);
        let output = buffer(
            "candidates",
            (words * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let download = buffer(
            "readback",
            (words * 4) as u64,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let mut encoder = dev.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("anchor batch"),
        });
        fn entry(binding: u32, buf: &Buffer) -> BindGroupEntry<'_> {
            BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }
        }
        if !itasks.is_empty() {
            let tasks = init("index tasks", bytemuck::cast_slice(&itasks));
            let bind = dev.create_bind_group(&BindGroupDescriptor {
                label: Some("index"),
                layout: &self.build.get_bind_group_layout(0),
                entries: &[
                    entry(0, &base),
                    entry(2, &table),
                    entry(3, &descriptor),
                    entry(4, &tasks),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.build);
            pass.set_bind_group(0, &bind, &[]);
            let n = u32_word(itasks.len() / 2)?;
            pass.dispatch_workgroups(n.min(GRID), n.div_ceil(GRID), 1);
        }
        let tasks = init("query tasks", bytemuck::cast_slice(&qtasks));
        let bind = dev.create_bind_group(&BindGroupDescriptor {
            label: Some("query"),
            layout: &self.query.get_bind_group_layout(0),
            entries: &[
                entry(0, &base),
                entry(1, &target),
                entry(2, &table),
                entry(3, &descriptor),
                entry(4, &tasks),
                entry(5, &output),
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.query);
            pass.set_bind_group(0, &bind, &[]);
            let n = u32_word(qtasks.len() / 2)?;
            pass.dispatch_workgroups(n.min(GRID), n.div_ceil(GRID), 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &download, 0, (words * 4) as u64);
        self.queue.submit([encoder.finish()]);
        let slice = download.slice(..);
        let (send, recv) = mpsc::sync_channel(1);
        slice.map_async(MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        dev.poll(PollType::wait_indefinitely())?;
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.into());
        }
        recv.try_recv()??;
        let mapped = slice.get_mapped_range()?;
        let candidates: &[u32] = bytemuck::cast_slice(&mapped);
        let results = extents
            .into_iter()
            .map(|r| candidates[r].to_vec())
            .collect();
        drop(mapped);
        download.unmap();
        Ok(results)
    }
}
