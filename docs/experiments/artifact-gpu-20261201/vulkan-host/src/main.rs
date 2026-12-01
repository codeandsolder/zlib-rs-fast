//! Verify GPU access to caller-owned, aligned host allocations on an UMA GPU.
//! Reversible transform measures memory movement, not a compression codec.
use ash::{Entry, vk};
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    error::Error,
    ffi::{CStr, c_void},
    fs::{self, File},
    io::Read,
    path::Path,
    ptr::NonNull,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
#[repr(C)]
struct Timespec {
    seconds: i64,
    nanos: i64,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
}
fn cpu_ms() -> Result<f64> {
    let mut t = Timespec {
        seconds: 0,
        nanos: 0,
    };
    if unsafe { clock_gettime(2, &mut t) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(t.seconds as f64 * 1000.0 + t.nanos as f64 / 1e6)
}
struct HostBuffer<'a> {
    device: &'a ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: NonNull<u8>,
    layout: Option<Layout>,
    capacity: usize,
    flags: vk::MemoryPropertyFlags,
}
impl HostBuffer<'_> {
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.capacity) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity) }
    }
}
impl Drop for HostBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            // The caller has waited on the dispatch fence before host access
            // and before releasing the imported allocation.
            let _ = self.device.device_wait_idle();
            if self.layout.is_none() {
                self.device.unmap_memory(self.memory);
            }
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
            if let Some(layout) = self.layout {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}
struct Context {
    _entry: Entry,
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    family: u32,
    queue: vk::Queue,
    alignment: usize,
    host: ash::ext::external_memory_host::Device,
}
impl Context {
    fn new() -> Result<Self> {
        unsafe {
            let entry = Entry::load()?;
            let application = vk::ApplicationInfo::default()
                .application_name(c"host-memory-experiment")
                .api_version(vk::API_VERSION_1_1);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&application),
                None,
            )?;
            let physical = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find(|p| {
                    instance.get_physical_device_properties(*p).device_type
                        == vk::PhysicalDeviceType::INTEGRATED_GPU
                })
                .ok_or("no integrated Vulkan GPU")?;
            let props = instance.get_physical_device_properties(physical);
            let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host_props);
            instance.get_physical_device_properties2(physical, &mut props2);
            let alignment = usize::try_from(host_props.min_imported_host_pointer_alignment)?;
            if !alignment.is_power_of_two() {
                return Err("invalid host import alignment".into());
            }
            let info = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut external = vk::ExternalBufferProperties::default();
            instance.get_physical_device_external_buffer_properties(physical, &info, &mut external);
            if !external
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            {
                return Err("host allocation cannot be imported as storage buffer".into());
            }
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0)
                .ok_or("no compute queue")? as u32;
            let priority = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priority)];
            let ext = [ash::ext::external_memory_host::NAME.as_ptr()];
            let device = instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&ext),
                None,
            )?;
            let queue = device.get_device_queue(family, 0);
            let host = ash::ext::external_memory_host::Device::new(&instance, &device);
            eprintln!(
                "GPU {}, min import alignment {alignment}, buffer import flags {:?}",
                CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy(),
                external.external_memory_properties.external_memory_features
            );
            Ok(Self {
                _entry: entry,
                instance,
                device,
                physical,
                family,
                queue,
                alignment,
                host,
            })
        }
    }
    fn buffer(&self, capacity: usize, import: bool) -> Result<HostBuffer<'_>> {
        unsafe {
            let device = &self.device;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut info = vk::BufferCreateInfo::default()
                .size(capacity as u64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if import {
                info = info.push_next(&mut external);
            }
            let buffer = device.create_buffer(&info, None)?;
            let req = device.get_buffer_memory_requirements(buffer);
            let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default();
            let mut allocation = None;
            let mut bits = req.memory_type_bits;
            let mut size = req.size;
            if import {
                let align = self.alignment.max(usize::try_from(req.alignment)?);
                let layout = Layout::from_size_align(
                    usize::try_from(req.size)?.next_multiple_of(align),
                    align,
                )?;
                let ptr = NonNull::new(alloc_zeroed(layout)).ok_or("host allocation failed")?;
                let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
                let result = (self.host.fp().get_memory_host_pointer_properties_ext)(
                    device.handle(),
                    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                    ptr.as_ptr().cast(),
                    &mut properties,
                );
                if result != vk::Result::SUCCESS {
                    dealloc(ptr.as_ptr(), layout);
                    device.destroy_buffer(buffer, None);
                    return Err(result.into());
                }
                bits &= properties.memory_type_bits;
                size = layout.size() as u64;
                allocation = Some((ptr, layout));
                import_info = import_info
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                    .host_pointer(ptr.as_ptr().cast::<c_void>());
            }
            let types = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let selected = (0..types.memory_type_count)
                .filter(|i| bits & (1 << i) != 0)
                .filter(|i| {
                    types.memory_types[*i as usize]
                        .property_flags
                        .contains(required)
                })
                .max_by_key(|i| {
                    let f = types.memory_types[*i as usize].property_flags;
                    (
                        f.contains(vk::MemoryPropertyFlags::HOST_CACHED),
                        f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                    )
                });
            let Some(index) = selected else {
                if let Some((ptr, layout)) = allocation {
                    dealloc(ptr.as_ptr(), layout);
                }
                device.destroy_buffer(buffer, None);
                return Err(format!("no compatible coherent host type, bits {bits:#x}").into());
            };
            let flags = types.memory_types[index as usize].property_flags;
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(index);
            if import {
                alloc = alloc.push_next(&mut import_info);
            }
            let memory = match device.allocate_memory(&alloc, None) {
                Ok(m) => m,
                Err(e) => {
                    if let Some((ptr, layout)) = allocation {
                        dealloc(ptr.as_ptr(), layout);
                    }
                    device.destroy_buffer(buffer, None);
                    return Err(e.into());
                }
            };
            if let Err(e) = device.bind_buffer_memory(buffer, memory, 0) {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                if let Some((ptr, layout)) = allocation {
                    dealloc(ptr.as_ptr(), layout);
                }
                return Err(e.into());
            }
            let (ptr, layout) = if let Some((ptr, layout)) = allocation {
                (ptr, Some(layout))
            } else {
                let ptr = match device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) {
                    Ok(p) => NonNull::new(p.cast::<u8>()).ok_or("null mapping")?,
                    Err(e) => {
                        device.destroy_buffer(buffer, None);
                        device.free_memory(memory, None);
                        return Err(e.into());
                    }
                };
                std::ptr::write_bytes(ptr.as_ptr(), 0, capacity);
                (ptr, None)
            };
            eprintln!(
                "{} buffer memory type {index}, flags {flags:?}, host pointer {:p}, bytes {size}",
                if import { "imported" } else { "mapped" },
                ptr
            );
            Ok(HostBuffer {
                device,
                buffer,
                memory,
                ptr,
                layout,
                capacity,
                flags,
            })
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
struct Kernel<'a> {
    ctx: &'a Context,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    commands: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}
impl<'a> Kernel<'a> {
    fn new(
        ctx: &'a Context,
        shader: &Path,
        a: &HostBuffer<'_>,
        b: &HostBuffer<'_>,
    ) -> Result<Self> {
        unsafe {
            let d = &ctx.device;
            let bindings = [0, 1].map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            let set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(4)];
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let code = ash::util::read_spv(&mut File::open(shader)?)?;
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let pipeline = d
                .create_compute_pipelines(vk::PipelineCache::null(), &info, None)
                .map_err(|(_, e)| e)?[0];
            d.destroy_shader_module(module, None);
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(2)];
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&set_layouts),
            )?[0];
            let ai = [vk::DescriptorBufferInfo::default()
                .buffer(a.buffer)
                .offset(0)
                .range(a.capacity as u64)];
            let bi = [vk::DescriptorBufferInfo::default()
                .buffer(b.buffer)
                .offset(0)
                .range(b.capacity as u64)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&ai),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bi),
            ];
            d.update_descriptor_sets(&writes, &[]);
            let commands = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let command = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            Ok(Self {
                ctx,
                layout,
                pipeline,
                pool,
                set_layout,
                set,
                commands,
                command,
                fence,
            })
        }
    }
    fn dispatch(&self, bytes: usize) -> Result<()> {
        unsafe {
            let d = &self.ctx.device;
            let cmd = self.command;
            d.reset_fences(&[self.fence])?;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            let words = u32::try_from(bytes.div_ceil(4))?;
            d.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &words.to_ne_bytes(),
            );
            d.cmd_dispatch(cmd, words.div_ceil(256), 1, 1);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
            d.end_command_buffer(cmd)?;
            let cmds = [cmd];
            d.queue_submit(
                self.ctx.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                self.fence,
            )?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        Ok(())
    }
}
impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        unsafe {
            let d = &self.ctx.device;
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.commands, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
fn run(
    a: &mut HostBuffer<'_>,
    b: &HostBuffer<'_>,
    kernel: &Kernel<'_>,
    paths: &[&str],
    verify: bool,
) -> Result<(usize, usize, f64, f64, f64, f64)> {
    let mut total = 0;
    let mut calls = 0;
    let mut io = 0.0;
    let mut gpu = 0.0;
    let mut io_cpu = 0.0;
    let mut gpu_cpu = 0.0;
    let mut files = paths.iter();
    let mut file = None;
    let mut used = 0;
    loop {
        let t = Instant::now();
        let c = cpu_ms()?;
        while used < a.capacity {
            if file.is_none() {
                let Some(path) = files.next() else {
                    break;
                };
                file = Some(File::open(path)?);
            }
            let read = file
                .as_mut()
                .expect("opened file")
                .read(&mut a.bytes_mut()[used..])?;
            if read == 0 {
                file = None;
            } else {
                used += read;
            }
        }
        io += t.elapsed().as_secs_f64() * 1000.0;
        io_cpu += cpu_ms()? - c;
        if used == 0 {
            break;
        }
        let padded = used.next_multiple_of(4);
        a.bytes_mut()[used..padded].fill(0);
        let t = Instant::now();
        let c = cpu_ms()?;
        kernel.dispatch(used)?;
        gpu += t.elapsed().as_secs_f64() * 1000.0;
        gpu_cpu += cpu_ms()? - c;
        if verify
            && !a.bytes()[..used]
                .iter()
                .zip(&b.bytes()[..used])
                .all(|(x, y)| (*x ^ 0xa5) == *y)
        {
            return Err("direct host memory GPU transform mismatch".into());
        }
        total += used;
        calls += 1;
        used = 0;
    }
    Ok((total, calls, io, gpu, io_cpu, gpu_cpu))
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let shader = args.next().ok_or("shader file")?;
    let manifest = args.next().ok_or("manifest")?;
    let mib: usize = args.next().ok_or("buffer MiB")?.parse()?;
    let rounds: usize = args.next().ok_or("rounds")?.parse()?;
    if !(1..=32).contains(&mib) || rounds == 0 {
        return Err("invalid dimensions".into());
    }
    let manifest = fs::read_to_string(manifest)?;
    let paths: Vec<_> = manifest.lines().collect();
    let ctx = Context::new()?;
    println!(
        "mode,round,buffer_bytes,files,raw_bytes,dispatches,read_ms,gpu_ms,read_cpu_ms,gpu_cpu_ms,input_flags,output_flags"
    );
    for import in [true, false] {
        let mut a = ctx.buffer(mib * 1024 * 1024, import)?;
        let b = ctx.buffer(mib * 1024 * 1024, import)?;
        let kernel = Kernel::new(&ctx, Path::new(&shader), &a, &b)?;
        let reference = run(&mut a, &b, &kernel, &paths, true)?;
        eprintln!(
            "verified {} bytes in {} dispatches ({})",
            reference.0,
            reference.1,
            if import { "imported" } else { "mapped" }
        );
        for round in 0..rounds {
            let (total, calls, io, gpu, io_cpu, gpu_cpu) = run(&mut a, &b, &kernel, &paths, false)?;
            println!(
                "{},{round},{},{},{total},{calls},{io:.3},{gpu:.3},{io_cpu:.3},{gpu_cpu:.3},{:#x},{:#x}",
                if import { "imported" } else { "mapped" },
                a.capacity,
                paths.len(),
                a.flags.as_raw(),
                b.flags.as_raw()
            );
        }
    }
    Ok(())
}
