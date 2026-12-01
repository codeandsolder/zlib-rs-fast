use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::{error::Error, sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_ARTIFACT: usize = 64 * 1024 * 1024;

pub(super) struct AnchorIndex {
    stream: Arc<CudaStream>,
    query: CudaFunction,
    base: CudaSlice<u8>,
    table: CudaSlice<u64>,
    mask: u32,
    base_len: u32,
}
fn launch_config(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}
impl AnchorIndex {
    pub(super) fn new(base: &[u8], ordinal: usize) -> Result<Self> {
        if base.len() > MAX_ARTIFACT {
            return Err("experimental anchor index limit".into());
        }
        let init = Instant::now();
        let context = CudaContext::new(ordinal)?;
        let stream = context.default_stream();
        let (major, minor) = context.compute_capability()?;
        let ptx = compile_ptx_with_opts(
            include_str!("anchor.cu"),
            CompileOptions {
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..CompileOptions::default()
            },
        )?;
        let module = context.load_module(ptx)?;
        let build = module.load_function("index_base")?;
        let query = module.load_function("query_base")?;
        let compile_ms = init.elapsed().as_secs_f64() * 1000.0;
        let base_len = u32::try_from(base.len())?;
        let slots = base.len().div_ceil(16).max(1).next_power_of_two() * 2;
        let mask = u32::try_from(slots - 1)?;
        let t = Instant::now();
        let upload: &[u8] = if base.is_empty() { &[0] } else { base };
        let device_base = stream.clone_htod(upload)?;
        let mut table = stream.alloc_zeros::<u64>(slots)?;
        stream.synchronize()?;
        let upload_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        if base_len >= 16 {
            // SAFETY: index kernel bounds every base read and masks every table
            // access to the power-of-two allocation; arguments match its ABI.
            unsafe {
                stream
                    .launch_builder(&build)
                    .arg(&device_base)
                    .arg(&base_len)
                    .arg(&mut table)
                    .arg(&mask)
                    .launch(launch_config(base_len.div_ceil(16)))?;
            }
            stream.synchronize()?;
        }
        eprintln!(
            "anchor_init compile_ms={compile_ms:.3} base_upload_alloc_ms={upload_ms:.3} index_ms={:.3} table_bytes={}",
            t.elapsed().as_secs_f64() * 1000.0,
            slots * 8
        );
        Ok(Self {
            stream,
            query,
            base: device_base,
            table,
            mask,
            base_len,
        })
    }

    pub(super) fn candidates(&self, target: &[u8]) -> Result<Vec<u32>> {
        if target.len() > MAX_ARTIFACT {
            return Err("experimental anchor query limit".into());
        }
        if target.is_empty() {
            return Ok(Vec::new());
        }
        let len = u32::try_from(target.len())?;
        let t = Instant::now();
        let target = self.stream.clone_htod(target)?;
        let mut output = self
            .stream
            .alloc_zeros::<u32>(2 * len.div_ceil(32) as usize)?;
        self.stream.synchronize()?;
        let upload_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        // SAFETY: target length and base length match their allocations;
        // every warp writes exactly one two-word result within output.
        unsafe {
            self.stream
                .launch_builder(&self.query)
                .arg(&self.base)
                .arg(&self.base_len)
                .arg(&target)
                .arg(&len)
                .arg(&self.table)
                .arg(&self.mask)
                .arg(&mut output)
                .launch(launch_config(len))?;
        }
        self.stream.synchronize()?;
        let kernel_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let result = self.stream.clone_dtoh(&output)?;
        self.stream.synchronize()?;
        eprintln!(
            "anchor_query target_upload_alloc_ms={upload_ms:.3} kernel_ms={kernel_ms:.3} readback_ms={:.3} result_bytes={}",
            t.elapsed().as_secs_f64() * 1000.0,
            result.len() * 4
        );
        Ok(result)
    }
}
