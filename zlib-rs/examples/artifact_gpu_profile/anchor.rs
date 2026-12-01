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
    bits: u32,
}
fn launch_config(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}
impl AnchorIndex {
    pub(super) fn new(base: &[u8], ordinal: usize, bits: u32) -> Result<Self> {
        if base.len() > MAX_ARTIFACT || bits > 4 {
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
        let divisor = if bits == 0 { 16 } else { 1usize << bits };
        let slots = base.len().div_ceil(divisor).max(1).next_power_of_two() * 2;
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
                    .arg(&bits)
                    .launch(launch_config(if bits == 0 {
                        base_len.div_ceil(16)
                    } else {
                        base_len
                    }))?;
            }
            stream.synchronize()?;
        }
        eprintln!(
            "anchor_init bits={bits} compile_ms={compile_ms:.3} base_upload_alloc_ms={upload_ms:.3} index_ms={:.3} table_bytes={}",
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
            bits,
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
                .arg(&self.bits)
                .arg(&mut output)
                .launch(launch_config(len))?;
        }
        self.stream.synchronize()?;
        let kernel_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let result = self.stream.clone_dtoh(&output)?;
        self.stream.synchronize()?;
        eprintln!(
            "anchor_query bits={} target_upload_alloc_ms={upload_ms:.3} kernel_ms={kernel_ms:.3} readback_ms={:.3} result_bytes={}",
            self.bits,
            t.elapsed().as_secs_f64() * 1000.0,
            result.len() * 4
        );
        Ok(result)
    }
}

/// Shared launch and allocation for a bounded set of unrelated reference/target
/// pairs. Each pair gets a disjoint table and result slice.
pub(super) struct BatchAnchors {
    stream: Arc<CudaStream>,
    build: CudaFunction,
    query: CudaFunction,
    restore: CudaFunction,
}
impl BatchAnchors {
    pub(super) fn new(ordinal: usize) -> Result<Self> {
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
        Ok(Self {
            stream,
            build: module.load_function("index_batch")?,
            query: module.load_function("query_batch")?,
            restore: module.load_function("restore_batch")?,
        })
    }

    pub(super) fn candidates(&self, pairs: &[(&[u8], &[u8])], bits: u32) -> Result<Vec<Vec<u32>>> {
        if !(1..=4).contains(&bits) {
            return Err("unsupported batch hash density".into());
        }
        let mut bases = Vec::<u8>::new();
        let mut targets = Vec::<u8>::new();
        let mut desc = Vec::<u32>::new();
        let mut index_tasks = Vec::<u32>::new();
        let mut query_tasks = Vec::<u32>::new();
        let mut table_words = 0usize;
        let mut result_words = 0usize;
        let mut extents = Vec::new();
        for (i, &(base, target)) in pairs.iter().enumerate() {
            if base.len() > MAX_ARTIFACT || target.len() > MAX_ARTIFACT {
                return Err("batch anchor artifact limit".into());
            }
            let slots = base
                .len()
                .div_ceil(1usize << bits)
                .max(1)
                .next_power_of_two()
                * 2;
            let words = target.len().div_ceil(32) * 2;
            let row = [
                bases.len(),
                base.len(),
                targets.len(),
                target.len(),
                table_words,
                slots - 1,
                result_words,
            ];
            for v in row {
                desc.push(u32::try_from(v)?);
            }
            bases.extend_from_slice(base);
            targets.extend_from_slice(target);
            extents.push(result_words..result_words + words);
            table_words += slots;
            result_words += words;
            let job = u32::try_from(i)?;
            for pos in (0..base.len()).step_by(256) {
                index_tasks.extend([job, u32::try_from(pos)?]);
            }
            for pos in (0..target.len()).step_by(256) {
                query_tasks.extend([job, u32::try_from(pos)?]);
            }
        }
        // Bounds are deliberately experimental. Callers split the corpus.
        if bases.len() + targets.len() > 64 * 1024 * 1024 || table_words > 32 * 1024 * 1024 {
            return Err("batch arena exceeds experiment memory limit".into());
        }
        if result_words == 0 {
            return Ok(vec![Vec::new(); pairs.len()]);
        }
        if bases.is_empty() {
            bases.push(0);
        }
        let base = self.stream.clone_htod(&bases)?;
        let target = self.stream.clone_htod(&targets)?;
        let descriptors = self.stream.clone_htod(&desc)?;
        let mut table = self.stream.alloc_zeros::<u64>(table_words)?;
        let mut output = self.stream.alloc_zeros::<u32>(result_words)?;
        if !index_tasks.is_empty() {
            let tasks = self.stream.clone_htod(&index_tasks)?;
            let blocks = u32::try_from(index_tasks.len() / 2)?;
            // SAFETY: descriptors contain bounded disjoint base/table extents,
            // each task selects one valid descriptor and one 256-position tile.
            unsafe {
                self.stream
                    .launch_builder(&self.build)
                    .arg(&base)
                    .arg(&mut table)
                    .arg(&descriptors)
                    .arg(&tasks)
                    .arg(&bits)
                    .launch(LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            self.stream.synchronize()?;
        }
        let tasks = self.stream.clone_htod(&query_tasks)?;
        let blocks = u32::try_from(query_tasks.len() / 2)?;
        // SAFETY: as above; every warp writes a disjoint pair of result words
        // inside its job extent, or exits before touching the output.
        unsafe {
            self.stream
                .launch_builder(&self.query)
                .arg(&base)
                .arg(&target)
                .arg(&table)
                .arg(&descriptors)
                .arg(&tasks)
                .arg(&bits)
                .arg(&mut output)
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let candidates = self.stream.clone_dtoh(&output)?;
        self.stream.synchronize()?;
        Ok(extents
            .into_iter()
            .map(|r| candidates[r].to_vec())
            .collect())
    }
}

impl BatchAnchors {
    /// Decode COPY/ADD descriptors on CPU, then scatter independent ranges
    /// on the GPU. Includes a cold reference upload and output readback.
    /// Additional resident kernel timings expose the attainable device-only cost.
    pub(super) fn restore_batch(&self, pairs: &[(&[u8], &[u8], usize)]) -> Result<Vec<Vec<u8>>> {
        let t = Instant::now();
        let mut source = Vec::new();
        let mut tasks = Vec::new();
        let mut ranges = Vec::new();
        let mut output_size = 0usize;
        for &(base, mut payload, expected) in pairs {
            let base_offset = source.len();
            source.extend_from_slice(base);
            let start = output_size;
            while !payload.is_empty() {
                let tag = super::experiment::take(&mut payload, 1)?[0];
                let offset = match tag {
                    0 => None,
                    1 => Some(super::experiment::number(&mut payload)?),
                    _ => return Err("invalid restore tag".into()),
                };
                let n = super::experiment::number(&mut payload)?;
                if n > expected - (output_size - start) {
                    return Err("restore output limit".into());
                }
                let from = if let Some(offset) = offset {
                    base.get(offset..offset.checked_add(n).ok_or("restore source overflow")?)
                        .ok_or("restore source extent")?;
                    base_offset + offset
                } else {
                    let from = source.len();
                    source.extend_from_slice(super::experiment::take(&mut payload, n)?);
                    from
                };
                // Independent large copies split into blocks for GPU occupancy.
                for local in (0..n).step_by(16384) {
                    tasks.extend([
                        u32::try_from(from + local)?,
                        u32::try_from(output_size + local)?,
                        u32::try_from((n - local).min(16384))?,
                    ]);
                }
                output_size += n;
            }
            if output_size - start != expected {
                return Err("restore output length".into());
            }
            ranges.push(start..output_size);
        }
        if output_size == 0 {
            return Ok(vec![Vec::new(); pairs.len()]);
        }
        if source.len() > 128 * 1024 * 1024 || output_size > 64 * 1024 * 1024 {
            return Err("restore batch limit".into());
        }
        let pack_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let input = self.stream.clone_htod(&source)?;
        let task_data = self.stream.clone_htod(&tasks)?;
        let mut output = self.stream.alloc_zeros::<u8>(output_size)?;
        self.stream.synchronize()?;
        let upload_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        // SAFETY: all source extents are checked, tasks exactly partition the
        // allocated output, and grid size is exactly the number of descriptors.
        unsafe {
            self.stream
                .launch_builder(&self.restore)
                .arg(&input)
                .arg(&task_data)
                .arg(&mut output)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(tasks.len() / 3)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.stream.synchronize()?;
        let kernel_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let restored = self.stream.clone_dtoh(&output)?;
        self.stream.synchronize()?;
        let download_ms = t.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "restore_batch input={} output={} tasks={} pack_ms={pack_ms:.3} upload_ms={upload_ms:.3} kernel_ms={kernel_ms:.3} download_ms={download_ms:.3}",
            source.len(),
            output_size,
            tasks.len() / 3
        );
        Ok(ranges.into_iter().map(|r| restored[r].to_vec()).collect())
    }
}
