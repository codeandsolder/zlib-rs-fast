//! Experimental artifact-version comparison. The delta format is a benchmark
//! representation, not an interoperable zlib stream or persistent storage API.
#[cfg(all(feature = "cuda", feature = "parallel"))]
#[path = "artifact_gpu_profile/anchor.rs"]
mod anchor;
#[cfg(all(feature = "cuda", feature = "vulkan", feature = "parallel"))]
#[path = "artifact_gpu_profile/vulkan_anchor.rs"]
mod vulkan_anchor;

#[cfg(all(feature = "cuda", feature = "parallel"))]
#[path = "artifact_gpu_profile/compact.rs"]
mod compact;
#[cfg(all(feature = "cuda", feature = "parallel"))]
#[path = "artifact_gpu_profile/cpu_anchor.rs"]
mod cpu_anchor;
#[cfg(all(feature = "cuda", feature = "parallel"))]
mod experiment {
    use super::anchor::{AnchorIndex, BatchAnchors};
    use std::{collections::HashMap, error::Error, fs, num::NonZeroUsize, time::Instant};
    use zlib_rs::{
        BatchCodec, BatchJob, DeflateConfig, GpuMatchSearcher, InflateConfig, ReturnCode,
        compress_bound,
    };

    type Result<T> = std::result::Result<T, Box<dyn Error>>;
    const MEMBER: usize = 1024 * 1024;

    // Deterministic gear hash, with a content-dependent boundary independent
    // of the absolute offset. Full byte equality authorizes every COPY.
    const fn gear() -> [u64; 256] {
        let mut table = [0; 256];
        let mut i = 0;
        let mut state = 0x9e3779b97f4a7c15u64;
        while i < 256 {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            table[i] = z ^ (z >> 31);
            i += 1;
        }
        table
    }
    const GEAR: [u64; 256] = gear();

    fn chunks(
        bytes: &[u8],
        min: usize,
        max: usize,
        mask: u64,
    ) -> impl Iterator<Item = (usize, &[u8])> {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start == bytes.len() {
                return None;
            }
            let mut end = (start + min).min(bytes.len());
            let mut hash = 0u64;
            while end < (start + max).min(bytes.len()) {
                hash = (hash << 1).wrapping_add(GEAR[usize::from(bytes[end])]);
                end += 1;
                if hash & mask == 0 {
                    break;
                }
            }
            let chunk = (start, &bytes[start..end]);
            start = end;
            Some(chunk)
        })
    }

    // Serialized COPY(offset,len)/ADD(len,bytes) stream. COPY is exactly
    // verified, so no collision can change the reconstructed artifact.
    fn delta(
        base: &[u8],
        target: &[u8],
        min: usize,
        max: usize,
        mask: u64,
    ) -> Result<(Vec<u8>, usize)> {
        let mut index = HashMap::new();
        for (offset, chunk) in chunks(base, min, max, mask) {
            index.entry(chunk).or_insert(offset);
        }
        let mut output = Vec::new();
        let mut copied = 0;
        for (_, chunk) in chunks(target, min, max, mask) {
            let len = u32::try_from(chunk.len())?;
            if let Some(&offset) = index.get(chunk) {
                output.push(1);
                output.extend_from_slice(&u32::try_from(offset)?.to_le_bytes());
                copied += chunk.len();
                output.extend_from_slice(&len.to_le_bytes());
            } else {
                output.push(0);
                output.extend_from_slice(&len.to_le_bytes());
                output.extend_from_slice(chunk);
            }
        }
        Ok((output, copied))
    }

    pub(super) fn emit_add(output: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
        if !bytes.is_empty() {
            output.push(0);
            output.extend_from_slice(&u32::try_from(bytes.len())?.to_le_bytes());
            output.extend_from_slice(bytes);
        }
        Ok(())
    }

    pub(super) fn emit_copy(output: &mut Vec<u8>, offset: usize, len: usize) -> Result<()> {
        output.push(1);
        output.extend_from_slice(&u32::try_from(offset)?.to_le_bytes());
        output.extend_from_slice(&u32::try_from(len)?.to_le_bytes());
        Ok(())
    }

    pub(super) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
        let equal_blocks = a
            .chunks_exact(64)
            .zip(b.chunks_exact(64))
            .take_while(|(a, b)| a == b)
            .count();
        let start = equal_blocks * 64;
        start
            + a[start..]
                .iter()
                .zip(&b[start..])
                .take_while(|(a, b)| a == b)
                .count()
    }

    fn aligned_delta(base: &[u8], target: &[u8]) -> Result<(Vec<u8>, usize)> {
        let limit = base.len().min(target.len());
        let mut pos = 0;
        let mut literal = 0;
        let mut copied = 0;
        let mut output = Vec::new();
        while pos < limit {
            let n = common_prefix(&base[pos..limit], &target[pos..limit]);
            if n >= 32 {
                emit_add(&mut output, &target[literal..pos])?;
                emit_copy(&mut output, pos, n)?;
                copied += n;
                pos += n;
                literal = pos;
            } else {
                pos += n.max(1);
            }
        }
        emit_add(&mut output, &target[literal..])?;
        Ok((output, copied))
    }

    fn anchor_delta(base: &[u8], target: &[u8], index: &AnchorIndex) -> Result<(Vec<u8>, usize)> {
        let candidates = index.candidates(target)?;
        delta_from_candidates(base, target, &candidates, 32)
    }

    fn delta_from_candidates(
        base: &[u8],
        target: &[u8],
        candidates: &[u32],
        minimum: usize,
    ) -> Result<(Vec<u8>, usize)> {
        if candidates.len() != 2 * target.len().div_ceil(32) {
            return Err("candidate count mismatch".into());
        }
        let mut output = Vec::new();
        let mut pos = 0;
        let mut copied = 0;
        for (tile, words) in candidates.chunks_exact(2).enumerate() {
            let len = (words[1] >> 5) as usize;
            if len < 16 {
                continue;
            }
            let mut from = words[0] as usize;
            let mut to = tile * 32 + (words[1] & 31) as usize;
            if to.checked_add(len).ok_or("anchor overflow")? <= pos {
                continue;
            }
            let a = base
                .get(from..from.checked_add(len).ok_or("base overflow")?)
                .ok_or("base anchor extent")?;
            let b = target.get(to..to + len).ok_or("target anchor extent")?;
            if a != b {
                return Err("GPU anchor mismatch".into());
            }
            if to < pos {
                from += pos - to;
                to = pos;
            }
            while to > pos && from > 0 && base[from - 1] == target[to - 1] {
                from -= 1;
                to -= 1;
            }
            let matched = common_prefix(&base[from..], &target[to..]);
            if matched < minimum {
                continue;
            }
            emit_add(&mut output, &target[pos..to])?;
            emit_copy(&mut output, from, matched)?;
            copied += matched;
            pos = to + matched;
        }
        emit_add(&mut output, &target[pos..])?;
        Ok((output, copied))
    }

    pub(super) fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
        let (prefix, rest) = input.split_at_checked(n).ok_or("truncated delta")?;
        *input = rest;
        Ok(prefix)
    }

    pub(super) fn number(input: &mut &[u8]) -> Result<usize> {
        Ok(u32::from_le_bytes(take(input, 4)?.try_into()?) as usize)
    }

    fn restore(base: &[u8], mut input: &[u8], expected: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(expected);
        while !input.is_empty() {
            let tag = take(&mut input, 1)?[0];
            let offset = if tag == 1 {
                Some(number(&mut input)?)
            } else {
                None
            };
            let n = number(&mut input)?;
            if n > expected - out.len() {
                return Err("delta output limit".into());
            }
            let part = match offset {
                Some(offset) => base
                    .get(offset..offset.checked_add(n).ok_or("offset overflow")?)
                    .ok_or("invalid copy")?,
                None if tag == 0 => take(&mut input, n)?,
                None => return Err("invalid delta tag".into()),
            };
            out.extend_from_slice(part);
        }
        if out.len() != expected {
            return Err("invalid output length".into());
        }
        Ok(out)
    }

    fn xor(base: &[u8], target: &[u8]) -> Vec<u8> {
        target
            .iter()
            .enumerate()
            .map(|(i, b)| b ^ base.get(i).copied().unwrap_or(0))
            .collect()
    }

    struct Measurement {
        parts: Vec<Vec<u8>>,
        stored: Vec<usize>,
        encode_ms: f64,
        decode_ms: f64,
    }

    fn measure_parts(
        pool: &BatchCodec,
        gpu: Option<&GpuMatchSearcher>,
        parts: &[&[u8]],
        level: i32,
        budget: u32,
    ) -> Result<Measurement> {
        let mut encoded = vec![Vec::new(); parts.len()];
        let start = Instant::now();
        let mut jobs = parts
            .iter()
            .zip(&mut encoded)
            .map(|(p, out)| BatchJob::with_vec(p, out, compress_bound(p.len())))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let results = match gpu {
            Some(gpu) => pool.compress_gpu_windowed(
                &mut jobs,
                DeflateConfig::new(level),
                gpu,
                budget,
                NonZeroUsize::try_from(MEMBER)?,
            )?,
            None => pool.compress(&mut jobs, DeflateConfig::new(level)),
        };
        drop(jobs);
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
        if results.iter().any(|r| r.code != ReturnCode::Ok) {
            return Err("encode failed".into());
        }
        // Per-member framing: compressed and decoded lengths (u32 each).
        let stored = encoded.iter().map(|p| p.len() + 8).collect();
        let start = Instant::now();
        let mut decoded = vec![Vec::new(); parts.len()];
        if let Some(gpu) = gpu.filter(|g| g.supports_zlib_transcode(DeflateConfig::new(level))) {
            let mut tasks: Vec<_> = encoded
                .iter()
                .zip(parts)
                .zip(&mut decoded)
                .map(|((source, part), out)| (source, part.len(), out, None))
                .collect();
            pool.for_each(&mut tasks, |(source, len, out, err)| {
                match gpu.decompress_zlib_exact(source, *len) {
                    Ok(bytes) => **out = bytes,
                    Err(error) => *err = Some(error),
                }
            });
            for (_, _, _, error) in tasks {
                if let Some(error) = error {
                    return Err(error.into());
                }
            }
        } else {
            let mut jobs = encoded
                .iter()
                .zip(parts)
                .zip(&mut decoded)
                .map(|((source, p), out)| BatchJob::with_vec(source, out, p.len()))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if pool
                .decompress(&mut jobs, InflateConfig::default())
                .iter()
                .any(|r| r.code != ReturnCode::Ok)
            {
                return Err("decode failed".into());
            }
        }
        let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
        if gpu.is_some() {
            for (source, part) in encoded.iter().zip(parts) {
                let mut reference = vec![0; part.len()];
                let (written, code) =
                    zlib_rs::decompress_slice(&mut reference, source, InflateConfig::default());
                if code != ReturnCode::Ok || written != *part {
                    return Err("independent CPU decode mismatch".into());
                }
            }
        }
        if decoded
            .iter()
            .zip(parts)
            .any(|(actual, expected)| actual != expected)
        {
            return Err("codec roundtrip mismatch".into());
        }
        Ok(Measurement {
            parts: decoded,
            stored,
            encode_ms,
            decode_ms,
        })
    }

    fn measure(
        pool: &BatchCodec,
        gpu: Option<&GpuMatchSearcher>,
        payload: &[u8],
        level: i32,
        budget: u32,
    ) -> Result<(Vec<u8>, usize, f64, f64)> {
        let parts: Vec<_> = payload.chunks(MEMBER).collect();
        let m = measure_parts(pool, gpu, &parts, level, budget)?;
        Ok((
            m.parts.concat(),
            m.stored.iter().sum(),
            m.encode_ms,
            m.decode_ms,
        ))
    }

    struct Pair {
        base: Vec<u8>,
        target: Vec<u8>,
        existing: usize,
    }

    #[derive(Default)]
    struct Totals {
        raw: usize,
        copied: usize,
        stored: usize,
        existing: usize,
        chosen: usize,
        prepare: f64,
        encode: f64,
        decode: f64,
        restore: f64,
        wins: usize,
        jobs: usize,
    }

    #[derive(Default)]
    struct PackedTotals {
        frames: usize,
        payload: usize,
        read_bytes: Vec<usize>,
    }

    fn packed_group(
        pool: &BatchCodec,
        gpu: Option<&GpuMatchSearcher>,
        group: &[Pair],
        payloads: &[(Vec<u8>, usize)],
        profile: &str,
        level: i32,
        budget: u32,
        total: &mut Totals,
        packed: &mut PackedTotals,
        frame_size: usize,
    ) -> Result<()> {
        let t = Instant::now();
        let mut arena = Vec::new();
        let mut ranges = Vec::new();
        for (payload, _) in payloads {
            let start = arena.len();
            arena.extend_from_slice(payload);
            ranges.push(start..arena.len());
        }
        let parts: Vec<_> = arena.chunks(frame_size).collect();
        packed.frames += parts.len();
        packed.payload += arena.len();
        total.prepare += t.elapsed().as_secs_f64() * 1000.0;
        let m = measure_parts(pool, gpu, &parts, level, budget)?;
        total.encode += m.encode_ms;
        total.decode += m.decode_ms;
        total.stored += m.stored.iter().sum::<usize>();
        let t = Instant::now();
        let decoded = m.parts.concat();
        let mut jobs: Vec<_> = group
            .iter()
            .zip(&ranges)
            .map(|(pair, range)| (pair, &decoded[range.clone()], None))
            .collect();
        pool.for_each(&mut jobs, |(pair, payload, out)| {
            let result = if profile == "full" {
                Ok(payload.to_vec())
            } else if matches!(
                profile,
                "gpu-hash4-compact" | "gpu-hash4-short" | "gpu-hash4-patch"
            ) {
                super::compact::restore(&pair.base, payload, pair.target.len())
            } else {
                restore(&pair.base, payload, pair.target.len())
            };
            *out = Some(result.map_err(|e| e.to_string()));
        });
        total.restore += t.elapsed().as_secs_f64() * 1000.0;
        for (((pair, _, result), (_, copied)), range) in jobs.into_iter().zip(payloads).zip(ranges)
        {
            if result
                .ok_or("missing restore")?
                .map_err(|e| -> Box<dyn Error> { e.into() })?
                != pair.target
            {
                return Err("packed restore mismatch".into());
            }
            // Per blob: 8 target length, 8 logical arena offset, 4 delta
            // length, and 32-byte reference ID for dependent representations.
            total.stored += if profile == "full" { 20 } else { 52 };
            total.raw += pair.target.len();
            total.existing += pair.existing;
            total.copied += copied;
            total.jobs += 1;
            let read = if range.is_empty() {
                0
            } else {
                let first = range.start / frame_size;
                let last = (range.end - 1) / frame_size;
                ((last + 1) * frame_size).min(arena.len()) - first * frame_size
            };
            packed.read_bytes.push(read);
        }
        Ok(())
    }

    enum BatchReference {
        Cuda(BatchAnchors),
        #[cfg(feature = "vulkan")]
        Vulkan(super::vulkan_anchor::VulkanAnchors),
    }
    impl BatchReference {
        fn new(backend: &str) -> Result<Self> {
            if let Some(ordinal) = backend.strip_prefix("cuda:") {
                let ordinal = ordinal.parse::<usize>()?;
                i32::try_from(ordinal)?;
                Ok(Self::Cuda(BatchAnchors::new(ordinal)?))
            } else {
                #[cfg(feature = "vulkan")]
                {
                    Ok(Self::Vulkan(super::vulkan_anchor::VulkanAnchors::new(
                        backend.strip_prefix("vulkan:").ok_or("invalid adapter")?,
                    )?))
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    Err("Vulkan feature required".into())
                }
            }
        }
        fn candidates(&self, pairs: &[(&[u8], &[u8])], bits: u32) -> Result<Vec<Vec<u32>>> {
            match self {
                Self::Cuda(a) => a.candidates(pairs, bits),
                #[cfg(feature = "vulkan")]
                Self::Vulkan(a) => a.candidates(pairs, bits),
            }
        }
        fn restore_batch(&self, pairs: &[(&[u8], &[u8], usize)]) -> Result<Vec<Vec<u8>>> {
            match self {
                Self::Cuda(a) => a.restore_batch(pairs),
                #[cfg(feature = "vulkan")]
                Self::Vulkan(_) => Err("Vulkan scatter not implemented".into()),
            }
        }
    }

    fn run_corpus(packed_mode: bool) -> Result<()> {
        let mut args = std::env::args().skip(2);
        let manifest = fs::read_to_string(args.next().ok_or("manifest")?)?;
        let workers: NonZeroUsize = args.next().ok_or("workers")?.parse()?;
        let level: i32 = args.next().ok_or("level")?.parse()?;
        let budget: u32 = args.next().ok_or("budget")?.parse()?;
        let backend = args.next().ok_or("cpu+cuda:0 or cuda:0")?;
        let rounds: usize = args.next().ok_or("rounds")?.parse()?;
        let profiles = args
            .next()
            .unwrap_or_else(|| "full,cdc-small,gpu-hash8".into());
        let frame_size = if packed_mode {
            args.next()
                .map(|arg| arg.parse::<usize>())
                .transpose()?
                .unwrap_or(MEMBER)
        } else {
            MEMBER
        };
        if !(4096..=MEMBER).contains(&frame_size) || !frame_size.is_power_of_two() {
            return Err("packed frame size must be a power of two from 4 KiB to 1 MiB".into());
        }
        let dump_dir = if packed_mode {
            args.next().map(std::path::PathBuf::from)
        } else {
            None
        };
        if let Some(dir) = &dump_dir {
            if rounds != 1 {
                return Err("payload export requires exactly one round".into());
            }
            fs::create_dir(dir)?;
        }
        let pool = BatchCodec::new(workers)?;
        let mut pairs = Vec::new();
        for row in manifest.lines() {
            let mut fields = row.split('\t');
            let base = fs::read(fields.next().ok_or("base")?)?;
            let target = fs::read(fields.next().ok_or("target")?)?;
            let existing = fields.next().ok_or("existing size")?.parse()?;
            pairs.push(Pair {
                base,
                target,
                existing,
            });
        }
        let init = Instant::now();
        let selection = backend.strip_prefix("cpu+").unwrap_or(&backend);
        let gpu = if backend.starts_with("cpu+") {
            None
        } else {
            Some(GpuMatchSearcher::new(Some(
                selection.strip_prefix("vulkan:").unwrap_or(selection),
            ))?)
        };
        let anchors = BatchReference::new(selection)?;
        eprintln!(
            "corpus pairs={} init_ms={:.3}",
            pairs.len(),
            init.elapsed().as_secs_f64() * 1000.0
        );
        // Keep the entire batch's base+target arena below 24 MiB. The
        // sampled corpus is small enough to hold raw inputs in host memory.
        let mut batches = Vec::new();
        let mut start = 0;
        while start < pairs.len() {
            let mut end = start;
            let mut bytes = 0;
            while end < pairs.len() {
                let p = &pairs[end];
                let size = p.base.len() + p.target.len();
                if end > start && bytes + size > 24 * 1024 * 1024 {
                    break;
                }
                bytes += size;
                end += 1;
            }
            batches.push(start..end);
            start = end;
        }
        if packed_mode {
            println!(
                "backend,level,budget,workers,profile,round,frame_size,pairs,batches,raw_bytes,existing_zstd_bytes,exact_copy_bytes,stored_bytes,frames,payload_bytes,read_p50_bytes,read_p95_bytes,read_sum_bytes,prepare_ms,encode_ms,decode_ms,restore_ms"
            );
        } else {
            println!(
                "backend,level,budget,workers,profile,round,pairs,batches,raw_bytes,existing_zstd_bytes,exact_copy_bytes,stored_bytes,choose_smaller_bytes,wins_vs_zstd,prepare_ms,encode_ms,decode_ms,restore_ms"
            );
        }
        for round in 0..rounds {
            for profile in profiles.split(',') {
                if packed_mode && profile == "gpu-hash8-scatter" {
                    return Err("packed mode does not support GPU scatter restoration".into());
                }
                let mut total = Totals::default();
                let mut packed = PackedTotals::default();
                let mut exported = Vec::new();
                for range in &batches {
                    let group = &pairs[range.clone()];
                    let t = Instant::now();
                    let inputs: Vec<_> = group
                        .iter()
                        .map(|p| (p.base.as_slice(), p.target.as_slice()))
                        .collect();
                    let candidates = match profile {
                        "gpu-hash8" | "gpu-hash8-scatter" => Some(anchors.candidates(&inputs, 3)?),
                        "gpu-hash4" | "gpu-hash4-compact" | "gpu-hash4-short"
                        | "gpu-hash4-patch" => Some(anchors.candidates(&inputs, 2)?),
                        "full" | "cdc-small" | "cpu-hash8" | "cpu-hash4" => None,
                        _ => return Err("unknown batch profile".into()),
                    };
                    let mut jobs: Vec<_> = inputs
                        .iter()
                        .enumerate()
                        .map(|(i, (base, target))| (i, *base, *target, None))
                        .collect();
                    pool.for_each(&mut jobs, |(i, base, target, out)| {
                        let result = if let Some(ref candidates) = candidates {
                            let compact = matches!(
                                profile,
                                "gpu-hash4-compact" | "gpu-hash4-short" | "gpu-hash4-patch"
                            );
                            let minimum =
                                if matches!(profile, "gpu-hash4-short" | "gpu-hash4-patch") {
                                    16
                                } else {
                                    32
                                };
                            delta_from_candidates(base, target, &candidates[*i], minimum).and_then(
                                |(payload, copied)| {
                                    if compact {
                                        let gap =
                                            if profile == "gpu-hash4-patch" { 256 } else { 0 };
                                        Ok((
                                            super::compact::pack(base, target, &payload, gap)?,
                                            copied,
                                        ))
                                    } else {
                                        Ok((payload, copied))
                                    }
                                },
                            )
                        } else {
                            match profile {
                                "cdc-small" => delta(base, target, 256, 4096, 1023),
                                "cpu-hash8" => super::cpu_anchor::delta(base, target, 3),
                                "cpu-hash4" => super::cpu_anchor::delta(base, target, 2),
                                _ => Ok((target.to_vec(), 0)),
                            }
                        };
                        *out = Some(result.map_err(|error| error.to_string()));
                    });
                    let payloads = jobs
                        .into_iter()
                        .map(|(_, _, _, out)| {
                            out.ok_or("missing delta result")?.map_err(|e| e.into())
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if packed_mode {
                        total.prepare += t.elapsed().as_secs_f64() * 1000.0;
                        // Optional raw payload export for independent codec
                        // comparisons. I/O is outside the measured phases.
                        if let Some(dir) = &dump_dir {
                            let path = dir.join(format!("{profile}-{}.bin", range.start));
                            let arena: Vec<u8> = payloads
                                .iter()
                                .flat_map(|(p, _)| p.iter().copied())
                                .collect();
                            fs::write(&path, arena)?;
                            exported.push(path);
                        }
                        packed_group(
                            &pool,
                            gpu.as_ref(),
                            group,
                            &payloads,
                            profile,
                            level,
                            budget,
                            &mut total,
                            &mut packed,
                            frame_size,
                        )?;
                        continue;
                    }
                    let mut parts = Vec::new();
                    let mut spans = Vec::new();
                    for (payload, _) in &payloads {
                        let start = parts.len();
                        parts.extend(payload.chunks(MEMBER));
                        spans.push(start..parts.len());
                    }
                    total.prepare += t.elapsed().as_secs_f64() * 1000.0;
                    let m = measure_parts(&pool, gpu.as_ref(), &parts, level, budget)?;
                    total.encode += m.encode_ms;
                    total.decode += m.decode_ms;
                    let t = Instant::now();
                    let decoded: Vec<_> = spans
                        .iter()
                        .map(|span| m.parts[span.clone()].concat())
                        .collect();
                    let actuals = if profile == "gpu-hash8-scatter" {
                        let inputs: Vec<_> = group
                            .iter()
                            .zip(&decoded)
                            .map(|(pair, payload)| {
                                (pair.base.as_slice(), payload.as_slice(), pair.target.len())
                            })
                            .collect();
                        anchors.restore_batch(&inputs)?
                    } else if profile == "full" {
                        decoded
                    } else {
                        let mut jobs: Vec<_> = group
                            .iter()
                            .zip(&decoded)
                            .map(|(pair, payload)| (pair, payload, None))
                            .collect();
                        pool.for_each(&mut jobs, |(pair, payload, out)| {
                            *out = Some(
                                if matches!(
                                    profile,
                                    "gpu-hash4-compact" | "gpu-hash4-short" | "gpu-hash4-patch"
                                ) {
                                    super::compact::restore(&pair.base, payload, pair.target.len())
                                } else {
                                    restore(&pair.base, payload, pair.target.len())
                                }
                                .map_err(|e| e.to_string()),
                            );
                        });
                        jobs.into_iter()
                            .map(|(_, _, out)| {
                                out.ok_or("missing restore result")?.map_err(|e| e.into())
                            })
                            .collect::<Result<Vec<_>>>()?
                    };
                    total.restore += t.elapsed().as_secs_f64() * 1000.0;
                    for (((pair, (_, copied)), span), actual) in
                        group.iter().zip(&payloads).zip(spans).zip(actuals)
                    {
                        if actual != pair.target {
                            return Err("corpus restore mismatch".into());
                        }
                        let stored = m.stored[span].iter().sum::<usize>()
                            + if profile == "full" { 8 } else { 40 };
                        total.raw += pair.target.len();
                        total.existing += pair.existing;
                        total.copied += copied;
                        total.stored += stored;
                        total.chosen += stored.min(pair.existing);
                        total.wins += usize::from(stored < pair.existing);
                        total.jobs += 1;
                    }
                }
                if let Some(dir) = &dump_dir {
                    let manifest = exported
                        .iter()
                        .map(|p| format!("{}\n", p.display()))
                        .collect::<String>();
                    fs::write(dir.join(format!("{profile}.tsv")), manifest)?;
                }
                if packed_mode {
                    packed.read_bytes.sort_unstable();
                    let p50 = packed
                        .read_bytes
                        .get(packed.read_bytes.len() / 2)
                        .copied()
                        .unwrap_or(0);
                    let p95 = packed
                        .read_bytes
                        .get(packed.read_bytes.len() * 95 / 100)
                        .copied()
                        .unwrap_or(0);
                    println!(
                        "{backend},{level},{budget},{workers},{profile},{round},{frame_size},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3}",
                        total.jobs,
                        batches.len(),
                        total.raw,
                        total.existing,
                        total.copied,
                        total.stored,
                        packed.frames,
                        packed.payload,
                        p50,
                        p95,
                        packed.read_bytes.iter().sum::<usize>(),
                        total.prepare,
                        total.encode,
                        total.decode,
                        total.restore
                    );
                    continue;
                }
                println!(
                    "{backend},{level},{budget},{workers},{profile},{round},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3}",
                    total.jobs,
                    batches.len(),
                    total.raw,
                    total.existing,
                    total.copied,
                    total.stored,
                    total.chosen,
                    total.wins,
                    total.prepare,
                    total.encode,
                    total.decode,
                    total.restore
                );
            }
        }
        Ok(())
    }

    pub fn run() -> Result<()> {
        match std::env::args().nth(1).as_deref() {
            Some("--batch") => return run_corpus(false),
            Some("--packed") => return run_corpus(true),
            _ => {}
        }
        let mut args = std::env::args().skip(1);
        let base = fs::read(args.next().ok_or("base path")?)?;
        let target = fs::read(args.next().ok_or("target path")?)?;
        let workers: NonZeroUsize = args.next().ok_or("workers")?.parse()?;
        let level: i32 = args.next().ok_or("level")?.parse()?;
        let budget: u32 = args.next().ok_or("budget")?.parse()?;
        let backend = args.next().ok_or("cpu, cuda:0 or cpu+cuda:0")?;
        let rounds: usize = args.next().ok_or("rounds")?.parse()?;
        let profiles = args
            .next()
            .unwrap_or_else(|| "full,xor,cdc,cdc-small".into());
        let pool = BatchCodec::new(workers)?;
        let init = Instant::now();
        let gpu = if backend == "cpu" || backend.starts_with("cpu+") {
            None
        } else {
            Some(GpuMatchSearcher::new(Some(&backend))?)
        };
        eprintln!(
            "backend={backend} init_ms={:.3} base={} target={}",
            init.elapsed().as_secs_f64() * 1000.0,
            base.len(),
            target.len()
        );
        let mut anchors = HashMap::new();
        for profile in profiles.split(',') {
            let bits = match profile {
                "gpu-anchor" => 0,
                "gpu-hash8" => 3,
                "gpu-hash4" => 2,
                _ => continue,
            };
            let ordinal = backend
                .strip_prefix("cpu+")
                .unwrap_or(&backend)
                .strip_prefix("cuda:")
                .ok_or("gpu anchor requires CUDA")?
                .parse::<usize>()?;
            i32::try_from(ordinal)?;
            anchors.insert(profile, AnchorIndex::new(&base, ordinal, bits)?);
        }
        println!(
            "backend,level,budget,workers,profile,round,raw_bytes,payload_bytes,exact_copy_bytes,stored_bytes,prepare_ms,encode_ms,decode_ms,restore_ms"
        );
        for round in 0..rounds {
            for profile in profiles.split(',') {
                let start = Instant::now();
                let (payload, copied) = match profile {
                    "xor" => (xor(&base, &target), 0),
                    "cdc" => delta(&base, &target, 4096, 65536, 16383)?,
                    "cdc-small" => delta(&base, &target, 256, 4096, 1023)?,
                    "gpu-anchor" | "gpu-hash8" | "gpu-hash4" => {
                        anchor_delta(&base, &target, anchors.get(profile).ok_or("missing index")?)?
                    }
                    "aligned" => aligned_delta(&base, &target)?,
                    "full" => (target.clone(), 0),
                    _ => return Err("unknown profile".into()),
                };
                let prepare = start.elapsed().as_secs_f64() * 1000.0;
                let (decoded, stored, enc, dec) =
                    measure(&pool, gpu.as_ref(), &payload, level, budget)?;
                let start = Instant::now();
                let restored = match profile {
                    "xor" => xor(&base, &decoded),
                    "cdc" | "cdc-small" | "gpu-anchor" | "gpu-hash8" | "gpu-hash4" | "aligned" => {
                        restore(&base, &decoded, target.len())?
                    }
                    _ => decoded,
                };
                let restore = start.elapsed().as_secs_f64() * 1000.0;
                if restored != target {
                    return Err("artifact roundtrip mismatch".into());
                }
                // 32-byte base content ID, 8-byte target size for dependent profiles.
                let stored = stored + if profile == "full" { 8 } else { 40 };
                println!(
                    "{backend},{level},{budget},{workers},{profile},{round},{},{},{copied},{stored},{prepare:.3},{enc:.3},{dec:.3},{restore:.3}",
                    target.len(),
                    payload.len()
                );
            }
        }
        Ok(())
    }
}

#[cfg(all(feature = "cuda", feature = "parallel"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    experiment::run()
}
#[cfg(not(all(feature = "cuda", feature = "parallel")))]
fn main() {}
