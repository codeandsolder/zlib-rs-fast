//! Bounded compressed-input pipeline. Only the validated entropy index and
//! compressed source bytes are uploaded. Decoded windows never leave CUDA.
use super::super::{failure, sum_allocation_bytes};
use super::{
    Checksum, DeviceInput, Geometry, LaneCapacity, MAX_WINDOW, ResidentConfig, ResidentEncoder,
    ResidentPool, WORKGROUP_SIZE, Wrapper, append, stream_header,
};
use crate::{
    ReturnCode,
    deflate::gpu_match::{GpuMatchError, GpuTranscodeOptions, GpuTranscodeResult},
    inflate::gpu_index::{
        INDEX_HEADER_MAX_BYTES, INDEX_SEGMENT_MAX_BYTES, IndexScanner, InflateSegment,
    },
};
use cudarc::driver::{CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

mod index;

const HISTORY: usize = 32_768;
const MAX_SEGMENT: usize = INDEX_SEGMENT_MAX_BYTES;
const MAX_BATCH_SEGMENTS: usize = 2048;
const MAX_BATCH_INPUT: usize = 8 * 1024 * 1024;
const MAX_INDEX_SEGMENTS: usize = 1_000_000;
const WORDS_PER_SEGMENT: usize = 6;
const CARRY_BYTES: usize = HISTORY + MAX_SEGMENT;

pub(super) struct Decoder {
    stream: Arc<CudaStream>,
    kernels: Kernels,
    indexer: index::Indexer,
    workspace: Mutex<Workspace>,
}

kernel_set! { inflate_symbolic, inflate_status, inflate_seed, inflate_resolve }

scratch_set! {
    struct Workspace {
        nested { index: index::Workspace }
        buffers {
            input: u8 = 1, header: u8 = 1, segments: u64 = 1,
            symbolic: u16 = 1, seeds: u8 = 1, used_seeds: u32 = 1,
            status: u32 = 1, error: u32 = 1, raw: u8 = 1, carry: u8 = 1,
        }
    } bounds WorkspaceBounds
}

impl Workspace {
    pub(super) fn upper_bound(window: usize, source: usize) -> Result<usize, GpuMatchError> {
        let bounds = if window == 0 {
            WorkspaceBounds::INITIAL
        } else {
            WorkspaceBounds {
                input: MAX_BATCH_INPUT,
                header: INDEX_HEADER_MAX_BYTES,
                segments: MAX_BATCH_SEGMENTS * WORDS_PER_SEGMENT,
                symbolic: window + MAX_SEGMENT,
                seeds: MAX_BATCH_SEGMENTS * HISTORY,
                used_seeds: MAX_BATCH_SEGMENTS * HISTORY / 32,
                status: MAX_BATCH_SEGMENTS,
                error: 1,
                raw: (window + CARRY_BYTES).next_multiple_of(4),
                carry: CARRY_BYTES,
            }
        };
        sum_allocation_bytes([index::Workspace::upper_bound(source), bounds.bytes()])
    }
}

#[derive(Default)]
struct Cursor {
    segment: usize,
    group: usize,
    decoded: u32,
    origin: u32,
    source_bytes_uploaded: usize,
    descriptor_bytes_uploaded: usize,
}

impl Cursor {
    fn history_move(
        &self,
        origin: u32,
        raw_len: usize,
        carry_len: usize,
    ) -> Result<Option<Range<usize>>, GpuMatchError> {
        if !(self.origin..=self.decoded).contains(&origin) {
            return Err(GpuMatchError::Message(
                "invalid inflate history origin".into(),
            ));
        }
        let end = (self.decoded - self.origin) as usize;
        if end > raw_len {
            return Err(GpuMatchError::Message(
                "decoded prefix exceeds raw workspace".into(),
            ));
        }
        if origin == self.origin {
            return Ok(None);
        }
        let offset = (origin - self.origin) as usize;
        if end - offset > carry_len.min(CARRY_BYTES) {
            return Err(GpuMatchError::Message(
                "inflate carry exceeds bounded workspace".into(),
            ));
        }
        Ok(Some(offset..end))
    }
}

/// Validated nonempty group of consecutive decoded segments. Both index
/// producers use this domain before allocating or launching the decoder.
#[derive(Clone, Copy)]
struct GroupBounds {
    count: u32,
    start: u32,
    end: u32,
}

impl GroupBounds {
    fn new(count: u32, start: u32, end: u32) -> Result<Self, GpuMatchError> {
        if !(1..=MAX_BATCH_SEGMENTS).contains(&(count as usize))
            || end <= start
            || u64::from(end - start) > u64::from(count) * MAX_SEGMENT as u64
        {
            return Err(GpuMatchError::Message(
                "invalid inflate group extent".into(),
            ));
        }
        Ok(Self { count, start, end })
    }

    fn validate_decode(
        self,
        cursor: &Cursor,
        target: u32,
        window: u32,
        raw_len: usize,
    ) -> Result<(), GpuMatchError> {
        if self.start != cursor.decoded
            || cursor.origin > self.start
            || self.start >= target
            || u64::from(self.end) > u64::from(target) + MAX_SEGMENT as u64
            || (self.end - cursor.origin) as usize > raw_len
            || !(256..=HISTORY).contains(&(window as usize))
            || !window.is_power_of_two()
        {
            return Err(GpuMatchError::Message(
                "inflate group exceeds decoded workspace or history window".into(),
            ));
        }
        Ok(())
    }
}

struct Group<'a> {
    segments: &'a [InflateSegment],
    payload: &'a [u8],
    header: &'a [u8],
    input_origin: u64,
    header_origin: u64,
    bounds: GroupBounds,
}

/// Validate only the selected host descriptors, once before upload. Empty
/// blocks may have been elided by the scanner, so different block headers
/// may follow a gap in the compressed bit stream.
fn validate_host_segment(
    segment: &InflateSegment,
    first: &InflateSegment,
    previous: Option<&InflateSegment>,
) -> Result<(), GpuMatchError> {
    let ordered = segment.header_bit < segment.header_end_bit
        && segment.header_end_bit <= segment.start_bit
        && segment.start_bit < segment.end_bit
        && segment.start < segment.end
        && (segment.end - segment.start) as usize <= MAX_SEGMENT
        && segment.kind <= 2;
    let header_valid = segment
        .header_end_bit
        .div_ceil(8)
        .saturating_sub(segment.header_bit / 8)
        <= INDEX_HEADER_MAX_BYTES as u64
        && if segment.header_bit == first.header_bit {
            segment.header_end_bit == first.header_end_bit && segment.kind == first.kind
        } else {
            segment.header_bit >= first.start_bit
        };
    let consecutive = previous.is_none_or(|previous| {
        let contiguous_payload = segment.start_bit == previous.end_bit;
        segment.start == previous.end
            && if segment.header_bit == previous.header_bit {
                !previous.ends_block
                    && segment.header_end_bit == previous.header_end_bit
                    && segment.kind == previous.kind
                    && contiguous_payload
            } else {
                segment.header_bit >= previous.end_bit
            }
    });
    if !(ordered && header_valid && consecutive) {
        return Err(GpuMatchError::Message(
            "invalid host inflate segment geometry".into(),
        ));
    }
    Ok(())
}

impl<'a> Group<'a> {
    fn next(
        source: &'a [u8],
        segments: &'a [InflateSegment],
        target: u32,
    ) -> Result<Self, GpuMatchError> {
        let first = segments.first().ok_or_else(|| {
            GpuMatchError::Message("inflate index ended before decoded bound".into())
        })?;
        let input_origin = first.start_bit / 8;
        let mut previous = None;
        let mut count = 0;
        for segment in segments.iter().take(MAX_BATCH_SEGMENTS) {
            let end_byte = segment.end_bit.div_ceil(8);
            let span = end_byte
                .checked_sub(input_origin)
                .ok_or_else(|| GpuMatchError::Message("invalid inflate payload origin".into()))?;
            if span > MAX_BATCH_INPUT as u64 {
                break;
            }
            validate_host_segment(segment, first, previous)?;
            count += 1;
            previous = Some(segment);
            if segment.end >= target {
                break;
            }
        }
        let last = previous.ok_or_else(|| {
            GpuMatchError::Message("inflate segment exceeds bounded input batch".into())
        })?;
        let bounds = GroupBounds::new(count, first.start, last.end)?;
        let header_origin = first.header_bit / 8;
        let header_end = first.header_end_bit.div_ceil(8);
        let slice = |start: u64, end: u64| -> Result<&[u8], GpuMatchError> {
            source
                .get(
                    usize::try_from(start).map_err(failure)?
                        ..usize::try_from(end).map_err(failure)?,
                )
                .ok_or_else(|| GpuMatchError::Message("inflate index points outside source".into()))
        };
        Ok(Self {
            segments: &segments[..count as usize],
            payload: slice(input_origin, last.end_bit.div_ceil(8))?,
            header: slice(header_origin, header_end)?,
            input_origin,
            header_origin,
            bounds,
        })
    }
}

enum DecodeBatch<'a> {
    Host(Group<'a>),
    Device(index::DeviceGroup, u32),
}

impl DecodeBatch<'_> {
    const fn bounds(&self) -> GroupBounds {
        match self {
            Self::Host(group) => group.bounds,
            Self::Device(group, _) => group.bounds,
        }
    }
}

impl Decoder {
    pub(super) fn new(
        stream: Arc<CudaStream>,
        module: &Arc<CudaModule>,
    ) -> Result<Self, GpuMatchError> {
        Ok(Self {
            kernels: Kernels::new(module)?,
            indexer: index::Indexer::new(Arc::clone(&stream), module)?,
            workspace: Mutex::new(Workspace::empty()),
            stream,
        })
    }

    pub(super) fn upper_bound(window: usize, source: usize) -> Result<usize, GpuMatchError> {
        Workspace::upper_bound(window, source)
    }

    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> Result<usize, GpuMatchError> {
        Ok(self
            .workspace
            .lock()
            .map_err(GpuMatchError::poisoned)?
            .allocated_bytes())
    }

    pub(super) fn initialize(&mut self) -> Result<(), GpuMatchError> {
        self.workspace
            .get_mut()
            .map_err(GpuMatchError::poisoned)?
            .initialize(&self.stream)
    }

    pub(super) fn discard_all(&mut self) -> Result<(), GpuMatchError> {
        self.workspace
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .discard_all()
    }

    fn device_index(
        &self,
        source: &[u8],
        limit: u32,
        compression_window: u32,
    ) -> Result<Option<index::DeviceIndex>, GpuMatchError> {
        let mut w = self.workspace.lock().map_err(GpuMatchError::poisoned)?;
        self.indexer
            .prepare(&mut w.index, source, limit, compression_window)
    }

    fn retain_history(
        &self,
        w: &mut Workspace,
        cursor: &mut Cursor,
        origin: u32,
    ) -> Result<(), GpuMatchError> {
        let Some(range) =
            cursor.history_move(origin, w.raw.read()?.len(), w.carry.read()?.len())?
        else {
            return Ok(());
        };
        let retained = range.len();
        if retained != 0 {
            self.stream
                .memcpy_dtod(&w.raw.read()?.slice(range), w.carry.write()?)
                .map_err(failure)?;
            self.stream
                .memcpy_dtod(&w.carry.read()?.slice(..retained), w.raw.write()?)
                .map_err(failure)?;
        }
        cursor.origin = origin;
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "validated inflate segment ABI and exclusively stream-owned bounded buffers"
    )]
    fn decode_group(
        &self,
        w: &mut Workspace,
        group: DecodeBatch<'_>,
        cursor: &mut Cursor,
        window: u32,
        target: u32,
    ) -> Result<(), GpuMatchError> {
        let bounds = group.bounds();
        bounds.validate_decode(cursor, target, window, w.raw.read()?.len())?;
        let GroupBounds {
            count,
            start: base,
            end,
        } = bounds;
        let seed_count = (count * window) as usize;
        let word_count = count as usize * WORDS_PER_SEGMENT;
        w.symbolic.reserve((end - base) as usize)?;
        w.seeds.reserve(seed_count)?;
        w.used_seeds.reserve(seed_count / 32)?;
        w.status.reserve(count as usize)?;
        let (input, header, input_origin, header_origin, first_header, descriptors, ranges, tokens) =
            match group {
                DecodeBatch::Device(group, tokens) => {
                    let offset = group.offset * WORDS_PER_SEGMENT;
                    cursor.group += 1;
                    (
                        w.index.source.read()?,
                        w.index.source.read()?,
                        0_u64,
                        0_u64,
                        0_u64,
                        w.index.segments.read()?.slice(offset..offset + word_count),
                        w.index
                            .ranges
                            .read()?
                            .slice(group.offset * 2..(group.offset + count as usize) * 2),
                        tokens,
                    )
                }
                DecodeBatch::Host(group) => {
                    let first = group
                        .segments
                        .first()
                        .ok_or_else(|| GpuMatchError::Message("empty inflate group".into()))?;
                    let words = group
                        .segments
                        .iter()
                        .flat_map(|s| {
                            [
                                s.header_bit,
                                s.header_end_bit,
                                s.start_bit,
                                s.end_bit,
                                u64::from(s.start) | (u64::from(s.end) << 32),
                                u64::from(s.kind) | (u64::from(s.ends_block) << 32),
                            ]
                        })
                        .collect::<Vec<_>>();
                    w.input.reserve(group.payload.len())?;
                    w.header.reserve(group.header.len())?;
                    w.segments.reserve(words.len())?;
                    self.stream
                        .memcpy_htod(group.payload, w.input.write()?)
                        .map_err(failure)?;
                    self.stream
                        .memcpy_htod(group.header, w.header.write()?)
                        .map_err(failure)?;
                    self.stream
                        .memcpy_htod(&words, w.segments.write()?)
                        .map_err(failure)?;
                    cursor.source_bytes_uploaded += group.payload.len() + group.header.len();
                    cursor.descriptor_bytes_uploaded += words.len() * core::mem::size_of::<u64>();
                    cursor.segment += count as usize;
                    (
                        w.input.read()?,
                        w.header.read()?,
                        group.input_origin,
                        group.header_origin,
                        first.header_bit,
                        w.segments.read()?.slice(..word_count),
                        w.index.ranges.read()?.slice(..1),
                        0_u32,
                    )
                }
            };
        self.stream
            .memset_zeros(&mut w.used_seeds.write()?.slice_mut(..seed_count / 32))
            .map_err(failure)?;
        launch!(self,inflate_symbolic,(count.div_ceil(4),1,1),WORKGROUP_SIZE;
            input,header,&input_origin,&header_origin,&first_header,
            &descriptors,&count,w.index.tokens.read()?,&ranges,&tokens,w.symbolic.write()?,w.status.write()?,w.used_seeds.write()?,&window,&base);
        launch!(self,inflate_status,(count.div_ceil(WORKGROUP_SIZE),1,1),WORKGROUP_SIZE;
            w.status.read()?,&count,w.error.write()?);
        launch!(self,inflate_seed,(8,count,1),WORKGROUP_SIZE;
            &descriptors,w.symbolic.read()?,w.raw.read()?,w.used_seeds.read()?,w.seeds.write()?,w.error.write()?,&window,&base,&cursor.origin);
        launch!(self,inflate_resolve,(32,count,1),WORKGROUP_SIZE;
            &descriptors,w.symbolic.read()?,w.seeds.read()?,w.raw.write()?,w.error.read()?,&window,&base,&cursor.origin);
        // Do not synchronize between inflate and compression. The error
        // flag is cumulative and read with the compact compression metadata.
        // On an invalid group all later resolve kernels are suppressed;
        // the bounded raw allocation remains safe to read, but no result
        // can be published until that error flag has been checked.
        cursor.decoded = end;
        Ok(())
    }

    fn decode_to(
        &self,
        w: &mut Workspace,
        source: &[u8],
        scan: &ScanAhead<'_>,
        cursor: &mut Cursor,
        target: u32,
    ) -> Result<(), GpuMatchError> {
        while cursor.decoded < target {
            let group = match &scan.source {
                SourceIndex::Device { groups, tokens, .. } => DecodeBatch::Device(
                    *groups.get(cursor.group).ok_or_else(|| {
                        GpuMatchError::Message("CUDA decode schedule ended early".into())
                    })?,
                    *tokens,
                ),
                SourceIndex::Host(_) => DecodeBatch::Host(Group::next(
                    source,
                    scan.pending.get(cursor.segment..).ok_or_else(|| {
                        GpuMatchError::Message("inflate segment cursor outside index".into())
                    })?,
                    target,
                )?),
            };
            self.decode_group(w, group, cursor, scan.window(), target)?;
        }
        Ok(())
    }
}

enum SourceIndex<'a> {
    Host(Box<IndexScanner<'a>>),
    Device {
        groups: Vec<index::DeviceGroup>,
        tokens: u32,
        decoded: u32,
        window: u32,
        adler: u32,
    },
}

struct ScanAhead<'a> {
    source: SourceIndex<'a>,
    pending: Vec<InflateSegment>,
    count: usize,
    processed: usize,
    source_bytes_uploaded: usize,
    descriptor_bytes_uploaded: usize,
}

impl<'a> ScanAhead<'a> {
    fn new(source: &'a [u8], limit: u32, uploaded: usize) -> Result<Self, ReturnCode> {
        Ok(Self {
            source: SourceIndex::Host(Box::new(IndexScanner::new(source, limit)?)),
            pending: Vec::new(),
            count: 0,
            processed: 0,
            source_bytes_uploaded: uploaded,
            descriptor_bytes_uploaded: 0,
        })
    }

    fn device(index: index::DeviceIndex, uploaded: usize) -> Self {
        Self {
            source: SourceIndex::Device {
                groups: index.groups,
                tokens: index.tokens,
                decoded: index.decoded,
                window: index.window,
                adler: index.adler,
            },
            count: 0,
            pending: Vec::new(),
            processed: 0,
            source_bytes_uploaded: uploaded,
            descriptor_bytes_uploaded: 0,
        }
    }

    fn decoded(&self) -> usize {
        match &self.source {
            SourceIndex::Host(scanner) => scanner.decoded(),
            SourceIndex::Device { decoded, .. } => *decoded as usize,
        }
    }

    fn adler(&self) -> Option<u32> {
        match &self.source {
            SourceIndex::Host(scanner) => scanner.adler(),
            SourceIndex::Device { adler, .. } => Some(*adler),
        }
    }

    fn window(&self) -> u32 {
        match &self.source {
            SourceIndex::Host(scanner) => scanner.window(),
            SourceIndex::Device { window, .. } => *window,
        }
    }

    const fn is_device(&self) -> bool {
        matches!(self.source, SourceIndex::Device { .. })
    }

    fn fill_to(&mut self, target: usize) -> Result<(), ReturnCode> {
        let SourceIndex::Host(scanner) = &mut self.source else {
            return Ok(());
        };
        // One extra segment decides BFINAL at an exact window boundary.
        while scanner.adler().is_none() && scanner.decoded() <= target {
            let segment = scanner.next_segment()?.ok_or(ReturnCode::DataError)?;
            self.count += 1;
            if self.count > MAX_INDEX_SEGMENTS {
                return Err(ReturnCode::BufError);
            }
            if segment.start != segment.end {
                self.pending.push(segment);
            }
        }
        Ok(())
    }

    fn result(&self, output: Vec<u8>, code: ReturnCode) -> GpuTranscodeResult {
        GpuTranscodeResult {
            output,
            decoded_len: self.adler().map(|_| self.decoded()),
            decoded_bytes_indexed: self.decoded(),
            decoded_bytes_processed: self.processed,
            source_bytes_uploaded: self.source_bytes_uploaded,
            descriptor_bytes_uploaded: self.descriptor_bytes_uploaded,
            device_indexed: self.is_device(),
            device_tokens: match &self.source {
                SourceIndex::Device { tokens, .. } => *tokens,
                SourceIndex::Host(_) => 0,
            },
            code,
        }
    }
}

impl ResidentEncoder {
    fn transcode(
        &self,
        source: &[u8],
        mut scan: ScanAhead<'_>,
        options: GpuTranscodeOptions,
        settings: ResidentConfig,
        index_tiles: u32,
    ) -> Result<GpuTranscodeResult, GpuMatchError> {
        let wrapper = settings.wrapper;
        let limit = options.output_limit;
        let mut output = Vec::new();
        let (header, n) = stream_header(wrapper, settings.level);
        if !append(&mut output, &header[..n], limit) {
            return Ok(scan.result(output, ReturnCode::BufError));
        }
        let mut checksum = Checksum::new(wrapper);
        let window = options.window.get().min(MAX_WINDOW);
        if let Err(code) = scan.fill_to(window) {
            return Ok(scan.result(Vec::new(), code));
        }
        if scan.decoded() == 0 && !append(&mut output, &[3, 0], limit) {
            return Ok(scan.result(output, ReturnCode::BufError));
        }
        let mut w = self
            .decoder
            .workspace
            .lock()
            .map_err(GpuMatchError::poisoned)?;
        w.raw.reserve(
            (window.min(options.decoded_limit as usize) + CARRY_BYTES).next_multiple_of(4),
        )?;
        w.carry.reserve(CARRY_BYTES)?;
        let mut cursor = Cursor {
            source_bytes_uploaded: scan.source_bytes_uploaded,
            ..Cursor::default()
        };
        self.stream
            .memset_zeros(w.error.write()?)
            .map_err(failure)?;
        let source_window = scan.window();
        let history = (source_window as usize).max(settings.history());
        let mut b = self.buffers.lock().map_err(GpuMatchError::poisoned)?;
        let mut start = 0;
        while start < scan.decoded() {
            if output.len() == limit {
                return Ok(scan.result(output, ReturnCode::BufError));
            }
            let end = start.saturating_add(window).min(scan.decoded());
            let origin = start.saturating_sub(history);
            self.decoder.retain_history(
                &mut w,
                &mut cursor,
                u32::try_from(origin).map_err(failure)?,
            )?;
            self.decoder.decode_to(
                &mut w,
                source,
                &scan,
                &mut cursor,
                u32::try_from(end).map_err(failure)?,
            )?;
            scan.source_bytes_uploaded = cursor.source_bytes_uploaded;
            scan.descriptor_bytes_uploaded = cursor.descriptor_bytes_uploaded;
            scan.pending.drain(..cursor.segment);
            cursor.segment = 0;
            let input_origin = start.saturating_sub(settings.history());
            let final_window = scan.adler().is_some() && end == scan.decoded();
            let g = Geometry::new(
                end - input_origin,
                start - input_origin,
                final_window,
                settings,
            )?
            .with_index_tiles(index_tiles);
            let input = DeviceInput::new(w.raw.read()?, input_origin - origin, g)?;
            self.submit_window(&mut b, input)?;
            // The stream is now busy with index, parse and entropy kernels.
            // Discover the next window's token boundaries on the host before
            // synchronizing for the compact result. No extra thread pool.
            let next = if final_window {
                Ok(())
            } else {
                scan.fill_to(end.saturating_add(window))
            };
            self.stream
                .memcpy_dtod(w.error.read()?, &mut b.meta.write()?.slice_mut(4..5))
                .map_err(failure)?;
            let piece = self.read_window(&b, g, limit - output.len(), true)?;
            scan.processed = end;
            output.extend_from_slice(&piece.output);
            if !piece.complete {
                return Ok(scan.result(output, ReturnCode::BufError));
            }
            if let Err(code) = next {
                return Ok(scan.result(Vec::new(), code));
            }
            checksum.update(&piece, end - start);
            start = end;
        }
        drop(b);
        drop(w);
        finish_transcode(&scan, output, checksum, start, limit)
    }
}

fn finish_transcode(
    scan: &ScanAhead<'_>,
    mut output: Vec<u8>,
    checksum: Checksum,
    start: usize,
    limit: usize,
) -> Result<GpuTranscodeResult, GpuMatchError> {
    let (trailer, n) = checksum.trailer(start);
    if Some(u32::from_be_bytes(
        trailer[..n].try_into().map_err(failure)?,
    )) != scan.adler()
    {
        return Ok(scan.result(Vec::new(), ReturnCode::DataError));
    }
    let code = if append(&mut output, &trailer[..n], limit) {
        ReturnCode::Ok
    } else {
        ReturnCode::BufError
    };
    Ok(scan.result(output, code))
}

// Distinguish unsupported speculative indexing from an actual completed
// request that decoded fewer bytes than the caller's minimum.
enum DeviceAttempt {
    Unavailable,
    Complete(Option<GpuTranscodeResult>),
}

impl ResidentPool {
    /// Decode one independently framed member with a known, bounded output size.
    pub(in crate::deflate::gpu_match::cuda) fn decompress_zlib_exact(
        &self,
        source: &[u8],
        expected: usize,
    ) -> Result<Vec<u8>, GpuMatchError> {
        if expected > MAX_WINDOW {
            return Err(GpuMatchError::Message(
                "CUDA exact decode exceeds maximum window".into(),
            ));
        }
        let limit = u32::try_from(expected).map_err(failure)?;
        let indexed_source = if index::eligible(source)
            && self
                .pool
                .can_fit(super::Capacity::Resident(LaneCapacity::transcode(
                    expected.max(1),
                    source.len(),
                )))? {
            source.len()
        } else {
            0
        };
        self.acquire(LaneCapacity::transcode(expected.max(1), indexed_source))?
            .run(|encoder| {
                let mut scan = if indexed_source != 0 {
                    match encoder.decoder.device_index(source, limit, limit.max(1))? {
                        Some(index) => ScanAhead::device(index, indexed_source),
                        None => ScanAhead::new(source, limit, indexed_source).map_err(|code| {
                            GpuMatchError::Message(format!("zlib index: {code:?}"))
                        })?,
                    }
                } else {
                    ScanAhead::new(source, limit, 0)
                        .map_err(|code| GpuMatchError::Message(format!("zlib index: {code:?}")))?
                };
                scan.fill_to(expected)
                    .map_err(|code| GpuMatchError::Message(format!("zlib index: {code:?}")))?;
                let checksum = scan
                    .adler()
                    .ok_or_else(|| GpuMatchError::Message("incomplete zlib member".into()))?;
                if scan.decoded() != expected {
                    return Err(GpuMatchError::Message(
                        "unexpected zlib decoded length".into(),
                    ));
                }
                let mut w = encoder
                    .decoder
                    .workspace
                    .lock()
                    .map_err(GpuMatchError::poisoned)?;
                w.raw
                    .reserve((expected + CARRY_BYTES).next_multiple_of(4))?;
                encoder
                    .stream
                    .memset_zeros(w.error.write()?)
                    .map_err(failure)?;
                let mut cursor = Cursor::default();
                encoder
                    .decoder
                    .decode_to(&mut w, source, &scan, &mut cursor, limit)?;
                let errors = encoder
                    .stream
                    .clone_dtoh(&w.error.read()?.slice(..1))
                    .map_err(failure)?;
                if errors != [0] || cursor.decoded != limit {
                    return Err(GpuMatchError::Message("CUDA inflate failed".into()));
                }
                let output = if expected == 0 {
                    Vec::new()
                } else {
                    encoder
                        .stream
                        .clone_dtoh(&w.raw.read()?.slice(..expected))
                        .map_err(failure)?
                };
                if crate::adler32::adler32(1, &output) != checksum {
                    return Err(GpuMatchError::Message("zlib Adler-32 mismatch".into()));
                }
                Ok(output)
            })
    }

    pub(in crate::deflate::gpu_match::cuda) fn recompress_zlib(
        &self,
        source: &[u8],
        options: GpuTranscodeOptions,
        distance: u32,
    ) -> Result<Option<GpuTranscodeResult>, GpuMatchError> {
        let settings = ResidentConfig::new(options.config, options.search_budget, distance)?;
        if !matches!(settings.wrapper, Wrapper::Zlib(_)) {
            return Err(GpuMatchError::Message(
                "CUDA zlib transcode requires a zlib output wrapper".into(),
            ));
        }
        if options.minimum_decoded_len > options.decoded_limit {
            return Ok(None);
        }
        // A DEFLATE match emits at most 258 bytes for two encoded bits;
        // no valid member can expand beyond this loose upper bound.
        if options.minimum_decoded_len as usize > source.len().saturating_mul(1032) {
            return Ok(None);
        }
        let window = options
            .window
            .get()
            .min(MAX_WINDOW)
            .min(options.decoded_limit as usize)
            .max(1);
        let mut uploaded = 0;
        if options.output_limit > 2 && index::eligible(source) {
            let capacity = LaneCapacity::transcode(window, source.len());
            if self.pool.can_fit(super::Capacity::Resident(capacity))? {
                uploaded = source.len();
                let result = self.acquire(capacity)?.run(|encoder| {
                    let Some(index) = encoder.decoder.device_index(
                        source,
                        options.decoded_limit,
                        u32::try_from(options.window.get().min(MAX_WINDOW)).map_err(failure)?,
                    )?
                    else {
                        return Ok(DeviceAttempt::Unavailable);
                    };
                    if index.decoded < options.minimum_decoded_len {
                        return Ok(DeviceAttempt::Complete(None));
                    }
                    encoder
                        .transcode(
                            source,
                            ScanAhead::device(index, uploaded),
                            options,
                            settings,
                            self.index_tiles,
                        )
                        .map(|result| DeviceAttempt::Complete(Some(result)))
                })?;
                if let DeviceAttempt::Complete(result) = result {
                    return Ok(result);
                }
            }
        }
        // Resource-bounded speculation is optional. Preserve the complete
        // streaming decoder for oversized or pathological members and its
        // cap-exhaustion/error semantics.
        let mut scan = match ScanAhead::new(source, options.decoded_limit, uploaded) {
            Ok(scan) => scan,
            Err(code) => {
                return Ok(Some(GpuTranscodeResult {
                    output: Vec::new(),
                    decoded_len: None,
                    decoded_bytes_indexed: 0,
                    decoded_bytes_processed: 0,
                    source_bytes_uploaded: uploaded,
                    descriptor_bytes_uploaded: 0,
                    device_indexed: false,
                    device_tokens: 0,
                    code,
                }));
            }
        };
        if options.minimum_decoded_len != 0 {
            let minimum = options.minimum_decoded_len as usize;
            if let Err(code) = scan.fill_to(minimum - 1) {
                return Ok(Some(scan.result(Vec::new(), code)));
            }
            if scan.decoded() < minimum {
                return Ok(None);
            }
        }
        self.acquire(LaneCapacity::transcode(window, 0))?
            .run(|encoder| encoder.transcode(source, scan, options, settings, self.index_tiles))
            .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeflateConfig;
    use crate::{
        BatchJob, GpuMatchSearcher, InflateConfig, Strategy, compress_bound, compress_slice,
        compress_slices_batch_gpu_windowed, decompress_slice,
    };
    use std::num::NonZeroUsize;

    #[test]
    fn decoded_cursor_checks_history_and_group_extents() -> Result<(), GpuMatchError> {
        let cursor = Cursor {
            origin: u32::MAX - 1000,
            decoded: u32::MAX - 100,
            ..Cursor::default()
        };
        assert_eq!(cursor.history_move(cursor.origin, 900, 0)?, None);
        assert_eq!(
            cursor.history_move(cursor.origin + 800, 900, 100)?,
            Some(800..900)
        );
        assert!(cursor.history_move(cursor.origin - 1, 900, 900).is_err());
        assert!(cursor.history_move(cursor.decoded + 1, 900, 900).is_err());
        assert!(cursor.history_move(cursor.origin + 1, 899, 900).is_err());
        assert!(cursor.history_move(cursor.origin + 1, 900, 898).is_err());
        assert!(GroupBounds::new(0, 0, 1).is_err());
        assert!(GroupBounds::new(1, 5, 4).is_err());
        assert!(GroupBounds::new(1, 0, u32::try_from(MAX_SEGMENT).map_err(failure)? + 1).is_err());
        let valid = GroupBounds::new(1, cursor.decoded, u32::MAX)?;
        valid.validate_decode(&cursor, u32::MAX, 32768, 1000)?;
        for window in [0, 128, 257, 65536] {
            assert!(
                valid
                    .validate_decode(&cursor, u32::MAX, window, 1000)
                    .is_err()
            );
        }
        assert!(
            valid
                .validate_decode(&cursor, u32::MAX, 32768, 999)
                .is_err()
        );
        assert!(
            valid
                .validate_decode(&cursor, cursor.decoded, 32768, 1000)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn host_group_rejects_inconsistent_descriptors() -> Result<(), GpuMatchError> {
        let source = [0; 32];
        let first = InflateSegment {
            header_bit: 16,
            header_end_bit: 19,
            start_bit: 19,
            end_bit: 27,
            start: 0,
            end: 4,
            kind: 1,
            ends_block: false,
        };
        let second = InflateSegment {
            start_bit: 27,
            end_bit: 31,
            start: 4,
            end: 8,
            ends_block: true,
            ..first
        };
        let segments = [first, second];
        let group = Group::next(&source, &segments, 8)?;
        assert_eq!(
            (group.bounds.count, group.bounds.start, group.bounds.end),
            (2, 0, 8)
        );
        for invalid in [
            InflateSegment { start: 5, ..second },
            InflateSegment {
                start_bit: 26,
                ..second
            },
            InflateSegment {
                header_end_bit: 20,
                ..second
            },
            InflateSegment {
                header_bit: 20,
                header_end_bit: 21,
                ..second
            },
            InflateSegment {
                end_bit: 300,
                ..second
            },
            InflateSegment { end: 4, ..second },
        ] {
            assert!(Group::next(&source, &[first, invalid], 8).is_err());
        }
        // Empty blocks can be omitted between two nonempty segments.
        let next_block = InflateSegment {
            header_bit: 40,
            header_end_bit: 43,
            start_bit: 43,
            end_bit: 48,
            ..second
        };
        assert!(Group::next(&source, &[first, next_block], 8).is_ok());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_transcode_uses_streaming_when_device_index_exceeds_admission_ceiling()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::super::{Pool, Resource};
        let (mut backend, _) = super::super::super::CudaBackend::new(0, true)?;
        let input = b"bounded streaming admission fixture".repeat(16384);
        let mut source = vec![0; compress_bound(input.len())];
        let config = DeflateConfig::new(6);
        let (source, code) = compress_slice(&mut source, &input, config);
        assert_eq!(code, ReturnCode::Ok);
        assert!(index::eligible(source));
        let window = NonZeroUsize::new(super::super::MIB).ok_or("window")?;
        let streaming = LaneCapacity::transcode(window.get(), 0).bytes()?;
        let indexed = LaneCapacity::transcode(window.get(), source.len()).bytes()?;
        assert!(indexed > streaming);
        let pool = Arc::new(Pool::new(streaming, Resource::retire));
        backend.pool = Arc::clone(&pool);
        let resident = backend.resident.as_mut().ok_or("resident encoder")?;
        resident.pool = Arc::clone(&pool);
        let result = resident
            .recompress_zlib(
                source,
                GpuTranscodeOptions {
                    output_limit: compress_bound(input.len()),
                    decoded_limit: u32::try_from(input.len())?,
                    minimum_decoded_len: 0,
                    config,
                    search_budget: 7,
                    window,
                },
                32_506,
            )?
            .ok_or("transcode result")?;
        assert_eq!(result.code, ReturnCode::Ok);
        assert!(!result.device_indexed);
        assert_eq!(result.decoded_len, Some(input.len()));
        let mut decoded = vec![0; input.len()];
        let (decoded, code) =
            decompress_slice(&mut decoded, &result.output, InflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        assert_eq!(decoded, input);
        assert_eq!(pool.stats()?.reserved_bytes, streaming);
        assert_eq!(pool.stats()?.peak_reserved_bytes, streaming);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    #[expect(
        unsafe_code,
        reason = "exercise the actual resolve ABI with a bounded synthetic segment"
    )]
    fn cuda_resolve_handles_maximum_decoded_positions() -> Result<(), Box<dyn std::error::Error>> {
        let (backend, _) = super::super::super::CudaBackend::new(0, true)?;
        let pool = backend.resident.as_deref().ok_or("resident encoder")?;
        pool.acquire(LaneCapacity::transcode(super::super::MIB, 0))?.run(|encoder| {
            let decoder = &encoder.decoder;
            let mut guard = decoder.workspace.lock().map_err(GpuMatchError::poisoned)?;
            let w = &mut *guard;
            let end = u32::MAX;
            let start = end - 129;
            let origin = start - 3;
            let count = 1u32;
            let window = 256u32;
            let descriptors = [0u64, 0, 0, 0, u64::from(start) | (u64::from(end) << 32), 0];
            let symbols = (0..129u16).map(|i| if i % 2 == 0 { i } else { 256 + i }).collect::<Vec<_>>();
            let seeds = (0..=255u8).rev().collect::<Vec<_>>();
            w.segments.reserve(descriptors.len())?;
            w.symbolic.reserve(symbols.len())?;
            w.seeds.reserve(seeds.len())?;
            w.raw.reserve(132)?;
            decoder.stream.memcpy_htod(&descriptors, w.segments.write()?).map_err(failure)?;
            decoder.stream.memcpy_htod(&symbols, w.symbolic.write()?).map_err(failure)?;
            decoder.stream.memcpy_htod(&seeds, w.seeds.write()?).map_err(failure)?;
            decoder.stream.memset_zeros(w.raw.write()?).map_err(failure)?;
            decoder.stream.memset_zeros(w.error.write()?).map_err(failure)?;
            // No actual 4 GiB allocation: offsets are absolute but all
            // accessible ranges are confined to this small segment.
            launch!(decoder,inflate_resolve,(32,count,1),WORKGROUP_SIZE;
                w.segments.read()?, w.symbolic.read()?, w.seeds.read()?, w.raw.write()?, w.error.read()?, &window, &start, &origin);
            let output = decoder.stream.clone_dtoh(&w.raw.read()?.slice(..132)).map_err(failure)?;
            drop(guard);
            assert_eq!(&output[..3], &[0; 3]);
            for (&symbol, &byte) in symbols.iter().zip(&output[3..]) {
                assert_eq!(byte, if symbol < 256 { u8::try_from(symbol).map_err(failure)? } else { seeds[usize::from(symbol - 256)] });
            }
            Ok(())
        })?;
        Ok(())
    }

    #[cfg(feature = "parallel")]
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_transcode_batch_preserves_order_and_routing() -> Result<(), Box<dyn std::error::Error>>
    {
        let searcher = GpuMatchSearcher::new(Some("cuda:0"))?;
        let pool = crate::BatchCodec::new(NonZeroUsize::new(4).ok_or("workers")?)?;
        let input = b"independent CUDA decode lane payload".repeat(27_000);
        let mut source = vec![0; compress_bound(input.len())];
        let (source, code) = compress_slice(&mut source, &input, DeflateConfig::new(6));
        let source: &[u8] = source;
        assert_eq!(code, ReturnCode::Ok);
        let options = GpuTranscodeOptions {
            output_limit: compress_bound(input.len()),
            decoded_limit: u32::try_from(input.len())?,
            minimum_decoded_len: 0,
            config: DeflateConfig::new(9),
            search_budget: 128,
            window: NonZeroUsize::new(65_537).ok_or("window")?,
        };
        let mut jobs = [
            (source, options),
            (
                source,
                GpuTranscodeOptions {
                    output_limit: 8,
                    ..options
                },
            ),
            (
                source,
                GpuTranscodeOptions {
                    decoded_limit: u32::MAX,
                    minimum_decoded_len: options.decoded_limit + 1,
                    ..options
                },
            ),
            (&source[..source.len() - 1], options),
            (source, options),
        ];
        let expected = jobs
            .iter()
            .map(|&(source, options)| searcher.recompress_zlib(source, options))
            .collect::<Result<Vec<_>, _>>()?;
        let actual = pool.recompress_zlib_batch(&mut jobs, &searcher)?;
        for (actual, expected) in actual.into_iter().zip(expected) {
            match (actual, expected) {
                (Some(a), Some(e)) => {
                    assert_eq!(a.code, e.code);
                    assert_eq!(a.output, e.output);
                    assert_eq!(a.decoded_len, e.decoded_len);
                    assert_eq!(a.decoded_bytes_processed, e.decoded_bytes_processed);
                }
                (a, e) => assert_eq!(a.is_none(), e.is_none()),
            }
        }
        Ok(())
    }

    fn check_bad_source(
        searcher: &GpuMatchSearcher,
        source: &[u8],
        expected: &[u8],
        max: u32,
        options: impl Fn(usize, u32) -> GpuTranscodeOptions,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut corrupt = source.to_vec();
        let last = corrupt.last_mut().ok_or("trailer")?;
        *last ^= 1;
        let result = searcher
            .recompress_zlib(&corrupt, options(expected.len() + 512, max))?
            .ok_or("unexpected transcode routing")?;
        assert_eq!(result.code, ReturnCode::DataError);
        assert_eq!(result.output, [] as [u8; 0]);
        let truncated = searcher
            .recompress_zlib(
                &source[..source.len() - 1],
                options(expected.len() + 512, max),
            )?
            .ok_or("unexpected transcode routing")?;
        assert_eq!(truncated.code, ReturnCode::DataError);
        if max != 0 {
            let bounded = searcher
                .recompress_zlib(source, options(expected.len() + 512, max - 1))?
                .ok_or("unexpected transcode routing")?;
            assert_eq!(bounded.code, ReturnCode::BufError);
        }
        Ok(())
    }

    fn check_resident_index(result: &GpuTranscodeResult, source: &[u8], cap: usize) {
        if cap > 2 {
            assert!(
                result.device_indexed,
                "valid fixture must use the GPU index"
            );
            assert_eq!(result.source_bytes_uploaded, source.len());
            assert_eq!(result.descriptor_bytes_uploaded, 0);
        }
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_transcode_source_windows_and_oversize_index_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let searcher = GpuMatchSearcher::new(Some("cuda:0"))?;
        let input = b"resident token ranges with small source dictionaries".repeat(8193);
        let config = DeflateConfig::new(9);
        let window = NonZeroUsize::new(131_071).ok_or("window")?;
        let options = GpuTranscodeOptions {
            output_limit: compress_bound(input.len()),
            decoded_limit: u32::try_from(input.len())?,
            minimum_decoded_len: 0,
            config,
            search_budget: 128,
            window,
        };
        let mut expected = Vec::new();
        let result = compress_slices_batch_gpu_windowed(
            &mut [BatchJob::with_vec(
                &input,
                &mut expected,
                options.output_limit,
            )?],
            config,
            &searcher,
            options.search_budget,
            window,
        )?[0];
        assert_eq!(result.code, ReturnCode::Ok);
        for window_bits in 9..=15 {
            let mut source = vec![0; compress_bound(input.len())];
            let (source, code) = compress_slice(
                &mut source,
                &input,
                DeflateConfig {
                    window_bits,
                    ..config
                },
            );
            assert_eq!(code, ReturnCode::Ok);
            let result = searcher
                .recompress_zlib(source, options)?
                .ok_or("missing transcode")?;
            assert_eq!(result.code, ReturnCode::Ok);
            assert_eq!(result.output, expected);
            check_resident_index(&result, source, options.output_limit);
            assert_eq!(source[2] & 6, 4, "fixture requires a dynamic block");
            assert!(result.device_tokens > 0, "dynamic tokens were not retained");
        }

        let large = vec![42; index::MAX_SOURCE + 1];
        let mut source = vec![0; compress_bound(large.len())];
        let (source, code) = compress_slice(&mut source, &large, DeflateConfig::new(0));
        assert_eq!(code, ReturnCode::Ok);
        assert!(source.len() > index::MAX_SOURCE);
        let options = GpuTranscodeOptions {
            decoded_limit: u32::try_from(large.len())?,
            output_limit: compress_bound(large.len()),
            window: NonZeroUsize::new(1_048_576).ok_or("window")?,
            ..options
        };
        let result = searcher
            .recompress_zlib(source, options)?
            .ok_or("missing fallback transcode")?;
        assert_eq!(result.code, ReturnCode::Ok);
        assert!(!result.device_indexed);
        assert_eq!(result.device_tokens, 0);
        assert!(result.descriptor_bytes_uploaded > 0);
        let mut decoded = vec![0; large.len()];
        let (decoded, code) =
            decompress_slice(&mut decoded, &result.output, InflateConfig::default());
        assert_eq!(code, ReturnCode::Ok);
        assert_eq!(decoded, large);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_transcode_matches_raw_encoder_and_checks_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let searcher = GpuMatchSearcher::new(Some("cuda:0"))?;
        let config = DeflateConfig::new(9);
        let mut seed = 0x1234_5678u32;
        let random = (0..180_013)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed.to_le_bytes()[0]
            })
            .collect::<Vec<_>>();
        let mut mixed = random[..33_019].repeat(5);
        mixed.extend(b"123456789abcdef".repeat(42_000));
        let repeated = vec![0; 1_040_001];
        let inputs = [b"".as_slice(), b"a", b"abc", &random, &mixed, &repeated];
        let window = NonZeroUsize::new(65_537).ok_or("window")?;
        for input in inputs {
            let mut expected = Vec::new();
            let full = compress_slices_batch_gpu_windowed(
                &mut [BatchJob::with_vec(
                    input,
                    &mut expected,
                    compress_bound(input.len()) + 512,
                )?],
                config,
                &searcher,
                128,
                window,
            )?[0];
            assert_eq!(full.code, ReturnCode::Ok);
            for (level, strategy) in [
                (0, Strategy::Default),
                (6, Strategy::Fixed),
                (9, Strategy::Default),
            ] {
                let mut bytes = vec![0; compress_bound(input.len())];
                let (source, code) = compress_slice(
                    &mut bytes,
                    input,
                    DeflateConfig {
                        level,
                        strategy,
                        ..DeflateConfig::default()
                    },
                );
                assert_eq!(code, ReturnCode::Ok);
                let max = u32::try_from(input.len())?;
                let options = |cap, decoded_limit| GpuTranscodeOptions {
                    output_limit: cap,
                    decoded_limit,
                    minimum_decoded_len: 0,
                    config,
                    search_budget: 128,
                    window,
                };
                let skipped = searcher.recompress_zlib(
                    source,
                    GpuTranscodeOptions {
                        minimum_decoded_len: max.saturating_add(1),
                        decoded_limit: u32::MAX,
                        ..options(expected.len() + 512, max)
                    },
                )?;
                assert!(skipped.is_none());
                for cap in [0, 1, expected.len() / 2, expected.len(), expected.len() + 1] {
                    let actual = searcher
                        .recompress_zlib(source, options(cap, max))?
                        .ok_or("unexpected transcode routing")?;
                    check_resident_index(&actual, source, cap);
                    if actual.code == ReturnCode::Ok {
                        assert_eq!(actual.decoded_len, Some(input.len()));
                    }
                    assert_eq!(actual.output, expected[..expected.len().min(cap)]);
                    assert_eq!(
                        actual.code,
                        if cap < expected.len() {
                            ReturnCode::BufError
                        } else {
                            ReturnCode::Ok
                        }
                    );
                }
                check_bad_source(&searcher, source, &expected, max, options)?;
            }
            let mut scratch = vec![0; input.len()];
            let (decoded, code) =
                decompress_slice(&mut scratch, &expected, InflateConfig::default());
            assert_eq!(code, ReturnCode::Ok);
            assert_eq!(decoded, input);
        }
        Ok(())
    }
}
