//! Compact-source device index. Every speculative edge is validated by the
//! exact block-chain walk before any segment is exposed to the inflater.
use super::{
    GpuMatchError, GroupBounds, MAX_BATCH_SEGMENTS, MAX_SEGMENT, WORDS_PER_SEGMENT, WORKGROUP_SIZE,
    failure,
};
use crate::deflate::gpu_match::cuda::{INFLATE_INDEX_MAX_TOKEN_BITS, INFLATE_INDEX_TILE_BITS};
use cudarc::driver::{CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

pub(super) const MAX_SOURCE: usize = 8 * 1024 * 1024;
const MAX_PRELIMINARY: usize = 1 << 20;
const MAX_HEADERS: usize = 16_384;
const TILE_BITS: usize = INFLATE_INDEX_TILE_BITS;
const MAX_TILES: usize = MAX_SOURCE * 8 / TILE_BITS + MAX_HEADERS;
const MAX_SEGMENTS: usize = 65_536;
const MAX_TOKENS: usize = 16 * 1024 * 1024;
const HEADER_CHUNK_WORDS: u32 = 128;
const TREE_BYTES: usize = 2392;
const PATH_WORDS: usize = INFLATE_INDEX_MAX_TOKEN_BITS * 2;
const BLOCK_WORDS: usize = 3;
const EXTENT_WORDS: usize = 6;

kernel_set! {
    inflate_header_candidates, inflate_validate_bitmap, inflate_count_header_chunks,
    inflate_header_offsets, inflate_scatter_headers, inflate_make_tile_specs,
    inflate_make_tile_tasks, inflate_prepare_tiles, inflate_tile_paths,
    inflate_compose_segments, inflate_assemble_index, inflate_place_segments, inflate_emit_tokens, inflate_schedule_groups,
}

pub(super) struct Indexer {
    stream: Arc<CudaStream>,
    kernels: Kernels,
}

#[derive(Clone, Copy)]
pub(super) struct DeviceGroup {
    pub(super) offset: usize,
    pub(super) bounds: GroupBounds,
}

pub(super) struct DeviceIndex {
    pub(super) groups: Vec<DeviceGroup>,
    pub(super) decoded: u32,
    pub(super) window: u32,
    pub(super) adler: u32,
    pub(super) tokens: u32,
}

scratch_set! {
    pub(super) struct Workspace {
        buffers {
            pub(super) source: u8 = 1,
            pub(super) segments: u64 = 1,
            pub(super) ranges: u32 = 1,
            pub(super) tokens: u32 = 1,
            preliminary: u64 = 1, bitmap: u32 = 1, offsets: u32 = 1,
            headers: u64 = 1, blocks: u64 = 1, tasks: u64 = 1,
            trees: u8 = 1, paths: u64 = 1, extents: u64 = 1,
            relative: u64 = 1, relative_ranges: u32 = 1,
            selected: u32 = 1, counts: u32 = 1, placements: u32 = 1,
            count: u32 = 1, info: u32 = 8, groups: u32 = 1,
        }
    } bounds WorkspaceBounds
}

impl Workspace {
    pub(super) fn upper_bound(source: usize) -> Result<usize, GpuMatchError> {
        if source == 0 {
            return WorkspaceBounds::INITIAL.bytes();
        }
        let source = source.min(MAX_SOURCE);
        let preliminary = source.div_ceil(2).clamp(256, MAX_PRELIMINARY);
        let headers = preliminary.min(MAX_HEADERS);
        let tiles = (source * 8)
            .div_ceil(TILE_BITS)
            .saturating_add(headers)
            .min(MAX_TILES);
        let tokens = (source * 8).min(MAX_TOKENS);

        WorkspaceBounds {
            source: source + 16,
            segments: MAX_SEGMENTS * WORDS_PER_SEGMENT,
            ranges: MAX_SEGMENTS * 2,
            tokens,
            preliminary,
            bitmap: source.div_ceil(4),
            offsets: source.div_ceil(4 * HEADER_CHUNK_WORDS as usize) + 1,
            headers,
            blocks: headers * BLOCK_WORDS,
            tasks: tiles,
            trees: headers * TREE_BYTES,
            paths: tiles * PATH_WORDS,
            extents: headers * EXTENT_WORDS,
            relative: tiles * WORDS_PER_SEGMENT,
            relative_ranges: tiles * 2,
            selected: tiles * 4,
            counts: headers,
            placements: headers * 4,
            count: 1,
            info: 8,
            groups: MAX_SEGMENTS * 4,
        }
        .bytes()
    }
}

/// Bound the speculative workspace, and reject unsupported framing before
/// allocating or uploading anything. Other members use the streaming scanner.
pub(super) fn eligible(source: &[u8]) -> bool {
    if !(7..=MAX_SOURCE).contains(&source.len()) {
        return false;
    }
    let cmf = source[0];
    cmf & 15 == 8
        && cmf >> 4 <= 7
        && u16::from_be_bytes([cmf, source[1]]) % 31 == 0
        && source[1] & 32 == 0
}

impl Indexer {
    pub(super) fn new(
        stream: Arc<CudaStream>,
        module: &Arc<CudaModule>,
    ) -> Result<Self, GpuMatchError> {
        Ok(Self {
            stream,
            kernels: Kernels::new(module)?,
        })
    }

    #[expect(
        unsafe_code,
        reason = "padded compact source, bounded candidate arrays and validated index kernel ABI"
    )]
    fn candidates(
        &self,
        w: &mut Workspace,
        source: &[u8],
        end: u64,
    ) -> Result<Option<u32>, GpuMatchError> {
        w.source.reserve(source.len() + 16)?;
        self.stream
            .memcpy_htod(source, w.source.write()?)
            .map_err(failure)?;
        let capacity =
            u32::try_from(source.len().div_ceil(2).clamp(256, MAX_PRELIMINARY)).map_err(failure)?;
        w.preliminary.reserve(capacity as usize)?;
        self.stream
            .memset_zeros(w.count.write()?)
            .map_err(failure)?;
        let grid = u32::try_from(end.div_ceil(u64::from(WORKGROUP_SIZE))).map_err(failure)?;
        launch!(self,inflate_header_candidates,(grid,1,1),WORKGROUP_SIZE;
            w.source.read()?,&end,w.preliminary.write()?,&capacity,w.count.write()?);
        let count = self.stream.clone_dtoh(w.count.read()?).map_err(failure)?[0];
        if count > capacity {
            return Ok(None);
        }
        if count == 0 {
            return Ok(Some(0));
        }
        let words = u32::try_from(end.div_ceil(32)).map_err(failure)?;
        let chunks = words.div_ceil(HEADER_CHUNK_WORDS);
        w.bitmap.reserve(words as usize)?;
        w.offsets.reserve(chunks as usize + 1)?;
        self.stream
            .memset_zeros(&mut w.bitmap.write()?.slice_mut(..words as usize))
            .map_err(failure)?;
        launch!(self,inflate_validate_bitmap,(count.div_ceil(WORKGROUP_SIZE),1,1),WORKGROUP_SIZE;
            w.source.read()?,&end,w.preliminary.read()?,&count,w.bitmap.write()?);
        launch!(self,inflate_count_header_chunks,(chunks,1,1),HEADER_CHUNK_WORDS;
            w.bitmap.read()?,&words,w.offsets.write()?);
        launch!(self,inflate_header_offsets,(1,1,1),1;w.offsets.write()?,&chunks);
        let valid = self
            .stream
            .clone_dtoh(&w.offsets.read()?.slice(chunks as usize..=chunks as usize))
            .map_err(failure)?[0];
        if valid as usize > MAX_HEADERS {
            return Ok(None);
        }
        if valid != 0 {
            w.headers.reserve(valid as usize)?;
            launch!(self,inflate_scatter_headers,(chunks,1,1),HEADER_CHUNK_WORDS;
                w.bitmap.read()?,&words,w.offsets.read()?,w.headers.write()?);
        }
        Ok(Some(valid))
    }

    #[expect(
        unsafe_code,
        reason = "ordered candidate ranges establish disjoint tile and relative segment capacities"
    )]
    fn extents(
        &self,
        w: &mut Workspace,
        count: u32,
        end: u64,
        window: u32,
        limit: u32,
    ) -> Result<Option<u32>, GpuMatchError> {
        if count == 0 {
            return Ok(Some(0));
        }
        let n = count as usize;
        w.blocks.reserve(n * BLOCK_WORDS)?;
        launch!(self,inflate_make_tile_specs,(1,1,1),1;
            w.headers.read()?,&count,&end,w.blocks.write()?,w.count.write()?);
        let tiles = self.stream.clone_dtoh(w.count.read()?).map_err(failure)?[0];
        let t = tiles as usize;
        if t == 0 || t > MAX_TILES {
            return Ok(None);
        }
        w.tasks.reserve(t)?;
        w.trees.reserve(n * TREE_BYTES)?;
        w.paths.reserve(t * PATH_WORDS)?;
        w.extents.reserve(n * EXTENT_WORDS)?;
        w.relative.reserve(t * WORDS_PER_SEGMENT)?;
        w.counts.reserve(n)?;
        w.relative_ranges.reserve(t * 2)?;
        w.selected.reserve(t * 4)?;
        self.stream
            .memset_zeros(&mut w.selected.write()?.slice_mut(..t * 4))
            .map_err(failure)?;

        launch!(self,inflate_make_tile_tasks,(count,1,1),WORKGROUP_SIZE;w.blocks.read()?,w.tasks.write()?);
        launch!(self,inflate_prepare_tiles,(count.div_ceil(WORKGROUP_SIZE),1,1),WORKGROUP_SIZE;
            w.source.read()?,w.blocks.read()?,&count,w.trees.write()?);
        launch!(self,inflate_tile_paths,(tiles,1,1),WORKGROUP_SIZE;
            w.source.read()?,w.blocks.read()?,w.trees.read()?,w.tasks.read()?,&window,w.paths.write()?);
        launch!(self,inflate_compose_segments,(count.div_ceil(WORKGROUP_SIZE),1,1),WORKGROUP_SIZE;
            w.blocks.read()?,w.trees.read()?,w.paths.read()?,&count,&limit,w.extents.write()?,w.relative.write()?,w.counts.write()?,w.relative_ranges.write()?,w.selected.write()?);
        Ok(Some(tiles))
    }

    #[expect(
        unsafe_code,
        reason = "the exact chain walker validates header, history, output and descriptor bounds"
    )]
    pub(super) fn prepare(
        &self,
        w: &mut Workspace,
        source: &[u8],
        limit: u32,
        compression_window: u32,
    ) -> Result<Option<DeviceIndex>, GpuMatchError> {
        if !eligible(source) {
            return Ok(None);
        }
        let size = source.len() as u64;
        let end = (size - 4) * 8;
        let cmf = source[0];
        let window = 256u32 << (cmf >> 4);
        let Some(count) = self.candidates(w, source, end)? else {
            return Ok(None);
        };
        let Some(tiles) = self.extents(w, count, end, window, limit)? else {
            return Ok(None);
        };
        w.segments.reserve(MAX_SEGMENTS * WORDS_PER_SEGMENT)?;
        let capacity = u32::try_from(MAX_SEGMENTS).map_err(failure)?;
        let token_capacity = u32::try_from((source.len() * 8).min(MAX_TOKENS)).map_err(failure)?;
        w.ranges.reserve(MAX_SEGMENTS * 2)?;
        self.stream
            .memset_zeros(w.ranges.write()?)
            .map_err(failure)?;
        if count != 0 {
            w.tokens.reserve(token_capacity as usize)?;
            w.placements.reserve(count as usize * 4)?;
            self.stream
                .memset_zeros(&mut w.placements.write()?.slice_mut(..count as usize * 4))
                .map_err(failure)?;
        }
        launch!(self,inflate_assemble_index,(1,1,1),1;
            w.source.read()?,&size,w.blocks.read()?,w.extents.read()?,w.counts.read()?,&count,&limit,
            w.segments.write()?,&capacity,w.placements.write()?,w.info.write()?);
        if count != 0 {
            launch!(self,inflate_place_segments,(count,1,1),WORKGROUP_SIZE;
                w.blocks.read()?,w.relative.read()?,w.placements.read()?,w.segments.write()?,w.info.read()?,w.relative_ranges.read()?,w.ranges.write()?);
            launch!(self,inflate_emit_tokens,(tiles.div_ceil(WORKGROUP_SIZE),1,1),WORKGROUP_SIZE;
                w.source.read()?,w.blocks.read()?,w.trees.read()?,w.tasks.read()?,w.selected.read()?,w.placements.read()?,
                &tiles,&token_capacity,w.tokens.write()?,w.info.write()?,&window);
        }
        w.groups.reserve(MAX_SEGMENTS * 4)?;
        let max_group = u32::try_from(MAX_BATCH_SEGMENTS).map_err(failure)?;
        launch!(self,inflate_schedule_groups,(1,1,1),1;
            w.segments.read()?,w.info.write()?,&compression_window,&max_group,w.groups.write()?);
        let info = self.stream.clone_dtoh(w.info.read()?).map_err(failure)?;
        if info[0] != 0 {
            return Ok(None);
        }
        let n = info[1] as usize;
        let decoded = info[2];
        let group_count = info[5] as usize;
        if n > MAX_SEGMENTS || decoded > limit || info[3] != window || group_count > n {
            return Err(GpuMatchError::Message("invalid CUDA index metadata".into()));
        }
        let words = if group_count == 0 {
            Vec::new()
        } else {
            self.stream
                .clone_dtoh(&w.groups.read()?.slice(..group_count * 4))
                .map_err(failure)?
        };
        let groups = validate_groups(&words, n, decoded, compression_window)?;
        Ok(Some(DeviceIndex {
            groups,
            decoded,
            window,
            adler: info[4],
            tokens: if info[6] <= token_capacity {
                info[6]
            } else {
                0
            },
        }))
    }
}

fn validate_groups(
    words: &[u32],
    segments: usize,
    decoded: u32,
    window: u32,
) -> Result<Vec<DeviceGroup>, GpuMatchError> {
    let window = core::num::NonZeroU32::new(window)
        .ok_or_else(|| GpuMatchError::Message("zero CUDA compression window".into()))?;
    let (records, remainder) = words.as_chunks::<4>();
    if !remainder.is_empty() || records.len() > segments || segments > MAX_SEGMENTS {
        return Err(GpuMatchError::Message(
            "invalid CUDA decode group count".into(),
        ));
    }
    let mut groups = Vec::with_capacity(records.len());
    let mut position = 0;
    let mut offset = 0;
    for g in records {
        let bounds = GroupBounds::new(g[1], g[2], g[3])?;
        let count = bounds.count;
        let window = u64::from(window.get());
        let target = (u64::from(position) / window + 1) * window;
        if g[0] as usize != offset
            || g[2] != position
            || g[3] > decoded
            || u64::from(g[3]) > target + MAX_SEGMENT as u64
        {
            return Err(GpuMatchError::Message("invalid CUDA decode group".into()));
        }
        groups.push(DeviceGroup { offset, bounds });
        offset = offset
            .checked_add(count as usize)
            .filter(|&n| n <= segments)
            .ok_or_else(|| {
                GpuMatchError::Message("CUDA group offset exceeds descriptor count".into())
            })?;
        position = g[3];
    }
    if offset != segments || position != decoded {
        return Err(GpuMatchError::Message(
            "CUDA decode groups do not cover member".into(),
        ));
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_groups_reject_invalid_geometry_before_launch() -> Result<(), GpuMatchError> {
        let records = [0, 1, 0, 16, 1, 1, 16, 32];
        let groups = validate_groups(&records, 2, 32, 16)?;
        assert_eq!(groups.len(), 2);
        assert!(validate_groups(&records, 2, 32, 0).is_err());
        assert!(validate_groups(&records[..7], 2, 32, 16).is_err());
        assert!(validate_groups(&records, 1, 32, 16).is_err());
        for invalid in [
            [0, 0, 0, 16],
            [1, 1, 0, 16],
            [0, 1, 1, 16],
            [0, 1, 0, 0],
            [0, 2, 0, 16],
            [0, 1, 0, u32::try_from(MAX_SEGMENT).map_err(failure)? + 1],
        ] {
            assert!(validate_groups(&invalid, 1, 16, 16).is_err());
        }
        assert!(validate_groups(&[], 0, 0, 16)?.is_empty());
        Ok(())
    }
}
