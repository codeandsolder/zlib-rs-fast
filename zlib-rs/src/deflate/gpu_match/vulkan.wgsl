
struct Params {
    input_len: u32,
    max_dist: u32,
    repeat_groups: u32,
    search_budget: u32,
}

@group(0) @binding(0) var<storage, read> input_words: array<u32>;
@group(0) @binding(1) var<storage, read> predecessors: array<u32>;
@group(0) @binding(2) var<storage, read_write> results: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn load_byte(index: u32) -> u32 {
    if aligned_input { return input_words[index] & 0xffu; }
    let word = input_words[index >> 2u];
    return (word >> ((index & 3u) * 8u)) & 0xffu;
}

fn load_u32(index: u32) -> u32 {
    if aligned_input { return input_words[index]; }
    let word_index = index >> 2u;
    let shift = (index & 3u) * 8u;
    let low = input_words[word_index] >> shift;
    if shift == 0u {
        return low;
    }
    return low | (input_words[word_index + 1u] << (32u - shift));
}

// Each 32-bit word carries two unsigned 16-bit backward distances.
// Zero terminates a chain; a nonzero distance can never denote the current byte.
fn predecessor_distance(position: u32) -> u32 {
    return (predecessors[position >> 1u] >> ((position & 1u) * 16u)) & 0xffffu;
}

// Return as soon as an unequal word identifies the first differing byte.
// No subsequent smaller-width loop needs to repeat that comparison.
fn common_length(position: u32, candidate: u32, max_len: u32, probe: u32) -> u32 {
    var length = 0u;
    if max_len >= 4u {
        let difference = probe ^ load_u32(candidate);
        if difference != 0u { return countTrailingZeros(difference) >> 3u; }
        length = 4u;
    }
    loop {
        if max_len - length < 16u { break; }
        var difference = load_u32(position + length) ^ load_u32(candidate + length);
        if difference != 0u { return length + (countTrailingZeros(difference) >> 3u); }
        difference = load_u32(position + length + 4u) ^ load_u32(candidate + length + 4u);
        if difference != 0u { return length + 4u + (countTrailingZeros(difference) >> 3u); }
        difference = load_u32(position + length + 8u) ^ load_u32(candidate + length + 8u);
        if difference != 0u { return length + 8u + (countTrailingZeros(difference) >> 3u); }
        difference = load_u32(position + length + 12u) ^ load_u32(candidate + length + 12u);
        if difference != 0u { return length + 12u + (countTrailingZeros(difference) >> 3u); }
        length += 16u;
    }
    loop {
        if max_len - length < 4u { break; }
        let difference = load_u32(position + length) ^ load_u32(candidate + length);
        if difference != 0u { return length + (countTrailingZeros(difference) >> 3u); }
        length += 4u;
    }
    loop {
        if length >= max_len || load_byte(position + length) != load_byte(candidate + length) { break; }
        length += 1u;
    }
    return length;
}

// A longer match must contain every triple in the known matching prefix.
// Intersect three chain bounds by choosing the farthest safe predecessor.
fn shifted_offset(candidate: u32, length: u32) -> u32 {
    let tail = length - 3u;
    let middle = tail / 2u;
    var offset = 0u;
    var distance = predecessor_distance(candidate);
    if distance == 0u { return 0u; }
    let tail_distance = predecessor_distance(candidate + tail);
    if tail_distance == 0u { return tail; }
    if tail_distance > distance {
        offset = tail;
        distance = tail_distance;
    }
    let middle_distance = predecessor_distance(candidate + middle);
    if middle_distance == 0u || middle_distance > distance { return middle; }
    return offset;
}

// The entire group shares one nearest-distance candidate. Collectively
// compare the union of the 128 overlapping maximum-length matches.
// This is an exact shortcut: lanes with different predecessors still search.
var<workgroup> repeat_distance: u32;
var<workgroup> repeat_equal: atomic<u32>;

fn cooperative_distance(base: u32, lane: u32) -> u32 {
    // 128 starts with 258 bytes of lookahead span 385 bytes; round
    // to complete words so each participating lane performs one load.
    let span = cooperative_span;
    if params.repeat_groups == 0u || params.input_len - base < span {
        return 0u;
    }
    if lane == 0u {
        let first = predecessor_distance(base);
        let last = predecessor_distance(base + group_size - 1u);
        var selected = 0u;
        if first != 0u && first == last && first <= base && first < params.max_dist {
            selected = first;
        }
        repeat_distance = selected;
        atomicStore(&repeat_equal, 1u);
    }
    let distance = workgroupUniformLoad(&repeat_distance);
    if distance == 0u { return 0u; }
    if lane < span / 4u {
        let offset = base + lane * 4u;
        if load_u32(offset) != load_u32(offset - distance) {
            atomicStore(&repeat_equal, 0u);
        }
    }
    workgroupBarrier();
    if atomicLoad(&repeat_equal) == 0u { return 0u; }
    return distance;
}

@compute @workgroup_size(group_size)
fn search(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    // Flatten rows of workgroups. Guard padded groups before multiplying so
    // position arithmetic is valid even at the u32 input-length boundary.
    let group_index = group.y * grid.x + group.x;
    if group_index > (params.input_len - 1u) / group_size { return; }
    let base = group_index * group_size;
    let shared_distance = cooperative_distance(base, lane);
    let position = base + lane;
    if position >= params.input_len { return; }
    if shared_distance != 0u && predecessor_distance(position) == shared_distance {
        results[position] = (shared_distance << 16u) | max_match;
        return;
    }
    if params.input_len - position < 3u {
        results[position] = 0u;
        return;
    }

    var minimum_start = 0u;
    if position >= params.max_dist {
        // zlib's matcher uses cur_match > strstart - max_dist, not >=.
        minimum_start = position - params.max_dist + 1u;
    }

    var cursor = position;
    var chain_offset = 0u;
    var distance = predecessor_distance(cursor);
    let max_len = min(max_match, params.input_len - position);
    var probe = 0u;
    if max_len >= 4u { probe = load_u32(position); }

    var best_len = 0u;
    var best_distance = 0u;
    var best_probe = probe;
    var visited = 0u;

    // Walk newest to oldest, shifting to a more selective interior triple
    // when a longer prefix proves that the skipped candidates cannot improve it.
    loop {
        if best_len == max_len || distance == 0u || visited >= params.search_budget {
            break;
        }
        if distance > cursor { break; }
        let candidate = cursor - distance;
        if candidate < minimum_start { break; }
        cursor = candidate;
        distance = predecessor_distance(cursor + chain_offset);
        visited += 1u;

        if best_len >= 3u {
            if aligned_input {
                if best_probe != load_u32(candidate + best_len - 3u) { continue; }
            } else if load_byte(position + best_len) != load_byte(candidate + best_len) {
                continue;
            }
        }

        let length = common_length(position, candidate, max_len, probe);

        // Equal lengths keep the nearest match because predecessors are descending.
        if length >= 3u && length > best_len {
            best_len = length;
            best_distance = position - candidate;
            if best_len < max_len {
                if best_len > 3u {
                    chain_offset = shifted_offset(candidate, best_len);
                    distance = predecessor_distance(candidate + chain_offset);
                }
                // The triple spanning the first mismatching byte must also
                // occur in any longer match. Its query-side predecessor is
                // another safe bound, but only when older than the candidate.
                if distance != 0u {
                    let extension_offset = best_len - 2u;
                    let extension_distance = predecessor_distance(position + extension_offset);
                    if extension_distance == 0u {
                        distance = 0u;
                    } else if extension_distance > best_distance + distance {
                        chain_offset = extension_offset;
                        distance = extension_distance - best_distance;
                    }
                }
            }
            // A three-byte best match uses the existing first-word probe.
            // Complete matches never read a following byte.
            if aligned_input && best_len > 3u && best_len < max_len {
                best_probe = load_u32(position + best_len - 3u);
            }
        }
    }

    results[position] = (best_distance << 16u) | best_len;
}
