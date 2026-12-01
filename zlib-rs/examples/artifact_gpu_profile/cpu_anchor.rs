//! CPU sparse cross-reference matching, with greedy exact extension.
//! Same hash and candidate density as CUDA, but skips already matched runs.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn word(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn fingerprint(p: &[u8]) -> u32 {
    let h = word(p).wrapping_mul(0x9e3779b1);
    let h = (h ^ word(&p[4..])).wrapping_mul(0x85ebca6b);
    let h = (h ^ word(&p[8..])).wrapping_mul(0xc2b2ae35);
    let h = (h ^ word(&p[12..])).wrapping_mul(0x27d4eb2d);
    h ^ (h >> 16)
}

pub(super) fn delta(base: &[u8], target: &[u8], bits: u32) -> Result<(Vec<u8>, usize)> {
    let slots = base
        .len()
        .div_ceil(1usize << bits)
        .max(1)
        .next_power_of_two()
        * 2;
    let mask = slots - 1;
    let sample_mask = (1u32 << bits) - 1;
    let mut table = vec![0u64; slots];
    for (pos, window) in base.windows(16).enumerate() {
        let hash = fingerprint(window);
        if hash & sample_mask != 0 {
            continue;
        }
        let entry = (u64::from(hash) << 32) | u64::from(u32::try_from(pos + 1)?);
        let mut duplicates = 0;
        for probe in 0..8 {
            let slot = &mut table[((hash >> bits) as usize + probe) & mask];
            if *slot == 0 {
                *slot = entry;
                break;
            }
            if (*slot >> 32) as u32 == hash {
                let offset = (*slot as u32 - 1) as usize;
                if base.get(offset..offset + 16) == Some(window) {
                    duplicates += 1;
                    if duplicates == 2 {
                        break;
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut pos = 0;
    let mut literal = 0;
    let mut copied = 0;
    while let Some(window) = target.get(pos..pos + 16) {
        let mut best = 0;
        let mut from = 0;
        if base.get(pos..pos + 16) == Some(window) {
            best = super::experiment::common_prefix(&base[pos..], &target[pos..]);
            from = pos;
        }
        // Aligned long matches need no index lookups.
        if best < 64 {
            let hash = fingerprint(window);
            if hash & sample_mask == 0 {
                for probe in 0..8 {
                    let entry = table[((hash >> bits) as usize + probe) & mask];
                    if entry == 0 {
                        break;
                    }
                    if (entry >> 32) as u32 != hash {
                        continue;
                    }
                    let offset = (entry as u32 - 1) as usize;
                    if base.get(offset..offset + 16) != Some(window) {
                        continue;
                    }
                    let n = super::experiment::common_prefix(&base[offset..], &target[pos..]);
                    if n > best {
                        best = n;
                        from = offset;
                    }
                }
            }
        }
        if best < 32 {
            pos += 1;
            continue;
        }
        while pos > literal && from > 0 && base[from - 1] == target[pos - 1] {
            pos -= 1;
            from -= 1;
            best += 1;
        }
        super::experiment::emit_add(&mut out, &target[literal..pos])?;
        super::experiment::emit_copy(&mut out, from, best)?;
        copied += best;
        pos += best;
        literal = pos;
    }
    super::experiment::emit_add(&mut out, &target[literal..])?;
    Ok((out, copied))
}
