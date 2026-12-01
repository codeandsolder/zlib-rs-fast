//! Compact experimental delta representation. Lengths and reference offsets
//! are variable integers; entropy coding sees separate control/literal streams.
//! Equal-displacement copies may span short changed gaps with sparse XOR patches.
use super::experiment::{number, take};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
struct Op {
    at: usize,
    len: usize,
    from: Option<usize>,
}
fn put(out: &mut Vec<u8>, mut value: u64) {
    while value >= 128 {
        out.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    out.push(value as u8);
}
fn get(input: &mut &[u8]) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = take(input, 1)?[0];
        let digit = u64::from(byte & 127);
        if shift == 63 && digit > 1 {
            return Err("varint overflow".into());
        }
        value |= digit << shift;
        if byte & 128 == 0 {
            return Ok(value);
        }
    }
    Err("unterminated varint".into())
}
fn size(input: &mut &[u8]) -> Result<usize> {
    Ok(usize::try_from(get(input)?)?)
}
fn zigzag(value: i64) -> u64 {
    ((value as u64) << 1) ^ ((value >> 63) as u64)
}
fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}
fn displacement(from: usize, at: usize) -> Result<i64> {
    Ok(i64::try_from(from)? - i64::try_from(at)?)
}
fn put_header(out: &mut Vec<u8>, len: usize, kind: u64) -> Result<()> {
    put(
        out,
        u64::try_from(len)?
            .checked_mul(4)
            .ok_or("length overflow")?
            | kind,
    );
    Ok(())
}
fn put_offset(out: &mut Vec<u8>, from: usize, at: usize, previous: &mut i64) -> Result<()> {
    let next = displacement(from, at)?;
    put(
        out,
        zigzag(
            next.checked_sub(*previous)
                .ok_or("offset difference overflow")?,
        ),
    );
    *previous = next;
    Ok(())
}

pub(super) fn pack(
    base: &[u8],
    target: &[u8],
    mut old: &[u8],
    patch_gap: usize,
) -> Result<Vec<u8>> {
    let mut ops = Vec::new();
    let mut at = 0usize;
    while !old.is_empty() {
        let tag = take(&mut old, 1)?[0];
        let from = match tag {
            0 => None,
            1 => Some(number(&mut old)?),
            _ => return Err("bad delta tag".into()),
        };
        let len = number(&mut old)?;
        if len > target.len() - at {
            return Err("delta extent".into());
        }
        if let Some(from) = from {
            base.get(from..from.checked_add(len).ok_or("copy overflow")?)
                .ok_or("copy extent")?;
        } else {
            take(&mut old, len)?;
        }
        if len != 0 {
            ops.push(Op { at, len, from });
        }
        at += len;
    }
    if at != target.len() {
        return Err("delta length".into());
    }
    let mut controls = Vec::new();
    let mut literals = Vec::new();
    let mut previous = 0i64;
    let mut i = 0;
    while let Some(&op) = ops.get(i) {
        let Some(from) = op.from else {
            put_header(&mut controls, op.len, 0)?;
            literals.extend_from_slice(&target[op.at..op.at + op.len]);
            i += 1;
            continue;
        };
        let mut end = i + 1;
        let mut gaps = Vec::new();
        let delta = displacement(from, op.at)?;
        // Join only when both adjacent references prove the same displacement.
        while patch_gap != 0 {
            let Some(gap) = ops.get(end) else {
                break;
            };
            let Some(next) = ops.get(end + 1) else {
                break;
            };
            let Some(next_from) = next.from else {
                break;
            };
            if gap.from.is_some()
                || gap.len > patch_gap
                || displacement(next_from, next.at)? != delta
            {
                break;
            }
            gaps.push(*gap);
            end += 2;
        }
        let last = ops[end - 1];
        let len = last.at + last.len - op.at;
        if gaps.is_empty() {
            put_header(&mut controls, len, 1)?;
            put_offset(&mut controls, from, op.at, &mut previous)?;
        } else {
            put_header(&mut controls, len, 2)?;
            put_offset(&mut controls, from, op.at, &mut previous)?;
            put(&mut controls, u64::try_from(gaps.len())?);
            let mut last_end = op.at;
            for gap in gaps {
                put(&mut controls, u64::try_from(gap.at - last_end)?);
                put(&mut controls, u64::try_from(gap.len)?);
                let start = from + gap.at - op.at;
                let old = base
                    .get(start..start + gap.len)
                    .ok_or("patch source extent")?;
                literals.extend(
                    old.iter()
                        .zip(&target[gap.at..gap.at + gap.len])
                        .map(|(a, b)| a ^ b),
                );
                last_end = gap.at + gap.len;
            }
        }
        i = end;
    }
    let mut out = Vec::new();
    put(&mut out, u64::try_from(controls.len())?);
    out.extend(controls);
    out.extend(literals);
    Ok(out)
}

pub(super) fn restore(base: &[u8], mut payload: &[u8], expected: usize) -> Result<Vec<u8>> {
    let count = size(&mut payload)?;
    let mut controls = take(&mut payload, count)?;
    let mut out = Vec::with_capacity(expected);
    let mut previous = 0i64;
    while !controls.is_empty() {
        let header = get(&mut controls)?;
        let len = usize::try_from(header >> 2)?;
        let kind = header & 3;
        let at = out.len();
        if len == 0 || len > expected - at {
            return Err("compact output extent".into());
        }
        if kind == 0 {
            out.extend_from_slice(take(&mut payload, len)?);
            continue;
        }
        if kind > 2 {
            return Err("compact tag".into());
        }
        previous = previous
            .checked_add(unzigzag(get(&mut controls)?))
            .ok_or("compact displacement overflow")?;
        let from = usize::try_from(
            i64::try_from(at)?
                .checked_add(previous)
                .ok_or("compact offset overflow")?,
        )?;
        out.extend_from_slice(
            base.get(from..from.checked_add(len).ok_or("compact copy overflow")?)
                .ok_or("compact copy extent")?,
        );
        if kind == 2 {
            let patches = size(&mut controls)?;
            if patches > len {
                return Err("compact patch count".into());
            }
            let mut end = 0usize;
            for _ in 0..patches {
                let gap = size(&mut controls)?;
                let n = size(&mut controls)?;
                let start = end.checked_add(gap).ok_or("compact patch gap overflow")?;
                end = start.checked_add(n).ok_or("compact patch overflow")?;
                if n == 0 || end > len {
                    return Err("compact patch extent".into());
                }
                for (byte, xor) in out[at + start..at + end]
                    .iter_mut()
                    .zip(take(&mut payload, n)?)
                {
                    *byte ^= xor;
                }
            }
        }
    }
    if out.len() != expected || !payload.is_empty() {
        return Err("compact stream length".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::experiment::{emit_add, emit_copy};
    use super::*;

    #[test]
    fn shifted_copy_and_sparse_patch_round_trip() -> Result<()> {
        let base: Vec<u8> = (0..200).collect();
        let mut target = base[12..180].to_vec();
        target[64..67].copy_from_slice(&[200, 201, 202]);
        let mut old = Vec::new();
        emit_copy(&mut old, 12, 64)?;
        emit_add(&mut old, &target[64..67])?;
        emit_copy(&mut old, 79, target.len() - 67)?;
        for gap in [0, 256] {
            let encoded = pack(&base, &target, &old, gap)?;
            assert_eq!(restore(&base, &encoded, target.len())?, target);
            for end in 0..encoded.len() {
                assert!(restore(&base, &encoded[..end], target.len()).is_err());
            }
            assert!(restore(&base, &encoded, target.len() - 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn variable_integer_bounds() -> Result<()> {
        for value in [0, 127, 128, 16384, u64::MAX] {
            let mut bytes = Vec::new();
            put(&mut bytes, value);
            let mut input = bytes.as_slice();
            assert_eq!(get(&mut input)?, value);
            assert!(input.is_empty());
        }
        assert!(get(&mut [0xff; 10].as_slice()).is_err());
        assert!(get(&mut [0x80].as_slice()).is_err());
        for v in [i64::MIN, -1, 0, 1, i64::MAX] {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
        Ok(())
    }
}
