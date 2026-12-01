#![forbid(unsafe_code)]

use super::{ensure_input, InputStatus};
use crate::deflate::hash_calc::StandardHashCalc;
use crate::{
    deflate::{
        drain_pending_output, BlockState, BlockType, Compressor, DrainOutcome, State,
        StaticTreeDesc, MIN_LOOKAHEAD, STD_MAX_MATCH, STD_MIN_MATCH, WANT_MIN_MATCH,
    },
    DeflateFlush,
};

const PENDING_WORD_BYTES: usize = State::BIT_BUF_SIZE.div_ceil(8) as usize;

pub fn deflate_quick(stream: &mut Compressor, flush: DeflateFlush) -> BlockState {
    let last = flush == DeflateFlush::Finish;

    // A finishing call must move any open non-final block out of the way and explicitly open the
    // final static block, even when there is no input left to encode.
    if last && stream.state.block_open != 2 {
        if let Some(blocked) = end_block(stream, false) {
            return blocked;
        }
        start_block(stream.state, true);
    }

    loop {
        if pending_needs_drain(stream.state)
            && drain_pending_output(stream.state, stream.output) == DrainOutcome::OutputFull
        {
            return if last
                && stream.input.avail_in == 0
                && stream.state.bit_writer.bits_valid == 0
                && stream.state.block_open == 0
            {
                BlockState::FinishStarted
            } else {
                BlockState::NeedMore
            };
        }

        match ensure_input(stream, MIN_LOOKAHEAD, flush) {
            InputStatus::Ready => {}
            InputStatus::NeedMore => return BlockState::NeedMore,
            InputStatus::Exhausted => break,
        }

        // Do not emit an empty non-final block. A final empty block, when needed, was opened above.
        if stream.state.block_open == 0 {
            start_block(stream.state, last);
        }

        if stream.state.lookahead >= MIN_LOOKAHEAD {
            // A token consumes at most STD_MAX_MATCH input bytes and emits at
            // most one bit-buffer word. Reserve only tokens for which both
            // full lookahead and the original pending-drain threshold hold.
            let input_quota = (stream.state.lookahead - MIN_LOOKAHEAD) / STD_MAX_MATCH + 1;
            let pending_quota = stream
                .state
                .bit_writer
                .pending
                .remaining()
                .saturating_sub(1)
                / PENDING_WORD_BYTES;
            // Opening a block can consume pending capacity. As before, its
            // first token is emitted before the next outer drain check.
            for _ in 0..input_quota.min(pending_quota).max(1) {
                emit_next::<true>(stream.state);
            }
        } else {
            emit_next::<false>(stream.state);
        }
    }

    stream.state.insert = Ord::min(stream.state.strstart, STD_MIN_MATCH - 1);

    if let Some(blocked) = end_block(stream, last) {
        return blocked;
    }

    if last {
        BlockState::FinishDone
    } else {
        BlockState::BlockDone
    }
}

#[inline]
fn start_block(state: &mut State<'_>, last: bool) {
    state.bit_writer.emit_tree(BlockType::StaticTrees, last);
    state.block_open = 1 + u8::from(last);
    // DEFLATE window positions fit in isize; retain the existing signed conversion.
    state.block_start = state.strstart.cast_signed();
}

fn end_block(stream: &mut Compressor<'_, '_, '_>, last: bool) -> Option<BlockState> {
    if stream.state.block_open == 0 {
        return None;
    }

    {
        let state = &mut *stream.state;
        state
            .bit_writer
            .emit_end_block_and_align(StaticTreeDesc::L.static_tree, last);
        state.block_open = 0;
        state.block_start = state.strstart.cast_signed();
    }

    (drain_pending_output(stream.state, stream.output) == DrainOutcome::OutputFull).then_some(
        if last {
            BlockState::FinishStarted
        } else {
            BlockState::NeedMore
        },
    )
}

#[inline]
const fn pending_needs_drain(state: &State<'_>) -> bool {
    state.bit_writer.pending.remaining() <= PENDING_WORD_BYTES
}

fn emit_next<const FULL: bool>(state: &mut State<'_>) {
    if FULL || state.lookahead >= WANT_MIN_MATCH {
        let current = &state.window.filled()[state.strstart..];
        // Full-lookahead runs can use one eight-byte probe for both hashing
        // its low four bytes and comparing the common short matches. The
        // terminal path still reads only the four bytes guaranteed available.
        let probe = if FULL {
            u64::from_le_bytes(current.as_chunks::<8>().0[0])
        } else {
            u64::from(StandardHashCalc::first_four_bytes(current))
        };
        let [a, b, c, d, ..] = probe.to_le_bytes();
        let str_val = u32::from_le_bytes([a, b, c, d]);
        let hash_head = StandardHashCalc::insert_head_value(state, state.strstart, str_val);

        if let Some(distance) = state.recent_hash_distance(hash_head) {
            let current = &state.window.filled()[state.strstart..];
            let match_start = &state.window.filled()[usize::from(hash_head)..];
            // A validated backward distance starts before the current position,
            // so its eight-byte probe also fits in the initialized window.
            let past_probe = if FULL {
                u64::from_le_bytes(match_start.as_chunks::<8>().0[0])
            } else {
                u64::from(StandardHashCalc::first_four_bytes(match_start))
            };
            let different = probe ^ past_probe;
            if different & u64::from(u32::MAX) == 0 {
                let max_len = if FULL {
                    STD_MAX_MATCH
                } else {
                    state.lookahead.min(STD_MAX_MATCH)
                };
                let match_len = if FULL {
                    if different != 0 {
                        different.trailing_zeros() as usize / 8
                    } else {
                        8 + crate::deflate::match_compare::common_prefix_len(
                            &current[8..max_len],
                            &match_start[8..max_len],
                        )
                    }
                } else {
                    WANT_MIN_MATCH
                        + crate::deflate::match_compare::common_prefix_len(
                            &current[WANT_MIN_MATCH..max_len],
                            &match_start[WANT_MIN_MATCH..max_len],
                        )
                };

                if match_len >= WANT_MIN_MATCH {
                    // The static writer accepts a host-width length code.
                    // The matched span already bounds this to 0..=255.
                    state
                        .bit_writer
                        .emit_dist_static(match_len - STD_MIN_MATCH, distance);
                    state.lookahead -= match_len;
                    state.strstart += match_len;
                    return;
                }
            }
        }

        state
            .bit_writer
            .emit_lit(StaticTreeDesc::L.static_tree, str_val.to_le_bytes()[0]);
    } else {
        let literal = state.window.filled()[state.strstart];
        state
            .bit_writer
            .emit_lit(StaticTreeDesc::L.static_tree, literal);
    }

    state.strstart += 1;
    state.lookahead -= 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_four_bytes_is_little_endian() {
        assert_eq!(
            StandardHashCalc::first_four_bytes(&[1, 2, 3, 4, 5]),
            0x0403_0201
        );
    }

    #[test]
    fn quick_probe_preserves_match_length_and_terminal_bounds() -> Result<(), crate::ReturnCode> {
        use crate::deflate::{end, reset, set_dictionary, DeflateConfig, DeflateStream};

        let mut stream = DeflateStream::new(DeflateConfig::new(1))?;
        // Include all first mismatches across the complete match limit,
        // then exercise the short terminal path without padded lookahead.
        for lookahead in [1, 2, 3, 4, 5, 6, 7, 8, MIN_LOOKAHEAD] {
            let limit = lookahead.min(STD_MAX_MATCH);
            for mismatch in 0..=limit {
                assert_eq!(reset(&mut stream), crate::ReturnCode::Ok);
                let start = MIN_LOOKAHEAD;
                let mut bytes = [b'a'; 2 * MIN_LOOKAHEAD];
                if mismatch < limit {
                    bytes[start + mismatch] = b'b';
                }
                assert_eq!(
                    set_dictionary(&mut stream, &bytes[..start + lookahead]),
                    crate::ReturnCode::Ok
                );
                let state = &mut stream.state;
                state.strstart = start;
                state.lookahead = lookahead;
                if lookahead >= WANT_MIN_MATCH {
                    let probe = StandardHashCalc::first_four_bytes(&bytes[start..]);
                    let hash = StandardHashCalc::update_hash(0, probe) as usize;
                    // Make history index zero the candidate independent of
                    // the dictionary insertion sequence.
                    state.head.as_mut_slice()[hash] = 0;
                }
                if lookahead >= MIN_LOOKAHEAD {
                    emit_next::<true>(state);
                } else {
                    emit_next::<false>(state);
                }
                let consumed = if mismatch >= WANT_MIN_MATCH {
                    mismatch
                } else {
                    1
                };
                assert_eq!(state.strstart, start + consumed);
                assert_eq!(state.lookahead, lookahead - consumed);
            }
        }
        assert!(end(&mut stream).is_ok());
        Ok(())
    }

    #[test]
    fn hash_distance_checks_sentinels_underflow_and_window_boundary(
    ) -> Result<(), crate::ReturnCode> {
        use crate::deflate::{end, DeflateConfig, DeflateStream};

        let mut stream = DeflateStream::new(DeflateConfig::new(1))?;
        let state = &mut stream.state;
        let limit = state.max_dist();
        assert!(u16::try_from(limit).is_ok());

        state.strstart = 42;
        assert_eq!(state.recent_hash_distance(42), None); // zero distance
        assert_eq!(state.recent_hash_distance(43), None); // future head
        assert_eq!(state.recent_hash_distance(41), Some(1));
        assert_eq!(state.recent_hash_distance(0), Some(42)); // quick path allows history index 0

        state.strstart = limit + 1;
        assert_eq!(state.recent_hash_distance(1), u16::try_from(limit).ok());
        assert_eq!(state.recent_hash_distance(0), None);

        // A caller that eventually supports larger windows must not truncate a
        // valid usize distance into an incorrect u16 encoded backreference.
        let original_w_size = state.w_size;
        state.w_size = usize::from(u16::MAX) + crate::deflate::MIN_LOOKAHEAD + 1;
        state.strstart = usize::from(u16::MAX) + 2;
        assert_eq!(state.recent_hash_distance(1), None);

        state.w_size = original_w_size;
        state.strstart = 0;
        assert!(end(&mut stream).is_ok());
        Ok(())
    }
}
