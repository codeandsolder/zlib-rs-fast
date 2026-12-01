//! Public checksum contracts, runnable with or without the library's `std`
//! feature, including on cross-architecture runners.

use zlib_rs::{adler32::adler32, crc32::crc32};

// Include the two- and three-stream hardware CRC batch boundaries, the
// portable SIMD Adler reduction limit and the x86 wide-dispatch boundary.
const LENGTHS: [usize; 30] = [
    0, 1, 7, 8, 15, 16, 63, 64, 65, 1023, 1024, 1025, 5551, 5552, 5553, 12_799, 12_800, 12_801,
    19_199, 19_200, 19_201, 63_839, 63_840, 63_841, 63_848, 95_759, 95_760, 95_761, 95_768,
    191_537,
];

fn reference_adler(start: u32, bytes: &[u8]) -> u32 {
    let mut a = start & 0xffff;
    let mut b = start >> 16;
    for &byte in bytes {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

#[test]
fn checksums_preserve_seed_alignment_and_fragmentation() {
    let input: Vec<u8> = (0..LENGTHS[LENGTHS.len() - 1] + 8)
        .map(|index| index.wrapping_mul(173).to_le_bytes()[0] ^ (index >> 8).to_le_bytes()[0])
        .collect();
    for offset in 0..8 {
        for length in LENGTHS {
            let bytes = &input[offset..offset + length];
            for seed in [0, 1, 0x1234_5678, u32::MAX] {
                let mut reference = crc32fast::Hasher::new_with_initial(seed);
                reference.update(bytes);
                let expected_crc = reference.finalize();
                let expected_adler = reference_adler(seed, bytes);
                assert_eq!(crc32(seed, bytes), expected_crc);
                assert_eq!(adler32(seed, bytes), expected_adler);
                let split = bytes.len() / 3;
                let (prefix, suffix) = bytes.split_at(split);
                assert_eq!(crc32(crc32(seed, prefix), suffix), expected_crc);
                assert_eq!(adler32(adler32(seed, prefix), suffix), expected_adler);
            }
        }
    }
}
