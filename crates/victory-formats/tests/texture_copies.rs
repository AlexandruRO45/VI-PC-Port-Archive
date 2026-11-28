use victory_formats::texture::{Dimension, Error, Swizzle, Texture, TextureDesc};

fn check_bytes(actual: &[u8], expected: &[u8], buffer: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(got, want, "{buffer} byte {i}");
    }
}

/// Compare each copy direction with byte positions from the texture's documented
/// swizzle. Different padding bytes make a stray copy visible in either direction.
fn check_copy(
    desc: TextureDesc,
    slice: u32,
    [width, height, depth, bytes]: [usize; 4],
    [row_pitch, depth_pitch]: [usize; 2],
    tiled_bytes: usize,
    tiled_at: impl Fn(usize, usize, usize) -> usize,
) {
    let texture = Texture::new(&desc).unwrap();
    assert_eq!(texture.size, tiled_bytes as u64);
    let layout = &texture.planes[0].layout;
    let linear_bytes = (depth - 1) * depth_pitch + (height - 1) * row_pitch + width * bytes;
    let mut linear = vec![0xfd; linear_bytes];
    let mut tiled = vec![0xfe; tiled_bytes];
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let at = tiled_at(x, y, z);
                let row = z * depth_pitch + y * row_pitch + x * bytes;
                for b in 0..bytes {
                    let byte = ((((z * height + y) * width + x) * bytes + b) % 251) as u8;
                    linear[row + b] = byte;
                    tiled[at + b] = byte;
                }
            }
        }
    }

    let mut tiled_out = vec![0xfe; tiled_bytes];
    let mut linear_out = vec![0xfd; linear_bytes];
    for (t, l) in [(tiled_bytes - 1, linear_bytes), (tiled_bytes, linear_bytes - 1)] {
        assert_eq!(
            layout.tile(&mut tiled_out[..t], 0, slice, &linear[..l], row_pitch, depth_pitch),
            Err(Error::TooSmall)
        );
        assert!(tiled_out.iter().all(|&b| b == 0xfe));
        assert_eq!(
            layout.detile(&tiled[..t], 0, slice, &mut linear_out[..l], row_pitch, depth_pitch),
            Err(Error::TooSmall)
        );
        assert!(linear_out.iter().all(|&b| b == 0xfd));
    }
    layout.tile(&mut tiled_out, 0, slice, &linear, row_pitch, depth_pitch).unwrap();
    check_bytes(&tiled_out, &tiled, "tiled");
    layout.detile(&tiled, 0, slice, &mut linear_out, row_pitch, depth_pitch).unwrap();
    check_bytes(&linear_out, &linear, "linear");
}

#[test]
fn bc7_copy_preserves_other_mips_array_slices_and_partial_tiles() {
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 19,
        height: 17,
        depth_or_array: 2,
        mips: 2,
        format: 98, // BC7_UNORM
        samples: 1,
        swizzle: Swizzle::SW_256B_D,
    };
    // A 4x4 microtile of 16-byte BC7 blocks interleaves the low x and y bits.
    let slots = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];
    // Each slice stores mip 1 (one tile) before mip 0 (four tiles). Copy mip 0
    // of slice 1. The right and bottom tiles are only one block wide or high.
    check_copy(desc, 1, [5, 5, 1, 16], [87, 0], 2560, |x, y, _| {
        1536 + 256 * (2 * (y / 4) + x / 4) + 16 * slots[y % 4][x % 4]
    });
}

#[test]
fn volume_copy_preserves_row_and_depth_padding_across_a_4k_slab() {
    let desc = TextureDesc {
        dimension: Dimension::Tex3d,
        width: 3,
        height: 2,
        depth_or_array: 9,
        mips: 1,
        format: 28, // R8G8B8A8_UNORM
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };
    // For four-byte elements the thick block is 8x16x8. Its first x bits go
    // to address bits 2 and 6, y0 to bit 3, z0..2 to bits 4, 7 and 10.
    // The ninth slice starts a fresh block instead of wrapping to slice zero.
    let x_offsets = [0, 4, 64];
    let y_offsets = [0, 8];
    let z_offsets = [0, 16, 128, 144, 1024, 1040, 1152, 1168, 4096];
    check_copy(desc, 0, [3, 2, 9, 4], [17, 43], 8192, |x, y, z| {
        x_offsets[x] + y_offsets[y] + z_offsets[z]
    });
}
