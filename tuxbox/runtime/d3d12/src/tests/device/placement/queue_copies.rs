use super::*;

#[test]
fn copy_both_directions_keeps_packed_mips_and_cpu_padding() {
    let mut tiled = [0xa5; 32];
    let mut linear = [0xef; 25];
    tiled[10..14].copy_from_slice(b"abcd");
    tiled[18..22].copy_from_slice(b"wxyz");
    let mut copies = Vec::new();
    runs(
        10..32,
        5..25,
        |visit| {
            visit(8..10, 0..2)?;
            visit(10..12, 2..4)?;
            visit(0..4, 8..12)
        },
        |run| copies.push(run),
    )
    .map_err(|e| e.code().0)
    .unwrap();
    assert_eq!(copies, [Run { tiled: 18, linear: 5, bytes: 4 }, Run { tiled: 10, linear: 13, bytes: 4 },]);
    for r in &copies {
        let [t, l, n] = [r.tiled, r.linear, r.bytes].map(|v| usize::try_from(v).unwrap());
        linear[l..l + n].copy_from_slice(&tiled[t..t + n]);
    }
    assert_eq!(&linear[5..9], b"wxyz");
    assert_eq!(&linear[13..17], b"abcd");
    assert_eq!(linear[9..13], [0xef; 4]);
    linear[5..9].copy_from_slice(b"1234");
    let mut expected = tiled;
    expected[18..22].copy_from_slice(b"1234");
    for r in copies {
        let [t, l, n] = [r.tiled, r.linear, r.bytes].map(|v| usize::try_from(v).unwrap());
        tiled[t..t + n].copy_from_slice(&linear[l..l + n]);
    }
    assert_eq!(tiled, expected);
}

#[test]
fn adjacent_mips_have_separate_aligned_footprints() {
    let first = next_footprint(0, 780).unwrap();
    let second = next_footprint(first.end, 8).unwrap();
    assert_eq!(first, 0..780);
    assert_eq!(second, 1024..1032);
    let mut copies = Vec::new();
    let result = runs(64..80, second, |visit| visit(0..12, 0..12), |run| copies.push(run));
    assert_eq!(result.unwrap_err().code(), E_INVALIDARG);
    assert!(copies.is_empty());
}
