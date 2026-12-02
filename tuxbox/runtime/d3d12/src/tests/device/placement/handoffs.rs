use super::boundaries;

#[test]
fn raw_and_image_writes_reach_the_next_user_and_preserve_the_last_raw_write() {
    #[derive(Clone, Copy)]
    enum Transfer {
        Gather,
        Scatter,
    }
    use Transfer::{Gather, Scatter};
    let phases: &[(&[Transfer], &[Transfer])] =
        &[(&[], &[]), (&[Gather], &[Scatter]), (&[], &[]), (&[Gather], &[]), (&[], &[])];
    let schedule: Vec<_> = boundaries(phases.iter().copied()).collect();
    let (mut backing, mut image) = (17, 0);
    for index in 0..=phases.len() {
        for (_, copy) in schedule.iter().filter(|(at, _)| *at == index) {
            match copy {
                Gather => image = backing,
                Scatter => backing = image,
            }
        }
        match index {
            0 => backing = 31,
            1 => {
                assert_eq!(image, 31);
                image = 43;
            }
            2 => {
                assert_eq!(backing, 43);
                backing = 59;
            }
            3 => assert_eq!(image, 59),
            4 => backing = 73,
            _ => {}
        }
    }
    assert_eq!(backing, 73);
}
