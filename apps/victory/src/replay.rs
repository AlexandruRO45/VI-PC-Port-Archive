//! `victory replay`: a captured frame run again (docs/replay.md).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use victory_hle::replay::play::{self, Options};

use crate::i18n::text;

#[derive(Clone, Copy, ValueEnum)]
enum Timing {
    #[value(help = text("cli.replay.timing.lists"))]
    Lists,
    #[value(help = text("cli.replay.timing.detailed"))]
    Detailed,
}

#[derive(Clone, Copy, ValueEnum)]
enum Buffers {
    AsRecorded,
    #[value(help = text("cli.replay.buffers.vram"))]
    Vram,
    #[value(help = text("cli.replay.buffers.sysmem"))]
    Sysmem,
}

#[derive(Args)]
pub(crate) struct Replay {
    #[arg(help = text("cli.replay.arg.folder"))]
    folder: PathBuf,
    #[arg(long, default_value_t = 5, help = text("cli.replay.arg.loops"))]
    loops: u32,
    #[arg(long, help = text("cli.replay.arg.no_restore"))]
    no_restore: bool,
    #[arg(long, value_enum, default_value_t = Timing::Lists, help = text("cli.replay.arg.timing"))]
    timing: Timing,
    #[arg(long, default_value_t = 20, help = text("cli.replay.arg.top"))]
    top: usize,
    #[arg(long, help = text("cli.replay.arg.image"))]
    image: Option<PathBuf>,
    #[arg(long, help = text("cli.replay.arg.compare"))]
    compare: bool,
    #[arg(long, help = text("cli.replay.arg.no_barriers"))]
    no_barriers: bool,
    #[arg(long, help = text("cli.replay.arg.merge_barriers"))]
    merge_barriers: bool,
    #[arg(long, help = text("cli.replay.arg.skip_clamps"))]
    skip_clamps: bool,
    #[arg(long, num_args = 0..=1, default_missing_value = "1", default_value_t = 0, help = text("cli.replay.arg.batch_clamps"))]
    batch_clamps: u32,
    #[arg(long, help = text("cli.replay.arg.skip_hash_passes"))]
    skip_hash_passes: bool,
    #[arg(long, value_enum, default_value_t = Buffers::AsRecorded, help = text("cli.replay.arg.buffers"))]
    buffers: Buffers,
    #[arg(long, help = text("cli.replay.arg.only_buffers"))]
    only_buffers: Vec<String>,
    #[arg(long, help = text("cli.replay.arg.one_submit"))]
    one_submit: bool,
    #[arg(long, help = text("cli.replay.arg.no_merge"))]
    no_merge: bool,
    #[arg(long, help = text("cli.replay.arg.wait_all"))]
    wait_all: bool,
    #[arg(long, help = text("cli.replay.arg.wait_lists"))]
    wait_lists: bool,
    #[arg(long, default_value_t = 0.0, help = text("cli.replay.arg.pace"))]
    pace: f64,
    #[arg(long, help = text("cli.replay.arg.awake"))]
    awake: bool,
    #[arg(long, help = text("cli.replay.arg.breadcrumbs"))]
    breadcrumbs: bool,
    #[arg(long, help = text("cli.replay.arg.only"))]
    only: Option<String>,
    #[arg(long = "skip-shader", help = text("cli.replay.arg.skip_shader"))]
    skip_shader: Vec<String>,
    #[arg(long, num_args = 0..=1, default_missing_value = "3", help = text("cli.replay.arg.diverge"))]
    diverge: Option<u32>,
    #[arg(long, num_args = 0..=1, default_missing_value = "5", help = text("cli.replay.arg.diverge_picture"))]
    diverge_picture: Option<u32>,
    #[arg(long, help = text("cli.replay.arg.draws"))]
    draws: Option<String>,
    #[arg(long, help = text("cli.replay.arg.watch"))]
    watch: Vec<String>,
    #[arg(long, help = text("cli.replay.arg.commands"))]
    commands: Option<String>,
    #[arg(long, default_value_t = 1, help = text("cli.replay.arg.step"))]
    step: usize,
    #[arg(long, help = text("cli.replay.arg.lists"))]
    lists: Option<String>,
    #[arg(long, default_value_t = 4, help = text("cli.replay.arg.roots"))]
    roots: u32,
    #[arg(long, help = text("cli.replay.arg.check_written"))]
    check_written: bool,
    #[arg(long, help = text("cli.replay.arg.upcopies"))]
    upcopies: bool,
    #[arg(long, help = text("cli.replay.arg.slots"))]
    slots: Option<String>,
    #[arg(long, help = text("cli.replay.arg.dump"))]
    dump: Option<String>,
    #[arg(long, help = text("cli.replay.arg.listing"))]
    listing: Option<String>,
    #[arg(long, help = text("cli.replay.arg.flow"))]
    flow: Option<String>,
    #[arg(long, help = text("cli.replay.arg.flow_draws"))]
    flow_draws: bool,
    #[arg(long, default_value_t = 40, help = text("cli.replay.arg.flow_slots"))]
    flow_slots: u32,
    #[arg(long, help = text("cli.replay.arg.images"))]
    images: Option<PathBuf>,
    #[arg(long, help = text("cli.replay.arg.texture"))]
    texture: Vec<String>,
    #[arg(long, default_value_t = 4096, help = text("cli.replay.arg.least"))]
    least: u64,
    #[arg(long, default_value_t = 960, help = text("cli.replay.arg.width"))]
    width: u32,
    #[arg(long, help = text("cli.replay.arg.raw"))]
    raw: bool,
    #[arg(long, help = text("cli.replay.arg.until"))]
    until: Option<String>,
    #[arg(long, help = text("cli.replay.arg.pixel"))]
    pixel: Vec<String>,
    #[arg(long, help = text("cli.replay.arg.of"))]
    of: Option<String>,
    #[arg(long, help = text("cli.replay.arg.depth"))]
    depth: bool,
    #[arg(long, help = text("cli.replay.arg.targets_only"))]
    targets_only: bool,
    #[arg(long, help = text("cli.replay.arg.split"))]
    split: Vec<String>,
    #[arg(long, help = text("cli.replay.arg.shaders"))]
    shaders: Option<PathBuf>,
    #[arg(long, help = text("cli.replay.arg.shaders_b"))]
    shaders_b: Option<PathBuf>,
    #[arg(long, help = text("cli.replay.arg.retranslate"))]
    retranslate: Option<PathBuf>,
    #[arg(long, default_value_t = 0, help = text("cli.replay.arg.view_limit"))]
    view_limit: u32,
    #[arg(long, default_value_t = 0, help = text("cli.replay.arg.raw_views"))]
    raw_views: u32,
    #[arg(long, help = text("cli.replay.arg.debug_layer"))]
    debug_layer: bool,
}

/// `3..7` (both included) or `5`.
fn range(text: &str) -> Option<(u32, u32)> {
    match text.split_once("..") {
        Some((a, b)) => Some((a.trim().parse().ok()?, b.trim().parse().ok()?)),
        None => text.trim().parse().ok().map(|n| (n, n)),
    }
}

/// Two numbers with `by` between them.
fn pair(text: &str, by: char) -> Option<(u32, u32)> {
    let (a, b) = text.split_once(by)?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

pub(crate) fn run(r: Replay) -> Result<()> {
    if let Some(text) = &r.dump {
        for line in play::dump(&r.folder, text)? {
            println!("{line}");
        }
        return Ok(());
    }
    if let Some(text) = &r.listing {
        let lists = range(text).with_context(|| format!("--listing {text}"))?;
        return play::listing(&r.folder, lists, &mut |line| println!("{line}"));
    }
    if let Some(text) = &r.flow {
        let lists = range(text).with_context(|| format!("--flow {text}"))?;
        return play::look::flow(&r.folder, lists, r.flow_draws, r.flow_slots, &mut |line| println!("{line}"));
    }
    if let Some(into) = &r.retranslate {
        return retranslate(&r.folder, into, r.view_limit, r.raw_views);
    }
    let until = match &r.until {
        Some(text) => Some(
            text.split_once(':')
                .and_then(|(l, c)| Some((l.parse().ok()?, c.parse().ok()?)))
                .with_context(|| format!("--until {text}: not <list>:<command>"))?,
        ),
        None => None,
    };
    let only = match &r.only {
        Some(text) => Some(
            range(text)
                .with_context(|| format!("--only {text}: not a list or a range of lists (3..7)"))?,
        ),
        None => None,
    };
    let options = Options {
        loops: r.loops.max(1),
        restore: !r.no_restore,
        detailed: matches!(r.timing, Timing::Detailed),
        top: r.top,
        image: r.image,
        buffers: match r.buffers {
            Buffers::AsRecorded => play::Buffers::AsRecorded,
            Buffers::Vram => play::Buffers::Card,
            Buffers::Sysmem => play::Buffers::Pc,
        },
        only_buffers: r.only_buffers,
        no_barriers: r.no_barriers,
        merge_barriers: r.merge_barriers,
        skip_clamps: r.skip_clamps,
        batch_clamps: r.batch_clamps,
        skip_hash_passes: r.skip_hash_passes,
        one_submit: r.one_submit,
        merge: !r.no_merge,
        wait_all: r.wait_all,
        wait_lists: r.wait_lists,
        pace: r.pace,
        awake: r.awake,
        only,
        until,
        skip_shaders: r.skip_shader,
        shaders: r.shaders,
        shaders_b: r.shaders_b,
        compare: r.compare,
        debug: r.debug_layer,
        breadcrumbs: r.breadcrumbs,
    };
    if let Some(text) = &r.slots {
        let (list, command) = text
            .split_once(':')
            .and_then(|(l, c)| Some((l.parse().ok()?, c.parse().ok()?)))
            .with_context(|| format!("--slots {text}: not <list>:<command>"))?;
        let mut player = play::Player::load(&r.folder, &options)?;
        return player.slots(list, command, &mut |line| println!("{line}"));
    }
    if let Some(folder) = &r.images {
        let mut which = Vec::new();
        for text in &r.texture {
            let (id, sub) = text.split_once('.').unwrap_or((text, "0"));
            let bad = || format!("--texture {text}");
            which.push((id.parse().with_context(bad)?, sub.parse().with_context(bad)?));
        }
        let images = play::look::Images {
            which,
            least: r.least,
            folder: folder.clone(),
            width: r.width,
            raw: r.raw,
        };
        let mut player = play::Player::load(&r.folder, &options)?;
        return player.images(&options, &images, &mut |line| println!("{line}"));
    }
    if !r.pixel.is_empty() {
        let mut player = play::Player::load(&r.folder, &options)?;
        let mut pixels = play::pixel::Pixels {
            depth: r.depth,
            written: !r.targets_only,
            ..Default::default()
        };
        if let Some(text) = &r.lists {
            pixels.lists = Some(range(text).with_context(|| format!("--lists {text}"))?);
        }
        let of = match &r.of {
            Some(text) => Some(pair(text, 'x').with_context(|| format!("--of {text}"))?),
            None => None,
        };
        for text in &r.pixel {
            let bad = || format!("--pixel {text}");
            match text.split_once(':') {
                Some((what, at)) => {
                    let (id, sub) = what.split_once('.').unwrap_or((what, "0"));
                    let (x, y) = pair(at, ',').with_context(bad)?;
                    let id = id.parse().with_context(bad)?;
                    let sub = sub.parse().with_context(bad)?;
                    pixels.texels.push((id, sub, x, y));
                }
                None => {
                    let (mut x, mut y) = pair(text, ',').with_context(bad)?;
                    if let (Some((w, h)), Some((pw, ph))) = (of, player.picture_size()) {
                        x = x * pw / w.max(1);
                        y = y * ph / h.max(1);
                    }
                    pixels.points.push((x, y));
                }
            }
        }
        for text in &r.split {
            pixels
                .split
                .push(pair(text, ':').with_context(|| format!("--split {text}"))?);
        }
        return player.pixel(&options, &pixels, &mut |line| println!("{line}"));
    }
    if r.check_written {
        let mut player = play::Player::load(&r.folder, &options)?;
        return player.check_written(&mut |line| println!("{line}"));
    }
    if r.upcopies {
        let mut player = play::Player::load(&r.folder, &options)?;
        return player.upcopies(&options, &mut |line| println!("{line}"));
    }
    let mut watched = Vec::new();
    for text in &r.watch {
        let mut n = text
            .split(':')
            .map(|p| u64::from_str_radix(p.trim_start_matches("0x"), 16));
        let mut next = || {
            n.next()
                .and_then(Result::ok)
                .with_context(|| format!("--watch {text}"))
        };
        let id = text
            .split(':')
            .next()
            .and_then(|p| p.parse().ok())
            .with_context(|| format!("--watch {text}"))?;
        let _ = next();
        watched.push((id, next()?, next()?));
    }
    if let Some(runs) = r
        .diverge
        .or(r.diverge_picture)
        .or((!watched.is_empty()).then_some(2))
    {
        let lists = match &r.lists {
            Some(text) => Some(range(text).with_context(|| format!("--lists {text}"))?),
            None => None,
        };
        let search = play::diverge::Search {
            runs: runs.max(2),
            lists,
            roots: r.roots,
            wait_all: options.wait_all,
            options: options.clone(),
        };
        let mut player = play::Player::load(&r.folder, &options)?;
        if !watched.is_empty() {
            return player.watch(&search, &watched, &mut |line| println!("{line}"));
        }
        if let Some(text) = &r.draws {
            return player.diverge_draws(&search, text, &mut |line| println!("{line}"));
        }
        if r.diverge_picture.is_some() {
            let commands = match &r.commands {
                Some(text) => Some(range(text).with_context(|| format!("--commands {text}"))?),
                None => None,
            };
            return player
                .diverge_picture(&search, commands, r.step, &mut |line| println!("{line}"));
        }
        return player.diverge(&search, &mut |line| println!("{line}"));
    }
    let reports = play::replay(&r.folder, &options)?;
    for (what, report) in &reports {
        println!("{}", report.text(what));
    }
    if let [(_, before), (_, after)] = &reports[..] {
        println!("{:+.2} ms", after.median_ms() - before.median_ms());
    }
    Ok(())
}

/// Translates the capture's shaders into `into`.
fn retranslate(folder: &std::path::Path, into: &std::path::Path, view_limit: u32, raw_views: u32) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let wanted = play::title_shaders(folder)?;
    let kept = play::find(folder)?.with_file_name("containers");
    std::fs::create_dir_all(&kept)?;
    std::fs::create_dir_all(into)?;
    let mut missing: std::collections::HashSet<&str> = wanted
        .iter()
        .map(|w| w.1.as_str())
        .filter(|h| !kept.join(format!("{h}.cdxil")).exists())
        .collect();
    if !missing.is_empty() {
        println!("{} of {} containers are looked for in the title's files", missing.len(), wanted.len());
        for root in crate::default_paths(Vec::new())? {
            for entry in walkdir::WalkDir::new(root).into_iter().filter_map(std::result::Result::ok) {
                let size = entry.metadata().map_or(0, |m| m.len());
                if missing.is_empty() || !entry.file_type().is_file() || size > crate::shader::MAX_FILE {
                    continue;
                }
                let Ok(data) = std::fs::read(entry.path()) else { continue };
                for source in crate::shader::sources(&data) {
                    let Some(bytes) = source.bytes() else { continue };
                    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
                    if missing.remove(hash.as_str()) {
                        std::fs::write(kept.join(format!("{hash}.cdxil")), &bytes[..])?;
                    }
                }
            }
        }
    }
    println!("{} containers not found", missing.len());
    // (`VICTORY_HOST_WAVE=32`: as for a host of 32-lane waves; `VICTORY_HOST_RDNA=0`: not AMD's,
    // then NVIDIA's unless `VICTORY_HOST_NVIDIA=0`.)
    let wave = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64);
    victory_shader::emit::set_host_max_wave(wave);
    let rdna = std::env::var_os("VICTORY_HOST_RDNA").is_none_or(|v| v != "0");
    victory_shader::emit::set_host_rdna(rdna);
    victory_shader::emit::set_host_nvidia(!rdna && std::env::var_os("VICTORY_HOST_NVIDIA").is_none_or(|v| v != "0"));
    victory_shader::emit::set_view_heap_limit(view_limit);
    victory_shader::emit::set_raw_views(raw_views);
    let all: Vec<_> = wanted.iter().collect();
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let started = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| {
                while let Some((stage, hash)) = all.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Ok(bytes) = std::fs::read(kept.join(format!("{hash}.cdxil"))) else { continue };
                    match victory_shader::emit::translate(&bytes) {
                        Ok(t) => {
                            if std::fs::write(into.join(format!("{hash}.dxil")), &t.dxil).is_ok() {
                                done.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(e) => println!("{stage} {hash}: {e}"),
                    }
                }
            });
        }
    });
    println!("{} of {} shaders translated, {:.1} s", done.into_inner(), all.len(), started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn ranges() {
        assert_eq!(super::range("3..7"), Some((3, 7)));
        assert_eq!(super::range("5"), Some((5, 5)));
        assert_eq!(super::range("x"), None);
        assert_eq!(super::pair("12,7", ','), Some((12, 7)));
        assert_eq!(super::pair("12", ','), None);
        assert_eq!(super::range("1..x"), None);
    }
}
