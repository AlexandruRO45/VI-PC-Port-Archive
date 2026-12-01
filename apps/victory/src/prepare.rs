//! Preflight for the launcher, scripts and direct `run --execute` callers.

use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use victory_hle::known_pipelines as known;

use crate::Console;

pub fn required() -> bool {
    std::env::var_os("VICTORY_REQUIRE_PREPARED")
        .or_else(|| std::env::var_os("VICTORY_LOW_VRAM"))
        .is_some_and(|value| value == "1")
}

pub fn before_launch(exe: &Path, console: Console) -> Result<()> {
    let status = Command::new(std::env::current_exe()?)
        .arg("prepare")
        .arg(exe)
        .args(["--console", console.name()])
        .status()
        .context("starting shader and pipeline preparation")?;
    ensure!(status.success(), "shader and pipeline preparation failed ({status}); the title was not started");
    Ok(())
}

pub fn run(exe: &Path, console: Console, best_effort: bool) -> Result<()> {
    let exe = crate::run::title_executable(exe)?.canonicalize()?;
    victory_core::ensure_outside_repo(&exe)?;
    let title_dir = exe.parent().context("the title executable has no parent directory")?;
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    let pipelines = cfg.cache_subdir("pipelines")?;
    let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(pipelines.join("prepare.lock"))?;
    lock.try_lock().context("another preparation is already using this cache")?;
    seed_catalog(&pipelines)?;
    let has_catalog = known::count(&pipelines) != 0;
    if !best_effort {
        ensure!(has_catalog,
            "no recorded pipelines in {}; select a cache with a local pipeline catalog before starting the title",
            pipelines.display());
        ensure!(fs::metadata(pipelines.join("early-pipelines.txt")).is_ok_and(|info| info.len() > 0),
            "no recorded draws in {}; the local catalog does not cover a launch", pipelines.display());
    }

    known::use_translations(shaders.clone());
    let translation = known::translation_fingerprint().context("cannot open the host D3D12 device")?;
    let mut stamp = blake3::Hasher::new();
    stamp.update(&translation);
    stamp.update(console.name().as_bytes());
    stamp.update(title_dir.as_os_str().as_encoded_bytes());
    stamp.update_reader(File::open(&exe)?)?;
    let stamp = shaders.join(format!("prepared-{}", stamp.finalize().to_hex()));
    let cached = fs::read_to_string(&stamp).ok()
        .and_then(|line| {
            let (done, refused) = line.split_once(' ')?;
            Some((done.parse::<usize>().ok()?, refused.parse::<usize>().ok()?))
        })
        .filter(|&(done, _)| done > 0);
    let (done, refused) = match cached {
        Some(counts) => counts,
        None => {
            println!("prepare shaders");
            let (done, refused) = crate::translate::precompile(vec![title_dir.to_path_buf()], None)?;
            ensure!(done > 0, "no shaders could be translated for this title");
            fs::write(stamp, format!("{done} {refused}"))?;
            (done, refused)
        }
    };
    println!("prepare shader-summary available={done} refused={refused}");

    // Load the sampler order again after translating shaders, which may have
    // extended the list. This is the order a new game process will see.
    println!("prepare pipelines");
    if has_catalog {
        let status = Command::new(std::env::current_exe()?)
            .args(["warm", if best_effort { "--used" } else { "--strict" }])
            .status()
            .context("starting pipeline preparation")?;
        ensure!(status.success(), "pipeline coverage check failed ({status})");
    } else {
        println!("prepare bootstrap: the first launch will collect local pipeline recipes");
        return Ok(());
    }
    println!("prepare ready");
    Ok(())
}

fn seed_catalog(destination: &Path) -> Result<()> {
    let Some(source) = std::env::var_os("VICTORY_SEED_CACHE").map(PathBuf::from) else { return Ok(()) };
    if destination.join("known-pipelines.bin").exists() {
        return Ok(());
    }
    let source = source.join("pipelines");
    victory_core::ensure_outside_repo(&source)?;
    // Publish the recipes last. If interrupted before then, the next attempt
    // can finish copying the inputs. Driver receipts are specific to the runner.
    let required = ["known-shaders.bin", "early-pipelines.txt", "known-pipelines.bin"];
    if required.iter().any(|file| !source.join(file).is_file()) {
        return Ok(());
    }
    for file in ["static-samplers.txt", required[0], required[1], required[2]] {
        let input = source.join(file);
        if !input.is_file() || destination.join(file).exists() {
            continue;
        }
        let staging = destination.join(format!("{file}.seed"));
        fs::copy(&input, &staging).with_context(|| format!("copying {}", input.display()))?;
        fs::rename(staging, destination.join(file))?;
    }
    println!("prepare catalog seeded from {}", source.display());
    Ok(())
}
