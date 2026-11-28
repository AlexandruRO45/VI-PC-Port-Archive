//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod run;
mod shader;
mod translate;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use tracing;

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `VICTORY_HOST_WAVE` and
        /// `VICTORY_VIEW_LIMIT` to what the run's log says of the host.
        #[arg(long)]
        warm: Option<PathBuf>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    /// Makes the host compute pipelines of shader containers (`.cdxil`) into
    /// the pipeline library a run loads, each in this process, so that the run
    /// does not compile them itself.
    Prebuild {
        /// The shader cache folder of the runs (its sibling `pipelines` holds
        /// the library).
        cache: PathBuf,
        /// Compute shader containers.
        files: Vec<PathBuf>,
    },
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    victory_core::logging::init("info");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    // Started with no arguments (a double click in Explorer): play.
    if std::env::args_os().len() == 1 {
        return play();
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
        } => {
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_host_max_wave(n);
            }
            if let Some(file) = warm {
                return translate::warm(paths, &file, jobs);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => {
            let result = run::run(&exe, unimplemented, strict, execute, console);
            match result {
                Ok(code) => {
                    tracing::info!(exit_code = code, "title exited normally");
                    std::process::exit(code as i32);
                }
                Err(e) => {
                    tracing::error!(error = %e, "title run failed");
                    std::process::exit(1);
                }
            }
        }
        Command::Config => show_config(),
        Command::Prebuild { cache, files } => {
            // SAFETY: before any thread of ours reads the environment.
            unsafe { std::env::set_var("VICTORY_CRASH_SKIP", "0") };
            victory_hle::modules::d3d12x::use_shader_cache(cache);
            let mut made = 0;
            for f in &files {
                let bytes = std::fs::read(f).with_context(|| format!("reading {}", f.display()))?;
                let ok = victory_hle::modules::d3d12x::prebuild_compute(&bytes);
                println!("{} {}", if ok { "made" } else { "FAILED" }, f.display());
                made += usize::from(ok);
            }
            victory_hle::modules::d3d12x::save_pipeline_library();
            println!("{made} of {} made into the library", files.len());
            Ok(())
        }
    }
}

/// What a double click does: find `victory.toml` in the folder of
/// `victory.exe` or one above it (the repository root for
/// `target\release\victory.exe`), then run the title in its `game_dir` on the
/// hardware GPU, as `run <game_dir>\<the title's exe> --execute
/// --unimplemented zero --console series-s` would (Series S: the title
/// sizes memory and resolution down, which an integrated GPU sharing the
/// PC's RAM needs). The title's exe is the largest `.exe` in `game_dir`.
/// On a failure the console stays open.
fn play() -> Result<()> {
    let result = (|| -> Result<u32> {
        let exe = std::env::current_exe()?;
        let config = exe
            .ancestors()
            .skip(1)
            .map(|dir| dir.join("victory.toml"))
            .find(|p| p.is_file());
        if std::env::var_os("VICTORY_CONFIG").is_none()
            && let Some(config) = &config
        {
            // SAFETY: single-threaded so far; nothing reads the environment
            // concurrently.
            unsafe { std::env::set_var("VICTORY_CONFIG", config) };
        }
        if std::env::var_os("VICTORY_GPU_ADAPTER").is_none() {
            // SAFETY: as above.
            unsafe { std::env::set_var("VICTORY_GPU_ADAPTER", "hardware") };
        }
        let cfg = victory_core::Config::load()?;
        let dir = cfg.game_dir.context(
            "no game_dir: put victory.toml next to victory.exe (or above it) with \
             [paths] game_dir = '<folder of the title's exe>'",
        )?;
        let title = std::fs::read_dir(&dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")))
            .max_by_key(|entry| entry.metadata().map_or(0, |m| m.len()))
            .map(|entry| entry.path())
            .with_context(|| format!("no .exe in {}", dir.display()))?;
        println!("VIctory: starting {}", title.display());
        run::run(&title, Unimplemented::Zero, false, true, Console::SeriesS)
    })();
    match result {
        Ok(code) => std::process::exit(code as i32),
        Err(e) => {
            eprintln!("\nVIctory could not start the game: {e:#}");
            eprintln!("Press Enter to close.");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
    }
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}
