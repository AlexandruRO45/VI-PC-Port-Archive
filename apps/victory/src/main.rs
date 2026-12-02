//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[cfg(windows)]
mod agility;
#[cfg(windows)]
mod caches;
mod census;
mod i18n;
mod inspect;
#[cfg(all(windows, feature = "diagnostics"))]
mod replay;
mod run;
mod shader;
mod title_profile;
mod translate;
#[cfg(windows)]
mod warm;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use i18n::{text, tr};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = text("cli.about")
)]
struct Cli {
    #[arg(long = "language", global = true, value_name = "TAG", help = text("cli.arg.language"))]
    _language: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum ProfileAction {
    #[command(about = text("cli.title_profile.status"))]
    Status { exe: PathBuf },
    #[command(about = text("cli.title_profile.install"))]
    Install { profile: PathBuf, exe: PathBuf },
}

#[derive(Subcommand)]
enum Command {
    #[command(about = text("cli.command.inspect"))]
    Inspect {
        file: PathBuf,
        #[arg(long, help = text("cli.inspect.imports"))]
        imports: bool,
        #[arg(long, help = text("cli.inspect.exports"))]
        exports: bool,
    },
    #[command(about = text("cli.command.census"))]
    Census {
        paths: Vec<PathBuf>,
        #[arg(long, help = text("cli.census.strict"))]
        strict: bool,
        #[arg(long, help = text("cli.census.missing"))]
        missing: bool,
    },
    #[command(about = text("cli.command.lib_exports"))]
    LibExports {
        lib: PathBuf,
        #[arg(long, help = text("cli.lib_exports.list"))]
        list: bool,
    },
    #[command(about = text("cli.command.shader_info"))]
    ShaderInfo {
        paths: Vec<PathBuf>,
        #[arg(long, help = text("cli.shader_info.verbose"))]
        verbose: bool,
        #[arg(long, help = text("cli.shader_info.disasm"))]
        disasm: bool,
    },
    #[command(about = text("cli.command.translate"))]
    Translate {
        paths: Vec<PathBuf>,
        #[arg(long, help = text("cli.translate.validate"))]
        validate: bool,
        #[arg(long, help = text("cli.translate.pipelines"))]
        pipelines: bool,
        #[arg(long, help = text("cli.translate.list"))]
        list: bool,
        #[arg(long, help = text("cli.translate.jobs"))]
        jobs: Option<usize>,
        #[arg(long, help = text("cli.translate.warm"))]
        warm: Option<PathBuf>,
    },
    #[command(about = text("cli.command.shaders"))]
    Shaders {
        paths: Vec<PathBuf>,
        #[arg(long, help = text("cli.shaders.jobs"))]
        jobs: Option<usize>,
    },
    #[cfg(windows)]
    #[command(about = text("cli.command.warm"))]
    Warm {
        #[arg(long, help = text("cli.warm.jobs"))]
        jobs: Option<usize>,
        #[arg(long, help = text("cli.warm.limit"))]
        limit: Option<usize>,
        #[arg(long, help = text("cli.warm.again"))]
        again: bool,
        #[arg(long, help = text("cli.warm.used"))]
        used: bool,
        /// (What the processes it starts are given.)
        #[arg(long, hide = true)]
        these: Option<String>,
        /// (The threads such a process makes them on.)
        #[arg(long, hide = true)]
        threads: Option<usize>,
    },
    #[command(about = text("cli.command.run"))]
    Run {
        exe: PathBuf,
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap, help = text("cli.run.unimplemented"))]
        unimplemented: Unimplemented,
        #[arg(long, help = text("cli.run.strict"))]
        strict: bool,
        #[arg(long, help = text("cli.run.execute"))]
        execute: bool,
        #[arg(long, value_enum, default_value_t = Console::SeriesX, help = text("cli.run.console"))]
        console: Console,
        #[arg(last = true, help = text("cli.run.title_args"))]
        title_args: Vec<String>,
    },
    #[cfg(all(windows, feature = "diagnostics"))]
    #[command(about = text("cli.command.replay"))]
    Replay(Box<replay::Replay>),
    #[command(about = text("cli.command.config"))]
    Config,
    #[command(about = text("cli.command.title_profile"))]
    TitleProfile {
        #[command(subcommand)]
        action: ProfileAction,
    },
    #[cfg(windows)]
    #[command(about = text("cli.command.get_d3d12"))]
    GetD3d12,
    #[cfg(windows)]
    #[command(about = text("cli.command.caches"))]
    Caches {
        #[arg(long, help = text("cli.caches.delete"))]
        delete: bool,
    },
    #[cfg(windows)]
    #[command(about = text("cli.command.upscaler_check"))]
    UpscalerCheck {
        #[arg(long, default_value = "2560x1440", help = text("cli.upscaler_check.output"))]
        output: String,
        #[arg(long, help = text("cli.upscaler_check.device"))]
        device: bool,
        #[arg(long, help = text("cli.upscaler_check.present"))]
        present: bool,
    },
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
    let args: Vec<_> = std::env::args_os().collect();
    i18n::select(&args);
    // Before anything uses Direct3D 12: the Agility SDK version it reads (agility.rs).
    #[cfg(windows)]
    agility::match_d3d12_core();
    // Before anything else can take the address space it needs: the title's ray tracing asks for
    // upload memory below 2^37, and on RTX 4090/5080/5090 PCs that range was full by the first
    // ray-traced frame ("D3D12 XDXR Error: Failed to allocate upload buffer"). Port of
    // VIctory-NVIDIA e69e39c5 and the upload.rs fixes after it.
    #[cfg(windows)]
    victory_hle::reserve_upload_space();
    victory_core::logging::init("info");
    // Address space for the title's large heaps, before others take it.
    #[cfg(windows)]
    victory_hle::modules::xmem::reserve_title_spare();
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::try_parse_from(args).unwrap_or_else(|error| i18n::exit_clap(error));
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
        Command::Shaders { paths, jobs } => translate::precompile(paths, jobs),
        #[cfg(windows)]
        Command::Warm { jobs, limit, again, used, these, threads } => {
            warm::run(jobs, limit, again, used, these, threads)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args,
        } => {
            victory_hle::runtime::set_title_args(title_args);
            load_mods();
            run::run(&exe, unimplemented, strict, execute, console)
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        Command::Replay(options) => replay::run(*options),
        Command::Config => show_config(),
        Command::TitleProfile { action } => title_profile::command(action),
        #[cfg(windows)]
        Command::GetD3d12 => agility::get_d3d12(),
        #[cfg(windows)]
        Command::Caches { delete } => caches::run(delete),
        #[cfg(windows)]
        Command::UpscalerCheck { output, device, present } => {
            let size = output
                .split_once(['x', 'X'])
                .and_then(|(w, h)| Some([w.trim().parse().ok()?, h.trim().parse().ok()?]))
                .ok_or_else(|| anyhow::anyhow!(tr!("cli.error.output_size", output)))?;
            for line in victory_hle::streamline::check(size, device || present, present) {
                println!("{line}");
            }
            Ok(())
        }
    }
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => tr!("cli.config.absent_path", p.display()),
        None => text("cli.config.unset").to_owned(),
    };
    println!(
        "{}",
        tr!("cli.config.file",
        cfg.source
            .as_ref()
            .map_or_else(|| text("cli.config.none").to_owned(), |p| p.display().to_string()))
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
            println!("{}", tr!("cli.config.policy", e));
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
        text("cli.error.no_paths")
    );
    Ok(all)
}

/// Loads every DLL of `%LOCALAPPDATA%\victory\mods`, by name, before the title runs: a mod's own
/// way in, with no system DLL impersonated and nothing injected from outside. Each is named
/// whether it loaded or not, and one that does not load costs the run nothing.
#[cfg(windows)]
fn load_mods() {
    use std::os::windows::ffi::OsStrExt;
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut core::ffi::c_void;
    }
    let Some(dir) = std::env::var_os("LOCALAPPDATA")
        .map(|d| std::path::PathBuf::from(d).join("victory").join("mods"))
    else {
        return;
    };
    let Ok(listed) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut dlls: Vec<std::path::PathBuf> = listed
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
        })
        .collect();
    dlls.sort();
    for dll in dlls {
        let wide: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `wide` is a NUL-terminated path that outlives the call.
        if unsafe { LoadLibraryW(wide.as_ptr()) }.is_null() {
            println!("{}", tr!("cli.run.mod_failed", dll.display()));
        } else {
            println!("{}", tr!("cli.run.mod_loaded", dll.display()));
        }
    }
}

#[cfg(not(windows))]
fn load_mods() {}
