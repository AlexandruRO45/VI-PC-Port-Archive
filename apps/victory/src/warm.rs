//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

pub fn run(jobs: Option<usize>, limit: Option<usize>, again: bool, used: bool, these: Option<String>, strict: bool) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these);
    }
    let began = Instant::now();
    victory_hle::known_pipelines::use_translations(dir.with_file_name("shaders"));
    let fingerprint = known::fingerprint().context("cannot identify the host pipeline cache")?;
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join(format!("warm-bad-{fingerprint}.txt"));
    let keys = known::keys(&dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let done = receipts(&listed, &fingerprint);
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let mut early: HashSet<&str> = early.lines().collect();
    let mut skipped = 0;
    if strict {
        anyhow::ensure!(!keys.is_empty() && !early.is_empty(),
            "the pipeline catalog is empty or has no recorded draws; launch coverage is unknown");
        let known: HashSet<&str> = keys.iter().map(String::as_str).collect();
        let missing = early.difference(&known).count();
        anyhow::ensure!(missing == 0, "{missing} pipelines for recorded draws have no catalog recipe");
        let excluded = known::explicitly_left_out(&dir, &keys, &early);
        skipped = excluded.len();
        early.retain(|key| !excluded.contains(*key));
        anyhow::ensure!(!early.is_empty(), "the selected settings disabled every recorded pipeline");
    }
    // Those earlier runs drew with first, the others in no order (by key).
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || (!done.contains(key) && !bad.contains(key))) && (!(used || strict) || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    all.truncate(limit.unwrap_or(usize::MAX));
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        keys.iter().filter(|key| done.contains(key.as_str())).count(),
        keys.iter().filter(|key| bad.contains(key.as_str()) && !done.contains(key.as_str())).count(),
        all.len()
    );
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    let write_error = Mutex::new(None);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("slow-pipelines.txt"))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if lock(&write_error).is_some() { break; }
                    let mut rest = chunk;
                    while !rest.is_empty() {
                        let outcome = child(rest, |n, ms, there| {
                            if ms >= SLOW_MS {
                                let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
                            }
                            let mut state = lock(&state);
                            state.0.push(ms);
                            state.1 += usize::from(!there);
                            let count = state.0.len();
                            if count.is_multiple_of(1000) {
                                println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
                            }
                            drop(state);
                            let written = if there {
                                writeln!(lock(&done_out), "{fingerprint} {}", keys[n])
                            } else {
                                writeln!(lock(&bad_out), "{} no host pipeline", keys[n])
                            };
                            if let Err(e) = written {
                                lock(&write_error).get_or_insert(e);
                            }
                        });
                        let (made, ended) = match outcome {
                            Ok(result) => result,
                            Err(error) => {
                                lock(&write_error).get_or_insert(error);
                                return;
                            }
                        };
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(why), Some((&n, after))) => {
                                // The one it was at.
                                println!("pipeline {n} {}: {why}", keys[n]);
                                if let Err(e) = writeln!(lock(&bad_out), "{} {why}", keys[n]) {
                                    lock(&write_error).get_or_insert(e);
                                }
                                lock(&state).2 += 1;
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = lock(&write_error).take() {
        return Err(error).context("writing pipeline preparation results");
    }
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    if strict {
        let listed = std::fs::read_to_string(&done_file)?;
        let ready = receipts(&listed, &fingerprint);
        let restored = early.intersection(&done).count();
        let prepared = early.intersection(&ready).count();
        let required_missing: Vec<_> = early.difference(&ready).copied().collect();
        println!("prepare pipeline-summary known={} restored={restored} compiled={} excluded={skipped} required={} required-missing={}",
            keys.len(), prepared.saturating_sub(restored), early.len(), required_missing.len());
        if !required_missing.is_empty() {
            anyhow::bail!("{} pipelines for recorded draws are not ready (for example {}); see the warm log",
                required_missing.len(), required_missing[0]);
        }
    }
    Ok(())
}

fn receipts<'a>(listed: &'a str, fingerprint: &str) -> HashSet<&'a str> {
    listed.lines().filter_map(|line| {
        let (of, key) = line.split_once(' ')?;
        (of == fingerprint).then_some(key)
    }).collect()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Has a process make `these`; how many it made, and how it ended if not well.
fn child(these: &[usize], mut each: impl FnMut(usize, f64, bool)) -> std::io::Result<(usize, Option<String>)> {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        Command::new(exe)
            .args(["warm", "--these", &list.join(",")])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let mut process = spawned?;
    let out = process.stdout.take().ok_or_else(|| std::io::Error::other("no compiler progress stream"))?;
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut made = 0;
    std::thread::scope(|s| {
        let watchdog = s.spawn(|| {
            loop {
                std::thread::park_timeout(Duration::from_millis(500));
                if over.load(Ordering::Acquire) {
                    return;
                }
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse::<usize>(), ms.parse())
                && these.get(made) == Some(&n)
            {
                made += 1;
                each(n, ms, there == "1");
            }
        }
        over.store(true, Ordering::Release);
        watchdog.thread().unpark();
    });
    let status = lock(&process).wait();
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well && made == these.len() {
        return Ok((these.len(), None));
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else if well {
        "compiler ended without reporting this pipeline".to_owned()
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    Ok((made, Some(why)))
}

/// What such a process does.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, came| {
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = out.flush();
    std::process::exit(0)
}
