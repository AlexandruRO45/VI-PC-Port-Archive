use std::path::Path;

use anyhow::{Context, Result};
use tracing;

use crate::{Console, Unimplemented};

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<u32> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    let cfg = victory_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = victory_game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = victory_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // Before anything asks the registry: stand-ins for the title's own DLLs
    // depend on what its folder holds.
    victory_hle::set_title_dir(title_dir);
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(0);
    }
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    #[cfg(windows)]
    guard_memory();
    #[cfg(windows)]
    check_heap();
    if let Some(build) = build {
        apply_patches(image.base(), image.info().size_of_image as usize, build.patches);
        release_boot_gates(image.base(), image.info().size_of_image as usize, build.boot_gates);
    }
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls) };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))?;
    tracing::info!(exit_code = code, "title exited");
    Ok(code)
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_loader::arm_probes(image.base(), image.info().size_of_image as usize);
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `VICTORY_POKE=<rva>=<value>@<seconds>,...` (hex rva and
/// value) writes the u32 value at title+rva that many seconds after start,
/// to test whether a flag an engine waits on is all it lacks.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_POKE") else {
        return;
    };
    let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let mut pokes: Vec<(f64, usize, u32)> = list
        .split(',')
        .filter_map(|item| {
            let (rva, rest) = item.split_once('=')?;
            let (value, at) = rest.split_once('@')?;
            Some((at.trim().parse().ok()?, hex(rva)? as usize, hex(value)? as u32))
        })
        .filter(|&(_, rva, _)| rva + 4 <= size)
        .collect();
    pokes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for (at, rva, value) in pokes {
            let at = std::time::Duration::from_secs_f64(at.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            // SAFETY: four bytes inside the mapped image, checked above.
            unsafe { ((base + rva) as *mut u32).write_volatile(value) };
            eprintln!("VIctory: poked title+{rva:#x} = {value:#x}");
        }
    });
}

/// Ends the run before the host runs out of memory. A title sized for a
/// console's 13.5 GB plus our GPU copies can use up a PC's commit limit, and
/// then Windows itself stalls (black screen, other programs failing). Each
/// second: when free commit (RAM + paging file) or free RAM falls under the
/// floor, say why on the console and in a message box, then exit.
/// `VICTORY_MEMORY_GUARD=0` turns it off; `=<MB>` sets the commit floor
/// (default 1536; the RAM floor is half of it, or `VICTORY_MEMORY_GUARD_RAM`).
/// `VICTORY_HEAP_CHECK=<seconds>`: every so often the process heap is
/// validated (`HeapValidate`); the first time it is found damaged the log
/// says when, the damaged entry's neighbourhood is dumped (the last entry
/// `HeapWalk` could step over and the bytes after it), and the run goes on
/// (the heap manager ends it at its next use of the damage). For hunting a
/// heap overwrite that ends runs with no exception of ours.
#[cfg(windows)]
fn check_heap() {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapValidate, HeapWalk, PROCESS_HEAP_ENTRY};
    let Some(every) = std::env::var("VICTORY_HEAP_CHECK").ok().and_then(|v| v.trim().parse::<u64>().ok()) else {
        return;
    };
    std::thread::Builder::new()
        .name("victory-heap-check".into())
        .spawn(move || {
            let mut checks = 0u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(every.max(1)));
                // SAFETY: the process heap; validation takes the heap's lock.
                let heap = unsafe { GetProcessHeap() };
                let began = std::time::Instant::now();
                let ok = unsafe { HeapValidate(heap, 0, std::ptr::null()) } != 0;
                checks += 1;
                if checks % 30 == 1 {
                    tracing::info!(checks, ms = began.elapsed().as_millis() as u64, ok, "heap check");
                }
                if ok {
                    continue;
                }
                tracing::error!(checks, "heap check: the process heap is damaged");
                // Walk to the damage: the last entry stepped over is just before it.
                let mut entry: PROCESS_HEAP_ENTRY = unsafe { std::mem::zeroed() };
                let mut last = (0usize, 0u32, 0u16);
                let mut n = 0u64;
                // SAFETY: walking our own heap with a zeroed entry, as documented.
                while unsafe { HeapWalk(heap, &mut entry) } != 0 {
                    last = (entry.lpData as usize, entry.cbData, entry.wFlags);
                    n += 1;
                }
                tracing::error!(
                    entries = n,
                    last_data = format_args!("{:#x}", last.0),
                    last_size = last.1,
                    last_flags = last.2,
                    "heap check: the walk stopped after this entry"
                );
                if last.0 != 0 {
                    let start = last.0.saturating_sub(64);
                    let len = (last.1 as usize).min(4096) + 64 + 256;
                    let mut bytes = vec![0u8; len];
                    let mut read = 0usize;
                    // SAFETY: a read of our own memory that may fail.
                    unsafe {
                        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                            windows_sys::Win32::System::Threading::GetCurrentProcess(),
                            start as *const _,
                            bytes.as_mut_ptr().cast(),
                            len,
                            &mut read,
                        )
                    };
                    for (i, row) in bytes[..read].chunks(32).enumerate() {
                        let hex: String = row.iter().map(|b| format!("{b:02x}")).collect();
                        tracing::error!("heap check: {:#x} {hex}", start + i * 32);
                    }
                }
                return;
            }
        })
        .ok();
}

#[cfg(windows)]
fn guard_memory() {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let floor_mb: u64 = match std::env::var("VICTORY_MEMORY_GUARD") {
        Ok(v) if v.trim() == "0" => return,
        Ok(v) => v.trim().parse().unwrap_or(1536),
        Err(_) => 1536,
    };
    // `VICTORY_MEMORY_GUARD_RAM=<MB>`: the RAM floor on its own (`0`: none, the commit
    // floor alone ends the run; with little RAM free Windows pages instead).
    let ram_floor_mb: u64 = std::env::var("VICTORY_MEMORY_GUARD_RAM")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(floor_mb / 2);
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let mut status = MEMORYSTATUSEX {
                dwLength: size_of::<MEMORYSTATUSEX>() as u32,
                ..Default::default()
            };
            // SAFETY: a sized, writable MEMORYSTATUSEX.
            if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
                continue;
            }
            let commit_mb = status.ullAvailPageFile >> 20;
            let ram_mb = status.ullAvailPhys >> 20;
            if commit_mb >= floor_mb && ram_mb >= ram_floor_mb {
                continue;
            }
            let text = format!(
                "VIctory encerrou o jogo antes que o PC ficasse sem memoria.\n\n\
                 Livre: {commit_mb} MB de commit (RAM + arquivo de paginacao), {ram_mb} MB de RAM.\n\n\
                 Feche outros programas (navegador, Discord, Spotify...) ou aumente o \
                 arquivo de paginacao do Windows e inicie de novo."
            );
            tracing::error!(commit_mb, ram_mb, "memory guard: ending the run");
            victory_loader::log_crash(&text);
            eprintln!("\n{text}");
            // The box comes from a process of its own so this one ends now,
            // before the title allocates more.
            let quoted = text.replace('\'', "''").replace('\n', "`n");
            let _ = std::process::Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-WindowStyle",
                    "Hidden",
                    "-Command",
                    &format!(
                        "Add-Type -AssemblyName PresentationFramework; \
                         [System.Windows.MessageBox]::Show(\"{quoted}\", 'VIctory', 'OK', 'Warning')"
                    ),
                ])
                .spawn();
            std::process::exit(3);
        }
    });
}

/// Applies each `victory_game::CodePatch` whose original bytes match.
#[cfg(windows)]
fn apply_patches(base: usize, size: usize, patches: &[victory_game::CodePatch]) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    for patch in patches {
        let len = patch.original.len();
        if patch.replacement.len() != len || patch.rva + len > size {
            continue;
        }
        let at = (base + patch.rva) as *mut u8;
        // SAFETY: `len` bytes inside the mapped image, checked above.
        let here = unsafe { std::slice::from_raw_parts(at, len) };
        if here != patch.original {
            tracing::warn!(patch = patch.what, "code patch skipped: unexpected bytes");
            continue;
        }
        let mut old = 0;
        // SAFETY: title code not yet running; made writable for the copy.
        unsafe {
            VirtualProtect(at.cast(), len, PAGE_EXECUTE_READWRITE, &mut old);
            std::ptr::copy_nonoverlapping(patch.replacement.as_ptr(), at, len);
            VirtualProtect(at.cast(), len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at.cast(), len);
        }
        tracing::info!(patch = patch.what, "code patch applied");
    }
}

/// Watches each boot gate (`victory_game::BootGate`) and releases it.
#[cfg(windows)]
fn release_boot_gates(base: usize, size: usize, gates: &'static [victory_game::BootGate]) {
    for gate in gates {
        if gate.state_rva + 4 > size || gate.flag_rva + 4 > size {
            continue;
        }
        std::thread::spawn(move || {
            // SAFETY: both u32s lie inside the mapped image, checked above.
            let read = |rva: usize| unsafe { ((base + rva) as *const u32).read_volatile() };
            let mut since = None;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(5));
                if read(gate.state_rva) != gate.state || read(gate.flag_rva) != 0 {
                    since = None;
                    continue;
                }
                let start = *since.get_or_insert_with(std::time::Instant::now);
                if start.elapsed().as_millis() as u64 >= gate.after_ms {
                    // SAFETY: as above.
                    unsafe { ((base + gate.flag_rva) as *mut u32).write_volatile(1) };
                    tracing::info!(gate = gate.what, "boot gate released");
                    return;
                }
            }
        });
    }
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
