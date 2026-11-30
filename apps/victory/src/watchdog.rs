//! `VICTORY_NO_WATCHDOG=1` (every build): pauses the title's own hang
//! watchdog (#3624). Grand Theft Auto VI runs a thread that counts down 30
//! seconds whenever its main loop has not ticked, then writes to address 0
//! on purpose. A slow first world frame (pipelines made on a cold cache, a
//! long load) ends the run that way although nothing is broken.
//!
//! The watchdog has a pause flag of its own: while bit 0 of that byte is
//! set, each round takes a fresh heartbeat and restarts the countdown. The
//! title sets it itself (and its tick writes it every frame); this sets it
//! twice a second, so a stall never reaches the end of the countdown. The
//! thread keeps running: stopping it through its quit flag made the title
//! assert at boot (#3856), as it checks that the thread is alive. A real
//! hang then hangs instead of ending.
//!
//! The flag is found in the code, not at a fixed address, so other builds
//! of the title are covered: the watchdog is the one function that holds
//! both the countdown (`mov ebp, 30`) and a write to address 0
//! (`mov dword ptr [0], imm32`). Its pause flag is the byte it tests
//! (`mov r8, byte ptr [rip+disp32]`, `test r8, 1`, `je`) where the set
//! path restarts the countdown, and that it never clears itself (the
//! one-shot reset byte beside it, which it clears, is not the pause).

/// `mov dword ptr [0], imm32`: the title's deliberate fault.
const NULL_WRITE: [u8; 7] = [0xC7, 0x04, 0x25, 0, 0, 0, 0];
/// `mov ebp, 30`: the watchdog's countdown, in seconds.
const COUNTDOWN: [u8; 5] = [0xBD, 0x1E, 0, 0, 0];

/// The RVA of the watchdog's pause flag in code at `text_rva` (`text`),
/// with its functions in `pdata` (`RUNTIME_FUNCTION` entries: begin and end
/// RVA, unwind data); `writable` tells title data from the rest. `None`
/// when no function, or more than one, looks like the watchdog, or the
/// watchdog has no single pause flag.
pub(crate) fn pause_flag(
    text_rva: u32,
    text: &[u8],
    pdata: &[u8],
    writable: &dyn Fn(u32) -> bool,
) -> Option<u32> {
    let has = |code: &[u8], what: &[u8]| code.windows(what.len()).any(|w| w == what);
    let mut found = None;
    for entry in pdata.as_chunks::<12>().0 {
        let rva = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap());
        let (Some(begin), Some(end)) = (
            rva(0).checked_sub(text_rva),
            rva(4).checked_sub(text_rva),
        ) else {
            continue;
        };
        let Some(code) = text.get(begin as usize..end as usize) else {
            continue;
        };
        if !has(code, &NULL_WRITE) || !has(code, &COUNTDOWN) {
            continue;
        }
        let Some(flag) = pause_in(rva(0), code, writable) else {
            continue;
        };
        if found.replace(flag).is_some() {
            return None;
        }
    }
    found
}

/// The one writable byte the function at `rva` (`code`) tests as a pause:
/// `8A /r` rip-relative into al, cl, dl or bl, then `test r8, 1`, then
/// `je`, with `mov ebp, 30` within 16 bytes of the set path, and no
/// `mov byte ptr [rip+disp32], 0` of it in the function.
fn pause_in(rva: u32, code: &[u8], writable: &dyn Fn(u32) -> bool) -> Option<u32> {
    let target = |at: usize, len: usize| {
        let disp = i32::from_le_bytes(code[at + 2..at + 6].try_into().unwrap());
        (rva + (at + len) as u32).wrapping_add_signed(disp)
    };
    // `C6 05 disp32 00`: the function clears that byte itself.
    let cleared: Vec<u32> = (0..code.len().saturating_sub(7))
        .filter(|&at| code[at..at + 2] == [0xC6, 0x05] && code[at + 6] == 0)
        .map(|at| target(at, 7))
        .collect();
    let mut pause = None;
    for at in 0..code.len().saturating_sub(6) {
        let (op, modrm) = (code[at], code[at + 1]);
        if op != 0x8A || modrm & 0xC7 != 0x05 || modrm >> 3 & 7 > 3 {
            continue;
        }
        let reg = modrm >> 3 & 7;
        let rest = &code[at + 6..];
        let test: &[u8] = if reg == 0 { &[0xA8, 0x01] } else { &[0xF6, 0xC0 | reg, 0x01] };
        let Some(rest) = rest.strip_prefix(test) else {
            continue;
        };
        let set_path = match rest {
            [0x74, _, set @ ..] => set,
            [0x0F, 0x84, _, _, _, _, set @ ..] => set,
            _ => continue,
        };
        let flag = target(at, 6);
        let restarts = set_path[..set_path.len().min(16)].windows(5).any(|w| w == COUNTDOWN);
        if !restarts || !writable(flag) || cleared.contains(&flag) {
            continue;
        }
        if pause.replace(flag).is_some_and(|p| p != flag) {
            return None;
        }
    }
    pause
}

/// Sets the watchdog's pause flag in the image at `base` twice a second if
/// `VICTORY_NO_WATCHDOG` is on; says which byte, or that none was found.
#[cfg(windows)]
pub(crate) fn pause(base: usize, info: &victory_pe::ImageInfo) {
    if std::env::var_os("VICTORY_NO_WATCHDOG").is_none_or(|v| v == "0") {
        return;
    }
    const WRITE: u32 = 0x8000_0000;
    let section = |name: &str| info.sections.iter().find(|s| s.name == name);
    // SAFETY: the sections of the mapped image, readable for their size.
    let bytes = |s: &victory_pe::SectionInfo| unsafe {
        std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
    };
    let writable = |rva: u32| {
        info.sections.iter().any(|s| {
            s.characteristics & WRITE != 0 && (s.rva..s.rva + s.virtual_size).contains(&rva)
        })
    };
    // shortcut: code in `.text` and functions in `.pdata`, as the title's
    // images have them; read the exception directory if a build differs.
    let flag = match (section(".text"), section(".pdata")) {
        (Some(text), Some(pdata)) => pause_flag(text.rva, bytes(text), bytes(pdata), &writable),
        _ => None,
    };
    let Some(flag) = flag else {
        eprintln!("VIctory: VICTORY_NO_WATCHDOG: no title watchdog found; it stays on");
        return;
    };
    eprintln!("VIctory: title watchdog paused (its pause flag at title+{flag:#x}); a real hang now hangs");
    let at = base + flag as usize;
    std::thread::spawn(move || {
        loop {
            let at = at as *mut u8;
            // SAFETY: a byte of writable title data, found above.
            unsafe { at.write_volatile(at.read_volatile() | 1) };
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::pause_flag;

    /// The watchdog's shape (Series 1.0.2.1, `+0x2215a60`): a quit flag
    /// tested with `jne` at the start, a one-shot reset byte the function
    /// clears, the pause flag, and the fault. Then a function at 0x1100
    /// that only writes to 0. `countdown` leaves out every `mov ebp, 30`.
    fn image(countdown: bool) -> (Vec<u8>, Vec<u8>) {
        const QUIT: u32 = 0x9010;
        const RESET: u32 = 0x9001;
        const PAUSE: u32 = 0x9000;
        let mut text = Vec::new();
        let rip = |text: &Vec<u8>, len: usize, flag: u32| {
            (flag as i64 - (0x1000 + (text.len() + len) as i64)) as i32
        };
        let load = |text: &mut Vec<u8>, reg: u8, flag: u32| {
            let disp = rip(text, 6, flag);
            text.extend([0x8A, 0x05 | reg << 3]);
            text.extend(disp.to_le_bytes());
            text.extend(if reg == 0 { vec![0xA8, 0x01] } else { vec![0xF6, 0xC0 | reg, 0x01] });
        };
        let restart = |text: &mut Vec<u8>| {
            if countdown {
                text.extend([0xBD, 0x1E, 0, 0, 0]);
            } else {
                text.extend([0x90; 5]);
            }
        };
        // Quit: mov al, [QUIT]; test al, 1; jne +0; mov ebp, 30 (the
        // countdown's start, not a restart on a set flag).
        load(&mut text, 0, QUIT);
        text.extend([0x75, 0x00]);
        restart(&mut text);
        // Reset: mov cl, [RESET]; test cl, 1; je +12; mov ebp, 30;
        // mov byte ptr [RESET], 0.
        load(&mut text, 1, RESET);
        text.extend([0x74, 0x0C]);
        restart(&mut text);
        let disp = rip(&text, 7, RESET);
        text.extend([0xC6, 0x05]);
        text.extend(disp.to_le_bytes());
        text.push(0);
        // Pause: mov cl, [PAUSE]; test cl, 1; je +5; mov ebp, 30.
        load(&mut text, 1, PAUSE);
        text.extend([0x74, 0x05]);
        restart(&mut text);
        text.extend([0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D, 0xC3]);
        text.resize(0x100, 0xCC);
        text.extend([0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D, 0xC3]);
        text.resize(0x200, 0xCC);
        let mut pdata = Vec::new();
        for (begin, end) in [(0x1000u32, 0x1080u32), (0x1100, 0x1180)] {
            for v in [begin, end, 0] {
                pdata.extend(v.to_le_bytes());
            }
        }
        (text, pdata)
    }

    #[test]
    fn the_watchdogs_pause_flag_is_found_in_its_code() {
        // Given the title's code: a watchdog with quit, one-shot reset and pause bytes, and another function that writes to 0
        let (text, pdata) = image(true);
        let data = |rva: u32| (0x9000..0xA000).contains(&rva);
        // When the pause flag is searched for
        // Then it is the byte whose set path restarts the countdown and that the watchdog never clears, not the quit flag or the reset byte
        assert_eq!(pause_flag(0x1000, &text, &pdata, &data), Some(0x9000));
        // And a byte outside title data is not taken for it
        assert_eq!(pause_flag(0x1000, &text, &pdata, &|_| false), None);
    }

    #[test]
    fn no_countdown_no_watchdog() {
        // Given code where nothing counts down 30 seconds
        let (text, pdata) = image(false);
        // When the pause flag is searched for
        // Then none is found, so nothing of the title's is written
        assert_eq!(pause_flag(0x1000, &text, &pdata, &|_| true), None);
    }
}
