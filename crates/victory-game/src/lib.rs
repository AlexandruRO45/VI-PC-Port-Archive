//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod sgd5;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Boot waits that never end under VIctory, released by a hook.
    pub boot_gates: &'static [BootGate],
    /// Code changed before the title runs.
    pub patches: &'static [CodePatch],
}

/// Bytes at title+`rva` replaced before the title runs; skipped (with a
/// warning) unless the image holds `original` there.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub what: &'static str,
    pub rva: usize,
    pub original: &'static [u8],
    pub replacement: &'static [u8],
}

/// A wait in the title's boot state machine for a flag that something we do
/// not yet emulate sets. While the u32 at `state_rva` equals `state`, the
/// hook writes 1 to the u32 at `flag_rva` once it is still 0 after
/// `after_ms`. A stopgap until whatever sets the flag on a console works.
#[derive(Debug, Clone, Copy)]
pub struct BootGate {
    pub what: &'static str,
    pub state_rva: usize,
    pub state: u32,
    pub flag_rva: usize,
    pub after_ms: u64,
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "930.048.020 vb_sub_story (Series X|S)",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    boot_gates: &[BootGate {
        // Game state 3 polls (0x1421b7089, 33 ms sleeps) the phase signal at
        // 0x1478ac9c8 until phase 4's done stamp (+4*0x50+0x18) is set. On a
        // console two flow methods set it (0x1427ed3a0, 0x142355d40) through
        // 0x145862370; neither runs under VIctory yet. Setting it moves the
        // state machine 3 -> 6 -> 0xd and the front end appears.
        what: "game init phase 4",
        state_rva: 0x98f_828c,
        state: 3,
        flag_rva: 0x78a_cb20,
        after_ms: 0,
    }],
    patches: &[CodePatch {
        // 0x142234800 picks the alert to show: 0xf12ffbe6, "controller
        // disconnected / connect a controller to play", when the pad
        // manager (0x149ab3048, method +0x10 through 0x145c8f8f0) reports
        // no engaged controller. With the boot flow above skipped none is
        // ever engaged at boot, so the alert covered the front end first.
        // The keyboard's stand-in pad cannot be unplugged; never raise it.
        what: "no controller-disconnected alert",
        rva: 0x223_4849,
        // call 0x145c8f8f0
        original: &[0xe8, 0xa2, 0xb0, 0xa5, 0x03],
        // xor eax, eax; nop dword [rax]
        replacement: &[0x31, 0xc0, 0x0f, 0x1f, 0x00],
    },
    // The hang watchdog (thread 0x142215a60) ends the game (a write to
    // address 0, code 0x4d8bd421) when a watched thread's heartbeat is 300
    // units old or the global one stood still for 30 one-second checks.
    // Loads under VIctory on a PC GPU can run past that; never end it.
    CodePatch {
        what: "watchdog: stalled thread",
        rva: 0x221_5bdc,
        // jae 0x142215c0c
        original: &[0x73, 0x2e],
        replacement: &[0x90, 0x90],
    },
    CodePatch {
        what: "watchdog: global heartbeat",
        rva: 0x221_5c70,
        // je 0x142215c76
        original: &[0x74, 0x04],
        replacement: &[0x90, 0x90],
    },
    CodePatch {
        what: "watchdog: global heartbeat (second loop)",
        rva: 0x221_5d84,
        // je 0x142215d8a
        original: &[0x74, 0x04],
        replacement: &[0x90, 0x90],
    }],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}
