//! Everything specific to Grand Theft Auto VI: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod cityhash;
pub mod pipelines;
pub mod sgd5;
pub mod shaderpack;

/// A specific build of the Grand Theft Auto VI executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// RPF9 archive the title needs during startup, relative to its executable.
    pub startup_archive: &'static str,
    /// Where the title stops itself on purpose (an assert, its hang
    /// watchdog), by RVA, and what to tell the player: the crash report
    /// names the cause instead of only the address.
    pub title_stops: &'static [(u32, &'static str)],
}

/// Executables identified from a local package.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Series 1.0.2.1",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    startup_archive: "appdata0.rpf",
    title_stops: &[
        (
            0x23cf683,
            "the title's own hang watchdog: its main loop did not tick for 30 s (a slow phase such as a cold shader cache or a long load, or a real hang); see #3624",
        ),
        (
            0x2215c35,
            "the title's own hang watchdog: its main loop did not tick for 30 s (a slow phase such as a cold shader cache or a long load, or a real hang); see #3624",
        ),
        (
            0x1ce6e13,
            "the title could not mount a game archive: check that the dump is complete and that no other program (a downloader) still has its files open; see #2613",
        ),
        (
            0x2219650,
            "the title ran out of one of its memory pools: a render scale or resolution above what the console profile uses (on Series S, above 2/3); see #3901",
        ),
    ],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}
