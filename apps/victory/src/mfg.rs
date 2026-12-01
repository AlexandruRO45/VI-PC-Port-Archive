//! MFG Unlocker, someone else's mod (github.com/dashdogy/MFG-Unlocker, MIT): installing it,
//! checking it, removing it and saying where it stands (`victory mfg status|install|remove`).
//!
//! Stages 2 and 3 of docs/MFG-INTEGRATION-PLAN.md. Installing only puts the pinned, checked
//! file in `%LOCALAPPDATA%\victory\mfg-unlocker`; it never turns the mod on. A start loads it
//! ([`load_if_enabled`]) only with `VICTORY_MFG_UNLOCKER=1` **and** every condition of the plan
//! holding ([`gate`]). Without `VICTORY_MFG_UNLOCKER=1` nothing here runs at all, and the start
//! is what it was before.
//!
//! The release is pinned ([`PINNED`]). The download is checked by the fetch script (the zip's
//! and the DLL's SHA-256) and the file is checked again here afterwards, with Windows' own
//! SHA-256 (CNG). A file that does not match is reported as unverified and never counted as
//! installed.

use std::collections::BTreeMap;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// The release Foxhound accepts.
pub struct Pinned {
    pub version: &'static str,
    /// SHA-256 of `MFGUnlocker.dll` in that release (upper-case hex).
    pub dll_sha256: &'static str,
    /// SHA-256 of the release zip (the fetch script checks it).
    pub zip_sha256: &'static str,
    pub url: &'static str,
}

/// MFG Unlocker v1.7.2: the values its author published (SHA256SUMS.txt); the same as in
/// scripts/get-mfg-unlocker.ps1 (a test checks they agree).
pub const PINNED: Pinned = Pinned {
    version: "1.7.2",
    dll_sha256: "A9B1C01727FA72763BEF8F604E44EC165CE1C98272DE00719572B766A11CF28F",
    zip_sha256: "E002D624E3E7BA5CEDAB7211043C096FE8F555C30FF43500235A0686C7893F22",
    url: "https://github.com/dashdogy/MFG-Unlocker/releases/download/v1.7.2/MFGUnlocker-v1.7.2.zip",
};

/// The mod's file, under its own name.
pub const DLL: &str = "MFGUnlocker.dll";

/// What the fetch script keeps beside the DLL, and the files Foxhound itself writes there:
/// all of it goes on `remove`. (`declined` is VIctory-NVIDIA's and is left alone.)
const OURS: &[&str] = &[
    DLL,
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "NOTICE.md",
    "NOTICE.txt",
    "README.md",
    "README.txt",
    "last-run.json",
    "frame-generation.json",
    "MFGUnlocker.dll.part",
    "MFGUnlocker-v1.7.2.zip.part",
];

/// `scripts\get-mfg-unlocker.ps1`, run by Windows PowerShell.
const FETCH: &str = include_str!("../../../scripts/get-mfg-unlocker.ps1");

/// `%LOCALAPPDATA%\victory\mfg-unlocker`.
pub fn home() -> Result<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set")?;
    Ok(PathBuf::from(local).join("victory").join("mfg-unlocker"))
}

/// SHA-256 of `data`, upper-case hex, by Windows' CNG.
pub fn sha256_hex(data: &[u8]) -> Result<String> {
    use windows_sys::Win32::Security::Cryptography::{BCRYPT_SHA256_ALG_HANDLE, BCryptHash};
    let len = u32::try_from(data.len()).context("a file over 4 GB is not MFG Unlocker")?;
    let mut digest = [0u8; 32];
    // SAFETY: input and output buffers of the given lengths; the pseudo-handle needs no opening.
    let status = unsafe {
        BCryptHash(
            BCRYPT_SHA256_ALG_HANDLE,
            std::ptr::null(),
            0,
            data.as_ptr(),
            len,
            digest.as_mut_ptr(),
            32,
        )
    };
    anyhow::ensure!(
        status == 0,
        "Windows' SHA-256 failed (NTSTATUS 0x{:08X})",
        status as u32
    );
    Ok(digest.iter().map(|b| format!("{b:02X}")).collect())
}

/// Why a file was not accepted.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    Missing,
    NotAFile,
    /// A symbolic link or other reparse point: the file checked must be the file loaded.
    Link,
    Empty,
    WrongHash {
        found: String,
    },
    Unreadable(String),
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => write!(f, "not there"),
            Self::NotAFile => write!(f, "not a file"),
            Self::Link => write!(f, "a link, not the file itself"),
            Self::Empty => write!(f, "empty"),
            Self::WrongHash { found } => {
                write!(f, "SHA-256 {found} is not the v{} file's", PINNED.version)
            }
            Self::Unreadable(e) => write!(f, "cannot be read ({e})"),
        }
    }
}

/// A file whose SHA-256 was the expected one when read.
#[derive(Debug)]
pub struct Verified {
    pub size: u64,
}

/// Checks `path` against `expected` (upper- or lower-case hex). The file is read while
/// others may only read it, so it cannot be written in the middle of the check.
pub fn verify_against(path: &Path, expected: &str) -> Result<Verified, Refused> {
    open_verified(path, expected).map(|(_, verified)| verified)
}

/// As [`verify_against`], and the file stays open (others may only read it) for as long as the
/// returned handle lives: what is loaded while it is held is what was checked.
fn open_verified(path: &Path, expected: &str) -> Result<(std::fs::File, Verified), Refused> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(Refused::Missing),
        Err(e) => return Err(Refused::Unreadable(e.to_string())),
    };
    if meta.file_type().is_symlink() || is_reparse_point(&meta) {
        return Err(Refused::Link);
    }
    if !meta.is_file() {
        return Err(Refused::NotAFile);
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .map_err(|e| Refused::Unreadable(e.to_string()))?;
    let mut data = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut data)
        .map_err(|e| Refused::Unreadable(e.to_string()))?;
    if data.is_empty() {
        return Err(Refused::Empty);
    }
    let found = sha256_hex(&data).map_err(|e| Refused::Unreadable(e.to_string()))?;
    if !found.eq_ignore_ascii_case(expected) {
        return Err(Refused::WrongHash { found });
    }
    Ok((
        file,
        Verified {
            size: data.len() as u64,
        },
    ))
}

fn is_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

/// Where the mod stands in a folder.
#[derive(Debug, PartialEq, Eq)]
pub enum State {
    NotInstalled,
    /// The pinned file, checked.
    Verified {
        size: u64,
    },
    /// A file is there and is not the pinned one (or cannot be read): never to be loaded.
    Unverified(Refused),
}

/// The state of `dir` against the pinned DLL.
pub fn state(dir: &Path) -> State {
    state_against(dir, PINNED.dll_sha256)
}

fn state_against(dir: &Path, expected: &str) -> State {
    match verify_against(&dir.join(DLL), expected) {
        Ok(v) => State::Verified { size: v.size },
        Err(Refused::Missing) => State::NotInstalled,
        Err(why) => State::Unverified(why),
    }
}

/// The mod's own files beside a program (`RTXMFG-*`: its settings and logs).
pub fn mod_files(beside: &Path) -> Vec<PathBuf> {
    let Ok(listed) = std::fs::read_dir(beside) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = listed
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().is_some_and(|n| {
                    n.to_string_lossy()
                        .to_ascii_uppercase()
                        .starts_with("RTXMFG")
                })
        })
        .collect();
    files.sort();
    files
}

/// This program's folder: where the mod writes its own files.
fn program_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(Path::to_path_buf)
}

/// The status lines `victory mfg status` prints.
pub fn status_lines(dir: &Path, beside: Option<&Path>) -> Vec<String> {
    let mut lines = vec![
        "MFG Unlocker: a third-party mod (github.com/dashdogy/MFG-Unlocker, MIT), experimental, not supported by NVIDIA or Foxhound.".to_owned(),
        format!("folder       {}", dir.display()),
        format!("pinned       v{}, SHA-256 {}", PINNED.version, PINNED.dll_sha256),
        format!("release      {} (zip SHA-256 {})", PINNED.url, PINNED.zip_sha256),
    ];
    lines.push(match state(dir) {
        State::NotInstalled => "state        not installed (`victory mfg install` downloads it after asking)".to_owned(),
        State::Verified { size } => format!("state        installed, verified ({:.1} MB)", size as f64 / 1_048_576.0),
        State::Unverified(why) => format!("state        UNVERIFIED: {DLL} is {why}; it will never be loaded (`victory mfg remove`, then install)"),
    });
    lines.push("loading      off by default; only with VICTORY_MFG_UNLOCKER=1, DLSS Frame Generation on and every check passed".to_owned());
    if let Some(beside) = beside {
        let files = mod_files(beside);
        if !files.is_empty() {
            lines.push(format!(
                "mod's files  {} RTXMFG-* file(s) beside victory.exe (its own settings and logs)",
                files.len()
            ));
        }
    }
    lines
}

/// Where the download comes from.
#[derive(Clone, Debug)]
pub enum Source {
    /// The release's GitHub address ([`PINNED`]), or another address serving the same zip.
    Download { url: Option<String> },
    /// A zip already on this PC (it must be the pinned zip).
    Package(PathBuf),
}

/// What `install` did.
#[derive(Debug, PartialEq, Eq)]
pub enum Installed {
    /// The pinned file was there already: nothing downloaded.
    AlreadyThere,
    /// Fetched and checked.
    Fetched,
}

/// Installs the pinned release into `dir` (the user already agreed). Does not load or enable it.
pub fn install(dir: &Path, source: &Source) -> Result<Installed> {
    install_against(dir, source, PINNED.dll_sha256)
}

fn install_against(dir: &Path, source: &Source, expected: &str) -> Result<Installed> {
    if verify_against(&dir.join(DLL), expected).is_ok() {
        return Ok(Installed::AlreadyThere);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let output = run_fetch(dir, source)?;
    for line in String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        println!("  {}", line.trim_end());
    }
    if !output.status.success() {
        bail!("MFG Unlocker was not installed: {}", script_error(&output));
    }
    // The script checked it; checked again here, by this program.
    verify_against(&dir.join(DLL), expected).map_err(|why| {
        anyhow::anyhow!("MFG Unlocker was not installed: {DLL} arrived but is {why}")
    })?;
    Ok(Installed::Fetched)
}

/// What the fetch script wrote on failure: the tools' own messages (curl's) and the reason it
/// threw, without PowerShell's position lines; else its exit code.
fn script_error(output: &std::process::Output) -> String {
    let err = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = err
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty() && !l.starts_with("At ") && !l.starts_with('+') && !l.starts_with('~')
        })
        .collect();
    if lines.is_empty() {
        format!(
            "the fetch script ended with code {:?}",
            output.status.code()
        )
    } else {
        lines.join("; ")
    }
}

fn run_fetch(dir: &Path, source: &Source) -> Result<std::process::Output> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let script = std::env::temp_dir().join(format!(
        "victory-get-mfg-{}-{nonce}.ps1",
        std::process::id()
    ));
    std::fs::write(&script, FETCH).with_context(|| format!("writing {}", script.display()))?;
    let mut command = std::process::Command::new("powershell.exe");
    command
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script)
        .arg("-To")
        .arg(dir);
    match source {
        Source::Download { url: Some(url) } => {
            command.arg("-Url").arg(url);
        }
        Source::Download { url: None } => {}
        Source::Package(zip) => {
            command.arg("-Package").arg(zip);
        }
    }
    let output = command
        .stdin(std::process::Stdio::null())
        .output()
        .context("starting Windows PowerShell");
    let _ = std::fs::remove_file(&script);
    output
}

/// What `remove` did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Removed {
    pub files: Vec<PathBuf>,
    pub folder_removed: bool,
    pub mod_files: Vec<PathBuf>,
}

/// Removes MFG Unlocker from `dir`: the DLL, the licence and notice files kept with it, and
/// what Foxhound wrote there. Other files stay (and so does the folder then). With
/// `mod_files_beside`, also the mod's own `RTXMFG-*` files in that folder.
pub fn remove(dir: &Path, mod_files_beside: Option<&Path>) -> Result<Removed> {
    let mut removed = Removed::default();
    for name in OURS {
        let path = dir.join(name);
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if !meta.is_dir() => {
                std::fs::remove_file(&path)
                    .with_context(|| format!("removing {}", path.display()))?;
                removed.files.push(path);
            }
            _ => {}
        }
    }
    if std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_none()) {
        std::fs::remove_dir(dir).with_context(|| format!("removing {}", dir.display()))?;
        removed.folder_removed = true;
    }
    if let Some(beside) = mod_files_beside {
        for path in mod_files(beside) {
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
            removed.mod_files.push(path);
        }
    }
    Ok(removed)
}

/// What the user is told before agreeing to a download.
const DISCLOSURE: &[&str] = &[
    "MFG Unlocker is a third-party mod (github.com/dashdogy/MFG-Unlocker, MIT licence), not made or",
    "supported by NVIDIA or by Foxhound. It is EXPERIMENTAL: it makes the game process see another GPU",
    "name and changes NVIDIA's frame generation in memory, and it may crash or freeze the game.",
    "",
    "This downloads release v1.7.2 (about 5 MB) from GitHub, checks it against the SHA-256 its author",
    "published, and keeps it in %LOCALAPPDATA%\\victory\\mfg-unlocker. It does not turn the mod on: a",
    "start loads it only with VICTORY_MFG_UNLOCKER=1 and DLSS Frame Generation on. `victory mfg remove`",
    "takes it away again.",
];

/// A yes to the question: `y` or `yes`, any case. Anything else, an empty line included, is no.
pub fn agreed(answer: &str) -> bool {
    matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// `victory mfg status`.
pub fn cmd_status() -> Result<()> {
    let dir = home()?;
    for line in status_lines(&dir, program_dir().as_deref()) {
        println!("{line}");
    }
    Ok(())
}

/// `victory mfg install`: asks first (default no) unless `yes`; never without a terminal or `--yes`.
pub fn cmd_install(yes: bool, from: Option<PathBuf>) -> Result<()> {
    let dir = home()?;
    if let State::Verified { .. } = state(&dir) {
        println!(
            "MFG Unlocker v{} is already installed and verified in {}. Nothing downloaded.",
            PINNED.version,
            dir.display()
        );
        return Ok(());
    }
    if !yes {
        for line in DISCLOSURE {
            println!("{line}");
        }
        if !std::io::stdin().is_terminal() {
            bail!(
                "not installed: no answer can be asked here (run it in a console, or pass --yes after reading the above)"
            );
        }
        print!(
            "Download and install MFG Unlocker v{}? [y/N] ",
            PINNED.version
        );
        let _ = std::io::stdout().flush();
        let mut answer = String::new();
        let _ = std::io::stdin().read_line(&mut answer);
        if !agreed(&answer) {
            println!("Not installed. Nothing was downloaded.");
            return Ok(());
        }
    }
    let source = match from {
        Some(zip) => Source::Package(zip),
        None => Source::Download { url: None },
    };
    match install(&dir, &source)? {
        Installed::AlreadyThere => println!(
            "MFG Unlocker v{} was already there and verified.",
            PINNED.version
        ),
        Installed::Fetched => println!(
            "MFG Unlocker v{} installed and verified. It is not turned on.",
            PINNED.version
        ),
    }
    Ok(())
}

/// `victory mfg remove`; with `mod_files`, the mod's `RTXMFG-*` files beside victory.exe too
/// (asked first unless `yes`: they are the mod's settings and logs).
pub fn cmd_remove(mod_files_too: bool, yes: bool) -> Result<()> {
    let dir = home()?;
    let beside = program_dir();
    let mut take_mod_files = None;
    if mod_files_too && let Some(beside) = beside.as_deref() {
        let files = mod_files(beside);
        if !files.is_empty() {
            for f in &files {
                println!("  {}", f.display());
            }
            let ok = yes || {
                print!(
                    "Delete these {} file(s) of the mod's own? [y/N] ",
                    files.len()
                );
                let _ = std::io::stdout().flush();
                let mut answer = String::new();
                std::io::stdin().is_terminal()
                    && std::io::stdin().read_line(&mut answer).is_ok()
                    && agreed(&answer)
            };
            if ok {
                take_mod_files = Some(beside);
            } else {
                println!("The mod's own files are kept.");
            }
        }
    }
    let removed = remove(&dir, take_mod_files)?;
    if removed.files.is_empty() && removed.mod_files.is_empty() {
        println!(
            "MFG Unlocker is not installed in {}: nothing removed.",
            dir.display()
        );
    }
    for f in removed.files.iter().chain(&removed.mod_files) {
        println!("removed  {}", f.display());
    }
    if removed.folder_removed {
        println!("removed  {} (empty)", dir.display());
    }
    if !mod_files_too && let Some(beside) = beside.as_deref() {
        let left = mod_files(beside).len();
        if left > 0 {
            println!(
                "{left} RTXMFG-* file(s) of the mod's own are beside victory.exe; `victory mfg remove --mod-files` deletes them."
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Loading (stage 3): only when every condition holds, before Streamline and the D3D12 device.
// ---------------------------------------------------------------------------------------------

use victory_hle::adapter_id::{self, Architecture, Kind, PciId, RealAdapter};

/// What a start asks for, read from its environment as the layer reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Request {
    /// `VICTORY_MFG_UNLOCKER=1`: the user turned the mod on. Off (unset) by default.
    pub enabled: bool,
    /// `VICTORY_DLSS=1`.
    pub dlss: bool,
    /// `VICTORY_FRAMEGEN=1`: DLSS Frame Generation.
    pub framegen: bool,
    /// `VICTORY_FSR_FRAMEGEN=1`: AMD's frame generation chosen instead.
    pub fsr_framegen: bool,
    /// `VICTORY_THIN=1` or `VICTORY_ASYNC_SUBMIT=1`: without the line of submissions the layer
    /// does not start frame generation at all.
    pub line: bool,
    /// `VICTORY_STREAMLINE_DIR` (or the layer's default).
    pub streamline_dir: PathBuf,
    /// `VICTORY_ADAPTER`: the card chosen by its name, which the mod changes.
    pub adapter_named: Option<String>,
    /// `VICTORY_FRAMEGEN_FRAMES` as given: frames shown for each rendered one (2 when unset).
    pub frames: Option<String>,
}

/// The multipliers MFG Unlocker is asked for: 2x to 6x (its documented range on RTX 30).
pub const MULTIPLIERS: std::ops::RangeInclusive<u32> = 2..=6;

impl Request {
    /// The multiplier asked for: 2 when `VICTORY_FRAMEGEN_FRAMES` is unset or empty, else its
    /// value if it is 2 to 6; anything else is refused, not guessed.
    pub fn multiplier(&self) -> Result<u32, Refusal> {
        match self.frames.as_deref().map(str::trim) {
            None | Some("") => Ok(2),
            Some(v) => v
                .parse::<u32>()
                .ok()
                .filter(|n| MULTIPLIERS.contains(n))
                .ok_or_else(|| Refusal::BadMultiplier(v.to_owned())),
        }
    }
}

impl Request {
    pub fn from_env() -> Self {
        Self::from_vars(|n| std::env::var(n).ok())
    }

    /// The request from variables looked up by `var`.
    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        // As `streamline::Asked::from_env` and `fsr::asked_from_env` read them...
        let on = |n: &str| var(n).is_some_and(|v| v.trim() == "1");
        // ...and as `streamline::line_asked` does (exactly "1").
        let exact = |n: &str| var(n).is_some_and(|v| v == "1");
        Self {
            enabled: on("VICTORY_MFG_UNLOCKER"),
            dlss: on("VICTORY_DLSS"),
            framegen: on("VICTORY_FRAMEGEN"),
            fsr_framegen: on("VICTORY_FSR_FRAMEGEN"),
            line: exact("VICTORY_THIN") || exact("VICTORY_ASYNC_SUBMIT"),
            streamline_dir: var("VICTORY_STREAMLINE_DIR").map_or_else(
                || PathBuf::from(victory_hle::streamline::DEFAULT_DIR),
                PathBuf::from,
            ),
            adapter_named: var("VICTORY_ADAPTER").filter(|v| !v.trim().is_empty()),
            frames: var("VICTORY_FRAMEGEN_FRAMES"),
        }
    }
}

/// Why the mod is not loaded. Every one is said on the console and in the log.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    /// 1. `VICTORY_MFG_UNLOCKER=1` is not set (the default): nothing is said.
    NotEnabled,
    /// 2. DLSS Frame Generation is not on (DLSS off, frame generation off, or FSR 3 chosen).
    NoDlss,
    NoFrameGeneration,
    FsrChosen,
    /// 3. No line of submissions: the layer would not start frame generation.
    NoSubmissionLine,
    /// 4. Streamline's `sl.interposer.dll` missing or not signed by NVIDIA.
    Streamline(String),
    /// 5. The real card (by PCI ID) is not an RTX 20 or 30.
    NoAdapter,
    NotNvidia(PciId),
    NotRtx(PciId),
    UnknownNvidia(PciId),
    NvidiaOffersFrameGeneration(PciId, Architecture),
    /// 6. `VICTORY_ADAPTER` picks the card by name, which the mod changes.
    AdapterNamed(String),
    /// 7. Hardware-accelerated GPU scheduling off, or not known.
    HagsOff,
    HagsUnknown,
    /// 8. The DLL is not the pinned, checked file (or the folder cannot be found).
    Dll(Refused),
    NoHome(String),
    /// `VICTORY_FRAMEGEN_FRAMES` is not 2 to 6.
    BadMultiplier(String),
    /// The mod's settings beside victory.exe could not be set to the multiplier asked for.
    SettingsNotWritable(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotEnabled => write!(f, "MFG UNLOCKER is off (VICTORY_MFG_UNLOCKER is not 1)"),
            Self::NoDlss => write!(
                f,
                "DLSS is off (VICTORY_DLSS is not 1); the mod only serves DLSS Frame Generation"
            ),
            Self::NoFrameGeneration => {
                write!(
                    f,
                    "DLSS Frame Generation is off (VICTORY_FRAMEGEN is not 1); the mod is never loaded without it"
                )
            }
            Self::FsrChosen => write!(
                f,
                "AMD FSR 3 frame generation is chosen (VICTORY_FSR_FRAMEGEN=1), not DLSS's"
            ),
            Self::NoSubmissionLine => write!(
                f,
                "DLSS Frame Generation needs the line of submissions (VICTORY_THIN=1 or VICTORY_ASYNC_SUBMIT=1), so it would not start"
            ),
            Self::Streamline(why) => write!(f, "Streamline is not ready: {why}"),
            Self::NoAdapter => write!(f, "no hardware graphics card was found"),
            Self::NotNvidia(id) => write!(f, "the card [{id}] is not an NVIDIA card"),
            Self::NotRtx(id) => write!(f, "the card [{id}] is not an NVIDIA RTX card (no DLSS)"),
            Self::UnknownNvidia(id) => {
                write!(
                    f,
                    "the card [{id}] is not a known NVIDIA RTX 20 or 30 card (refused rather than guessed)"
                )
            }
            Self::NvidiaOffersFrameGeneration(id, arch) => write!(
                f,
                "the card [{id}] is an RTX {}: NVIDIA's own DLSS Frame Generation runs on it, the mod is for RTX 20 and 30 only",
                arch.series()
            ),
            Self::AdapterNamed(name) => write!(
                f,
                "VICTORY_ADAPTER={name} picks the card by its name, which the mod changes; unset it to use the mod"
            ),
            Self::HagsOff => write!(
                f,
                "hardware-accelerated GPU scheduling is off (Windows Settings > Display > Graphics); DLSS Frame Generation needs it"
            ),
            Self::HagsUnknown => {
                write!(
                    f,
                    "whether hardware-accelerated GPU scheduling is on could not be read (HwSchMode); refused rather than guessed"
                )
            }
            Self::Dll(why) => write!(f, "{DLL} is {why} (`victory mfg status`)"),
            Self::NoHome(why) => write!(f, "its folder is not known: {why}"),
            Self::BadMultiplier(v) => write!(
                f,
                "VICTORY_FRAMEGEN_FRAMES={v} is not a multiplier the mod is asked for (2 to 6)"
            ),
            Self::SettingsNotWritable(why) => write!(
                f,
                "the mod's settings beside victory.exe could not be set, so its multiplier could not be guaranteed: {why}"
            ),
        }
    }
}

/// What [`gate`] needs to know of this PC; a stand-in in the tests.
pub trait Probe {
    /// The card the host device will be made on, as recorded before any mod was loaded.
    fn host_adapter(&self) -> Option<RealAdapter>;
    /// Hardware-accelerated GPU scheduling: on, off, or not known.
    fn hags(&self) -> Option<bool>;
    /// `sl.interposer.dll` in `dir`, signed by NVIDIA.
    fn interposer(&self, dir: &Path) -> Result<(), String>;
}

/// Conditions 1 to 7 of the plan (§6), in that order of cost; the 8th, the DLL's own check,
/// is made where it is loaded ([`load_verified`]), on the very file loaded. `Ok`: the real card.
pub fn gate(request: &Request, probe: &impl Probe) -> Result<RealAdapter, Refusal> {
    if !request.enabled {
        return Err(Refusal::NotEnabled);
    }
    if request.fsr_framegen {
        return Err(Refusal::FsrChosen);
    }
    if !request.dlss {
        return Err(Refusal::NoDlss);
    }
    if !request.framegen {
        return Err(Refusal::NoFrameGeneration);
    }
    if !request.line {
        return Err(Refusal::NoSubmissionLine);
    }
    request.multiplier()?;
    if let Some(name) = &request.adapter_named {
        return Err(Refusal::AdapterNamed(name.clone()));
    }
    let card = probe.host_adapter().ok_or(Refusal::NoAdapter)?;
    card_allowed(&card)?;
    match probe.hags() {
        Some(true) => {}
        Some(false) => return Err(Refusal::HagsOff),
        None => return Err(Refusal::HagsUnknown),
    }
    probe
        .interposer(&request.streamline_dir)
        .map_err(Refusal::Streamline)?;
    Ok(card)
}

/// Condition 5: an RTX 20 or 30, by PCI ID (never by name).
fn card_allowed(card: &RealAdapter) -> Result<(), Refusal> {
    match card.kind() {
        Kind::Rtx {
            arch: Architecture::Turing | Architecture::Ampere,
            ..
        } => Ok(()),
        Kind::Rtx { arch, .. } => Err(Refusal::NvidiaOffersFrameGeneration(card.id, arch)),
        Kind::NvidiaNotRtx { .. } => Err(Refusal::NotRtx(card.id)),
        Kind::NvidiaUnknown => Err(Refusal::UnknownNvidia(card.id)),
        Kind::NotNvidia(_) => Err(Refusal::NotNvidia(card.id)),
    }
}

// ---------------------------------------------------------------------------------------------
// Stage 4b: what the mod can do here (the probe), and what games have shown (the history).
// ---------------------------------------------------------------------------------------------

/// What a probe result, and the frames a game showed, belong to: the card, its driver,
/// Streamline's frame-generation plugin and the mod. Any change: probe again, and earlier
/// results no longer count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    /// `10DE:2486` and the board's subsystem and revision.
    pub card: String,
    /// The graphics driver's version ("32.0.16.2140"), or "unknown".
    pub driver: String,
    /// `sl.dlss_g.dll`: its file version and the start of its SHA-256, or "missing".
    pub streamline: String,
    /// MFG Unlocker: the pinned version and the start of its SHA-256.
    pub mod_: String,
}

impl Fingerprint {
    pub fn of(card: &RealAdapter, driver: Option<String>, streamline_dir: &Path) -> Self {
        Self {
            card: format!("{}:{:08X}:{:02X}", card.id, card.subsystem, card.revision),
            driver: driver.unwrap_or_else(|| "unknown".into()),
            streamline: streamline_identity(streamline_dir),
            mod_: format!("{} {}", PINNED.version, &PINNED.dll_sha256[..16]),
        }
    }

    /// One short name for all four: the start of the SHA-256 of their text.
    pub fn id(&self) -> String {
        let text = format!(
            "{}|{}|{}|{}",
            self.card, self.driver, self.streamline, self.mod_
        );
        sha256_hex(text.as_bytes()).map_or_else(|_| text.clone(), |h| h[..16].to_owned())
    }

    fn json(&self) -> String {
        format!(
            "{{\"id\":\"{}\",\"card\":{},\"driver\":{},\"streamline\":{},\"mod\":{}}}",
            self.id(),
            json_string(&self.card),
            json_string(&self.driver),
            json_string(&self.streamline),
            json_string(&self.mod_)
        )
    }
}

/// `sl.dlss_g.dll` in `dir`: "<file version> <SHA-256 start>", or "missing".
fn streamline_identity(dir: &Path) -> String {
    match std::fs::read(dir.join("sl.dlss_g.dll")) {
        Err(_) => "missing".into(),
        Ok(bytes) => format!(
            "{} {}",
            file_version(&bytes).unwrap_or_else(|| "?".into()),
            sha256_hex(&bytes).map_or_else(|_| "?".into(), |h| h[..16].to_owned())
        ),
    }
}

/// A PE file's version from its VS_FIXEDFILEINFO ("2.14.16.0").
fn file_version(bytes: &[u8]) -> Option<String> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = bytes.windows(4).position(|w| w == signature)?;
    let word = |o: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(at + o..at + o + 4)?.try_into().ok()?,
        ))
    };
    let (ms, ls) = (word(8)?, word(12)?);
    Some(format!(
        "{}.{}.{}.{}",
        ms >> 16,
        ms & 0xffff,
        ls >> 16,
        ls & 0xffff
    ))
}

/// The probe's result, kept for the launcher.
pub const PROBE: &str = "probe.json";
/// What games showed, multiplier by multiplier, for one fingerprint.
pub const HISTORY: &str = "multipliers.txt";

/// What the probe says about this setup, as far as it is known.
#[derive(Debug, PartialEq, Eq)]
pub enum ProbeState {
    /// Never probed, or probed for another fingerprint: probe first; 2x until then.
    Needed,
    /// The probe ran and failed (or gave nothing usable): 2x only, and why.
    Failed(String),
    /// The driver, with the mod, accepts up to this many generated frames per rendered one.
    Ok(u32),
}

impl ProbeState {
    /// The most frames shown per rendered one to offer: 2 unless a probe for this setup said more.
    pub fn most(&self) -> u32 {
        match self {
            Self::Ok(generated) => (generated + 1).min(*MULTIPLIERS.end()),
            _ => 2,
        }
    }
}

/// The probe state from a stored `probe.json` (if any) for the fingerprint `id`.
pub fn probe_state(stored: Option<&str>, id: &str) -> ProbeState {
    let Some(text) = stored else {
        return ProbeState::Needed;
    };
    if json_text(text, "id").as_deref() != Some(id) {
        return ProbeState::Needed;
    }
    if !text.contains("\"ok\":true") {
        return ProbeState::Failed(
            json_text(text, "reason").unwrap_or_else(|| "the probe failed".into()),
        );
    }
    match json_number(text, "driver_max_generated") {
        Some(n @ 1..=5) => ProbeState::Ok(n),
        Some(n) => ProbeState::Failed(format!(
            "the probe read {n} generated frames, which is not a valid answer"
        )),
        None => ProbeState::Failed("the probe read no answer from the driver".into()),
    }
}

/// What a multiplier is known to do here.
#[derive(Debug, PartialEq)]
pub enum Shown {
    /// Accepted by the probe (experimental: MFG Unlocker's capability, not NVIDIA's).
    Available,
    /// A game showed it (frames shown per rendered frame as asked, over 10 s or more).
    Confirmed(f64),
    /// A game showed something else (the observed frames per rendered one).
    NotAsRequested(f64),
}

/// The history for fingerprint `id`: multiplier → what a game showed. Another fingerprint's
/// history counts for nothing.
fn read_history(text: Option<&str>, id: &str) -> BTreeMap<u32, Shown> {
    let mut map = BTreeMap::new();
    let Some(text) = text else { return map };
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(format!("fingerprint={id}").as_str()) {
        return map;
    }
    for line in lines {
        let Some((n, rest)) = line.split_once('=') else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let (Ok(n), Some(state), Some(Ok(observed))) = (
            n.trim().parse::<u32>(),
            parts.next(),
            parts.next().map(str::parse::<f64>),
        ) else {
            continue;
        };
        match state {
            "confirmed" => map.insert(n, Shown::Confirmed(observed)),
            "not_as_requested" => map.insert(n, Shown::NotAsRequested(observed)),
            _ => None,
        };
    }
    map
}

fn write_history(id: &str, map: &BTreeMap<u32, Shown>) -> String {
    let mut text = format!("fingerprint={id}\n");
    for (n, shown) in map {
        match shown {
            Shown::Confirmed(o) => text.push_str(&format!("{n}=confirmed {o:.2}\n")),
            Shown::NotAsRequested(o) => text.push_str(&format!("{n}=not_as_requested {o:.2}\n")),
            Shown::Available => {}
        }
    }
    text
}

/// Takes the last game's report into the history when it belongs to fingerprint `id` and covers
/// 10 s or more of frame generation. `Some`: the history's new text.
fn merge_report(history: Option<&str>, report: Option<&str>, id: &str) -> Option<String> {
    let report = report?;
    if json_text(report, "fingerprint").as_deref() != Some(id)
        || json_number(report, "frame_generation_seconds").is_none_or(|s| s < 10)
    {
        return None;
    }
    let asked = json_number(report, "requested_multiplier")?;
    let observed = json_decimal(report, "observed_multiplier")?;
    let mut map = read_history(history, id);
    let shown = if report.contains("\"as_requested\":true") {
        Shown::Confirmed(observed)
    } else {
        Shown::NotAsRequested(observed)
    };
    map.insert(asked, shown);
    Some(write_history(id, &map))
}

/// The multipliers to offer and what each is known to do: 2x up to what the probe allows (2x
/// alone without a probe for this setup), each Available, Confirmed or Not as requested.
pub fn offered(state: &ProbeState, history: &BTreeMap<u32, Shown>) -> Vec<(u32, Shown)> {
    (2..=state.most())
        .map(|n| {
            let shown = match history.get(&n) {
                Some(Shown::Confirmed(o)) => Shown::Confirmed(*o),
                Some(Shown::NotAsRequested(o)) => Shown::NotAsRequested(*o),
                _ => Shown::Available,
            };
            (n, shown)
        })
        .collect()
}

/// `victory mfg check --json`, for the launcher: whether this PC's card may use the mod (by
/// PCI ID), installed or not, HAGS, the probe's state for this setup, and the multipliers to
/// offer with what each is known to do. `fingerprint`: this setup (`None`: no card).
pub fn check_json(probe: &impl Probe, dir: &Path, fingerprint: Option<&Fingerprint>) -> String {
    let card = probe.host_adapter();
    let hags = probe.hags();
    let refusal = match &card {
        None => Some(Refusal::NoAdapter),
        Some(c) => card_allowed(c).err().or(match hags {
            Some(true) => None,
            Some(false) => Some(Refusal::HagsOff),
            None => Some(Refusal::HagsUnknown),
        }),
    };
    let id = fingerprint.map(Fingerprint::id).unwrap_or_default();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
    let state = if fingerprint.is_some() {
        probe_state(read(PROBE).as_deref(), &id)
    } else {
        ProbeState::Needed
    };
    // The last game's report, taken into the history (kept for the next check).
    let mut history_text = read(HISTORY);
    if let Some(merged) = merge_report(history_text.as_deref(), read(REPORT).as_deref(), &id) {
        let _ = std::fs::write(dir.join(HISTORY), &merged);
        history_text = Some(merged);
    }
    let history = read_history(history_text.as_deref(), &id);
    let multipliers: Vec<String> = if refusal.is_some() {
        Vec::new()
    } else {
        offered(&state, &history)
            .iter()
            .map(|(n, shown)| match shown {
                Shown::Available => format!("{{\"x\":{n},\"state\":\"available\"}}"),
                Shown::Confirmed(o) => {
                    format!("{{\"x\":{n},\"state\":\"confirmed\",\"observed\":{o:.2}}}")
                }
                Shown::NotAsRequested(o) => {
                    format!("{{\"x\":{n},\"state\":\"not_as_requested\",\"observed\":{o:.2}}}")
                }
            })
            .collect()
    };
    let card_json = card.as_ref().map_or_else(
        || "null".to_owned(),
        |c| {
            let arch = c.kind().rtx_architecture();
            format!(
                "{{\"name\":{},\"pci\":\"{}\",\"rtx_series\":{}}}",
                json_string(&c.description),
                c.id,
                arch.map_or_else(|| "null".to_owned(), |a| a.series().to_string())
            )
        },
    );
    let installed = match state_of_install(dir) {
        State::NotInstalled => "not_installed",
        State::Verified { .. } => "verified",
        State::Unverified(_) => "unverified",
    };
    let (probe_word, probe_reason) = match &state {
        ProbeState::Needed => ("needed", None),
        ProbeState::Failed(why) => ("failed", Some(why.clone())),
        ProbeState::Ok(_) => ("ok", None),
    };
    format!(
        "{{\"version\":2,\"card\":{card_json},\"eligible\":{},\"reason\":{},\"installed\":\"{installed}\",\"mod_version\":\"{}\",\"hags\":{},\"fingerprint\":{},\"probe\":\"{probe_word}\",\"probe_reason\":{},\"most\":{},\"multipliers\":[{}]}}",
        refusal.is_none(),
        refusal.map_or_else(|| "null".to_owned(), |r| json_string(&r.to_string())),
        PINNED.version,
        hags.map_or_else(|| "null".to_owned(), |h| h.to_string()),
        fingerprint.map_or_else(|| "null".to_owned(), Fingerprint::json),
        probe_reason.map_or_else(|| "null".to_owned(), |r| json_string(&r)),
        state.most(),
        multipliers.join(","),
    )
}

fn state_of_install(dir: &Path) -> State {
    state(dir)
}

/// The number after `"key":` in a small JSON text of ours.
fn json_number(text: &str, key: &str) -> Option<u32> {
    let at = text.find(&format!("\"{key}\":"))? + key.len() + 3;
    let digits: String = text[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

/// A decimal after `"key":` ("2.00").
fn json_decimal(text: &str, key: &str) -> Option<f64> {
    let at = text.find(&format!("\"{key}\":"))? + key.len() + 3;
    let digits: String = text[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    digits.parse().ok()
}

/// A string after `"key":` (ours: no escaped quotes in the values read).
fn json_text(text: &str, key: &str) -> Option<String> {
    let at = text.find(&format!("\"{key}\":\""))? + key.len() + 4;
    let end = text[at..].find('"')?;
    Some(text[at..at + end].to_owned())
}

/// This setup's fingerprint: the card the host device is made on (as recorded before any mod),
/// its driver, the Streamline folder of `request`, the mod.
fn current_fingerprint(request: &Request) -> Option<Fingerprint> {
    let card = adapter_id::largest(adapter_id::snapshot())?;
    Some(Fingerprint::of(
        card,
        adapter_id::driver_version(card.luid),
        &request.streamline_dir,
    ))
}

/// `victory mfg check [--json]`.
pub fn cmd_check(json: bool) -> Result<()> {
    adapter_id::snapshot();
    let dir = home()?;
    let fingerprint = current_fingerprint(&Request::from_env());
    println!("{}", check_json(&System, &dir, fingerprint.as_ref()));
    if !json {
        println!("(the launcher reads this line; `victory mfg status` says it in words)");
    }
    Ok(())
}

/// The output size the probe's short present uses.
const PROBE_OUTPUT: [u32; 2] = [1280, 720];

/// `victory mfg probe [--json] [--force]`: what the driver, with MFG Unlocker loaded, accepts as
/// generated frames per rendered one, in this short process of its own (no game: a small window
/// of ours presents for three seconds). Kept in `probe.json` with this setup's fingerprint; run
/// again only when the fingerprint changed, or with `--force`. Its result is a capability the mod
/// declares (experimental), not frames shown in a game.
pub fn cmd_probe(json: bool, force: bool) -> Result<()> {
    adapter_id::snapshot();
    let dir = home()?;
    // As a start with DLSS Frame Generation at 2x asks for it; the other conditions from this
    // environment (the Streamline folder, a card named or not).
    let request = Request {
        enabled: true,
        dlss: true,
        framegen: true,
        fsr_framegen: false,
        line: true,
        frames: None,
        ..Request::from_env()
    };
    let fingerprint = current_fingerprint(&request);
    let id = fingerprint
        .as_ref()
        .map(Fingerprint::id)
        .unwrap_or_default();
    let stored = std::fs::read_to_string(dir.join(PROBE)).ok();
    if !force
        && fingerprint.is_some()
        && stored
            .as_deref()
            .and_then(|t| json_text(t, "id"))
            .as_deref()
            == Some(id.as_str())
    {
        print!("{}", stored.unwrap_or_default());
        if !json {
            println!("(the stored result for this setup; --force probes again)");
        }
        return Ok(());
    }
    let (ok, max, reason) = match &fingerprint {
        None => (
            false,
            None,
            Some("no hardware graphics card was found".to_owned()),
        ),
        Some(_) => match load_if_enabled(&request) {
            Outcome::Loaded { .. } => {
                for line in victory_hle::streamline::check(PROBE_OUTPUT, true, true) {
                    eprintln!("{line}");
                }
                probe_answer(victory_hle::streamline::fg_max_seen())
            }
            Outcome::Refused(why) => (false, None, Some(why.to_string())),
            Outcome::LoadFailed(e) => (false, None, Some(e.to_string())),
            Outcome::Off => (false, None, Some("not asked".to_owned())),
        },
    };
    let text = probe_json(
        &id,
        fingerprint.as_ref(),
        ok,
        max,
        reason.as_deref(),
        std::time::SystemTime::now(),
    );
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    std::fs::write(dir.join(PROBE), &text)
        .with_context(|| format!("writing {}", dir.join(PROBE).display()))?;
    print!("{text}");
    Ok(())
}

/// The driver's most generated frames as the probe read it: 1 to 5 is an answer; 0 is none;
/// more is not valid.
fn probe_answer(most: u32) -> (bool, Option<u32>, Option<String>) {
    match most {
        1..=5 => (true, Some(most), None),
        0 => (
            false,
            None,
            Some(
                "frame generation gave no answer (Streamline, the device or the window)".to_owned(),
            ),
        ),
        n => (
            false,
            Some(n),
            Some(format!("{n} generated frames is not a valid answer")),
        ),
    }
}

fn probe_json(
    id: &str,
    fingerprint: Option<&Fingerprint>,
    ok: bool,
    max: Option<u32>,
    reason: Option<&str>,
    at: std::time::SystemTime,
) -> String {
    let secs = at
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format!(
        "{{\"version\":1,\"id\":\"{id}\",\"fingerprint\":{},\"ok\":{ok},\"driver_max_generated\":{},\"most\":{},\"reason\":{},\"unix_time\":{secs},\"meaning\":\"accepted by MFG Unlocker (experimental), not frames shown in a game\"}}\n",
        fingerprint.map_or_else(|| "null".to_owned(), Fingerprint::json),
        max.map_or_else(|| "null".to_owned(), |m| m.to_string()),
        if ok {
            max.map_or(2, |m| (m + 1).min(6))
        } else {
            2
        },
        reason.map_or_else(|| "null".to_owned(), json_string),
    )
}

/// This PC.
struct System;

impl Probe for System {
    fn host_adapter(&self) -> Option<RealAdapter> {
        adapter_id::largest(adapter_id::snapshot()).cloned()
    }

    fn hags(&self) -> Option<bool> {
        hags_from_registry()
    }

    fn interposer(&self, dir: &Path) -> Result<(), String> {
        victory_hle::streamline::interposer_check(dir).map(|_| ())
    }
}

/// `HwSchMode` (HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers): 2 on, 1 off; not there
/// or not readable: not known. (The launcher reads the same value.)
fn hags_from_registry() -> Option<bool> {
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW,
    };
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (key, name) = (
        wide(r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"),
        wide("HwSchMode"),
    );
    let mut value = 0u32;
    let mut size = 4u32;
    // SAFETY: NUL-terminated names and a DWORD with its size.
    let code = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut size,
        )
    };
    hags_value((code == 0).then_some(value))
}

fn hags_value(mode: Option<u32>) -> Option<bool> {
    match mode? {
        2 => Some(true),
        1 => Some(false),
        _ => None,
    }
}

/// Why a checked file did not load.
#[derive(Debug, PartialEq, Eq)]
pub enum LoadError {
    Refused(Refused),
    /// `LoadLibraryW` failed: Windows' error code.
    Windows(u32),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "{DLL} is {why}"),
            Self::Windows(code) => write!(
                f,
                "Windows did not load it (error {code}: {})",
                std::io::Error::from_raw_os_error(*code as i32)
            ),
        }
    }
}

/// Checks `path` against `expected` and loads it while the checked file is still held open
/// (others may only read it), so the file loaded is the file checked. The module stays loaded
/// for the life of the process. `Ok`: its module handle.
fn load_verified(path: &Path, expected: &str) -> Result<usize, LoadError> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let (held, _) = open_verified(path, expected).map_err(LoadError::Refused)?;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a NUL-terminated path that outlives the call.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    // SAFETY: read at once after the failing call.
    let code = if module.is_null() {
        unsafe { GetLastError() }
    } else {
        0
    };
    drop(held);
    if module.is_null() {
        Err(LoadError::Windows(code))
    } else {
        Ok(module as usize)
    }
}

use std::os::windows::ffi::OsStrExt;

/// What [`load_if_enabled`] did.
#[derive(Debug)]
pub enum Outcome {
    /// Not turned on: nothing was done (the default; nothing is said or written).
    Off,
    Refused(Refusal),
    LoadFailed(LoadError),
    /// Windows loaded the file. That is all it says: whether DLSS Frame Generation runs is
    /// decided when Streamline starts, and logged there.
    Loaded {
        real: RealAdapter,
        reported_now: Option<RealAdapter>,
    },
}

/// At a start, before Streamline is loaded and before the D3D12 device is made: loads MFG
/// Unlocker when `request` turns it on and every condition holds. Without
/// `VICTORY_MFG_UNLOCKER=1` it returns at once, having done nothing.
pub fn load_if_enabled(request: &Request) -> Outcome {
    if !request.enabled {
        return Outcome::Off;
    }
    // The card's identity first, before anything of the mod is in the process.
    adapter_id::snapshot();
    let multiplier = request.multiplier().ok();
    let outcome = match gate(request, &System) {
        Err(why) => Outcome::Refused(why),
        Ok(real) => match (home(), program_dir()) {
            (Err(e), _) => Outcome::Refused(Refusal::NoHome(e.to_string())),
            (_, None) => Outcome::Refused(Refusal::SettingsNotWritable(
                "this program's folder is not known".into(),
            )),
            (Ok(dir), Some(beside)) => {
                // The mod reads its multiplier from its own files beside the program, once, when it
                // loads: set to what was asked before it is loaded, or it is not loaded.
                let n = multiplier.unwrap_or(2);
                match pin_settings(&beside, n) {
                    Err(why) => Outcome::Refused(Refusal::SettingsNotWritable(why)),
                    Ok(()) => {
                        // What was shown is reported here by the layer while frame generation runs.
                        let report = dir.join(REPORT);
                        let _ = std::fs::remove_file(&report);
                        match load_verified(&dir.join(DLL), PINNED.dll_sha256) {
                            Err(LoadError::Refused(why)) => Outcome::Refused(Refusal::Dll(why)),
                            Err(e) => Outcome::LoadFailed(e),
                            Ok(_) => {
                                victory_hle::streamline::set_mfg_loaded();
                                victory_hle::streamline::set_mfg_report(
                                    report,
                                    n,
                                    Fingerprint::of(
                                        &real,
                                        adapter_id::driver_version(real.luid),
                                        &request.streamline_dir,
                                    )
                                    .id(),
                                );
                                let reported_now = adapter_id::as_reported_now()
                                    .into_iter()
                                    .find(|a| a.luid == real.luid);
                                Outcome::Loaded { real, reported_now }
                            }
                        }
                    }
                }
            }
        },
    };
    for line in outcome_lines(&outcome) {
        println!("{line}");
    }
    if let (Outcome::Loaded { .. }, Some(n)) = (&outcome, multiplier) {
        println!(
            "MFG Unlocker set to fixed {n}x for this start (its own settings beside victory.exe); what is shown is checked while playing."
        );
    }
    log(&outcome);
    if let Ok(dir) = home() {
        write_last_run(&dir, &outcome, multiplier);
    }
    outcome
}

/// The file the layer writes while frame generation runs with the mod: the multiplier asked
/// for, the one observed, for how long, and the most the driver allows.
pub const REPORT: &str = "frame-generation.json";

/// The mod's settings files, beside the executable it is loaded into.
const MOD_SETTINGS: [&str; 3] = ["RTXMFG-Universal.json", "RTXMFG-UI.ini", "RTX40MFG-UI.ini"];

/// The key that opens the mod's own menu: F8 (virtual-key 119) in place of its default Backspace,
/// which Foxhound's keyboard controls give the pad's B button (pressing B would open the menu).
const MENU_KEY: &str = "119";

/// Sets MFG Unlocker's own settings in `beside` (the program's folder) to fixed `multiplier`x,
/// its GPU name override off, and its first-launch menu as shown (a menu that opens by itself
/// invites changes the start did not ask for). The player's own files are kept once as
/// `<name>.foxhound-backup`; other lines of `RTX40MFG-UI.ini` are kept. Each file is written
/// whole, through a temporary file, and read back.
pub fn pin_settings(beside: &Path, multiplier: u32) -> Result<(), String> {
    if !MULTIPLIERS.contains(&multiplier) {
        return Err(format!("{multiplier}x is not 2x to 6x"));
    }
    for name in MOD_SETTINGS {
        let path = beside.join(name);
        let backup = beside.join(format!("{name}.foxhound-backup"));
        if path.is_file() && !backup.exists() {
            std::fs::copy(&path, &backup).map_err(|e| format!("keeping {name}: {e}"))?;
        }
    }
    let ui_now = std::fs::read_to_string(beside.join("RTX40MFG-UI.ini")).unwrap_or_default();
    let files = [
        ("RTXMFG-Universal.json", universal_json(multiplier)),
        ("RTXMFG-UI.ini", rtxmfg_ui_ini(multiplier)),
        (
            "RTX40MFG-UI.ini",
            set_ini(
                &set_ini(
                    &set_ini(&ui_now, "Compatibility", "GpuNameOverride", "0"),
                    "Overlay",
                    "FirstLaunchMenuShown",
                    "1",
                ),
                "Overlay",
                "ToggleKey",
                MENU_KEY,
            ),
        ),
    ];
    for (name, text) in files {
        let path = beside.join(name);
        let part = beside.join(format!("{name}.part"));
        std::fs::write(&part, &text)
            .and_then(|()| std::fs::rename(&part, &path))
            .map_err(|e| {
                let _ = std::fs::remove_file(&part);
                format!("writing {}: {e}", path.display())
            })?;
        if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            return Err(format!("{} did not read back as written", path.display()));
        }
    }
    Ok(())
}

/// The mod's `RTXMFG-Universal.json` (its version 13 layout, as v1.7.2 writes it) at fixed `n`x.
fn universal_json(n: u32) -> String {
    format!(
        "{{\"followGame\":false,\"mode\":\"fixed\",\"multiplier\":{n},\"dynamicTargetFrameRate\":0,\"dlssgPreset\":3,\"dlssgDefaults\":1,\"vsyncMode\":1,\"reflexFrameLimitFps\":0,\"generatedOnlyDebug\":false,\"intervalLogging\":false,\"version\":13,\"xemfgStandalone\":0,\"xemfgFrames\":2,\"xemfgDynamic\":0,\"xemfgTargetFps\":0,\"xemfgRounding\":1,\"xemfgAllow1x\":1,\"xemfgTargetAsCap\":0}}"
    )
}

/// The mod's `RTXMFG-UI.ini` at fixed `n`x.
fn rtxmfg_ui_ini(n: u32) -> String {
    format!(
        "[RTXMFG]\r\nFollowGameMode=0\r\nMultiplier={n}\r\nDynamicMode=0\r\nDynamicTargetFrameRate=0\r\nDynamicLockToRefreshRate=1\r\nDynamicCustomTargetFrameRate=60\r\nGeneratedOnlyDebug=0\r\n"
    )
}

/// `text` (an .ini) with `key=value` in `[section]`: the key's line replaced where it is,
/// added at the end of the section, or a new section at the end. Other lines are kept.
fn set_ini(text: &str, section: &str, key: &str, value: &str) -> String {
    let header = format!("[{section}]");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let start = lines
        .iter()
        .position(|l| l.trim().eq_ignore_ascii_case(&header));
    let Some(start) = start else {
        if lines.last().is_some_and(|l| !l.trim().is_empty()) {
            lines.push(String::new());
        }
        lines.push(header);
        lines.push(format!("{key}={value}"));
        return lines.join("\r\n") + "\r\n";
    };
    let end = lines[start + 1..]
        .iter()
        .position(|l| l.trim_start().starts_with('['))
        .map_or(lines.len(), |i| start + 1 + i);
    let found = lines[start + 1..end].iter().position(|l| {
        l.split_once('=')
            .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case(key))
    });
    match found {
        Some(i) => lines[start + 1 + i] = format!("{key}={value}"),
        None => {
            // After the section's last line that is not blank.
            let at = (start + 1..end)
                .rev()
                .find(|&i| !lines[i].trim().is_empty())
                .map_or(start + 1, |i| i + 1);
            lines.insert(at, format!("{key}={value}"));
        }
    }
    lines.join("\r\n") + "\r\n"
}

/// What a start says of the outcome (console).
pub fn outcome_lines(outcome: &Outcome) -> Vec<String> {
    match outcome {
        Outcome::Off => Vec::new(),
        Outcome::Refused(why) => vec![format!(
            "MFG Unlocker (third-party mod) NOT loaded: {why}. This start runs as without it; no other frame generation is used in its place."
        )],
        Outcome::LoadFailed(e) => vec![format!(
            "MFG Unlocker (third-party mod) NOT loaded: {e}. This start runs as without it; no other frame generation is used in its place."
        )],
        Outcome::Loaded { real, reported_now } => {
            let mut lines = vec![
                format!(
                    "MFG Unlocker v{} loaded (third-party mod, EXPERIMENTAL, not supported by NVIDIA). Real card: {real}.",
                    PINNED.version
                ),
                "Loaded is not working: whether DLSS Frame Generation runs is decided when Streamline starts, and said there."
                    .to_owned(),
            ];
            if let Some(now) = reported_now
                .as_ref()
                .filter(|now| now.id != real.id || now.description != real.description)
            {
                lines.push(format!(
                    "The mod makes Windows describe this card as \"{}\" [{}]; Foxhound goes by the real one, {}.",
                    now.description, now.id, real.id
                ));
            }
            lines
        }
    }
}

fn log(outcome: &Outcome) {
    match outcome {
        Outcome::Off => {}
        Outcome::Refused(why) => tracing::warn!(reason = %why, "MFG Unlocker: not loaded"),
        Outcome::LoadFailed(e) => tracing::warn!(reason = %e, "MFG Unlocker: not loaded"),
        Outcome::Loaded { real, reported_now } => tracing::warn!(
            version = PINNED.version,
            real = %real,
            reported_now = reported_now.as_ref().map_or_else(|| "?".to_owned(), ToString::to_string),
            "MFG Unlocker loaded (third-party mod, experimental): DLSS Frame Generation is not yet known to work"
        ),
    }
}

/// `last-run.json` beside the mod: what the last start with MFG UNLOCKER on did (the launcher
/// shows it). Written only by starts that had it on.
fn write_last_run(dir: &Path, outcome: &Outcome, multiplier: Option<u32>) {
    let text = last_run_json(outcome, multiplier, std::time::SystemTime::now());
    if let Err(e) =
        std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join("last-run.json"), text))
    {
        tracing::warn!(error = %e, "MFG Unlocker: last-run.json not written");
    }
}

fn last_run_json(outcome: &Outcome, multiplier: Option<u32>, at: std::time::SystemTime) -> String {
    let secs = at
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let card = |a: &RealAdapter| {
        format!(
            "{{\"name\":{},\"pci\":\"{}\"}}",
            json_string(&a.description),
            a.id
        )
    };
    let (state, reason, real, reported) = match outcome {
        Outcome::Off => ("off", String::new(), None, None),
        Outcome::Refused(why) => ("refused", why.to_string(), None, None),
        Outcome::LoadFailed(e) => ("load_failed", e.to_string(), None, None),
        Outcome::Loaded { real, reported_now } => (
            "loaded",
            String::new(),
            Some(card(real)),
            reported_now.as_ref().map(card),
        ),
    };
    format!(
        "{{\"version\":2,\"unix_time\":{secs},\"mod_version\":\"{}\",\"state\":\"{state}\",\"reason\":{},\"requested_multiplier\":{},\"real_card\":{},\"reported_card\":{},\"frame_generation_report\":\"{REPORT}\"}}\n",
        PINNED.version,
        json_string(&reason),
        multiplier.map_or_else(|| "null".to_owned(), |n| n.to_string()),
        real.unwrap_or_else(|| "null".into()),
        reported.unwrap_or_else(|| "null".into()),
    )
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Whether a DLL of the mods folder is MFG Unlocker (by name, or by the pinned SHA-256): the
/// mods folder must not load it outside its conditions, or a second time.
pub fn is_the_mod(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case(DLL))
        || verify_against(path, PINNED.dll_sha256).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMPTY: &str = "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855";
    const ABC: &str = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";

    fn temp() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temporary folder")
    }

    /// A stand-in DLL and its SHA-256.
    fn fake_dll(dir: &Path) -> String {
        std::fs::write(dir.join(DLL), b"not really MFG Unlocker").unwrap();
        sha256_hex(b"not really MFG Unlocker").unwrap()
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(sha256_hex(b"").unwrap(), EMPTY);
        assert_eq!(sha256_hex(b"abc").unwrap(), ABC);
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]).unwrap(),
            "CDC76E5C9914FB9281A1C7E284D73E67F1809A48A497200E046D39CCC7112CD0"
        );
    }

    #[test]
    fn the_script_pins_the_same_release() {
        assert!(FETCH.contains(&format!("$version = '{}'", PINNED.version)));
        assert!(FETCH.contains(&format!("$dllHash = '{}'", PINNED.dll_sha256)));
        assert!(FETCH.contains(&format!("$zipHash = '{}'", PINNED.zip_sha256)));
        assert!(
            PINNED
                .url
                .contains(&format!("/v{0}/MFGUnlocker-v{0}.zip", PINNED.version))
        );
        assert!(
            OURS.contains(&"MFGUnlocker-v1.7.2.zip.part"),
            "the zip's partial name follows the version"
        );
    }

    #[test]
    fn a_matching_file_is_verified() {
        let dir = temp();
        let hash = fake_dll(dir.path());
        let v = verify_against(&dir.path().join(DLL), &hash.to_ascii_lowercase()).unwrap();
        assert_eq!(v.size, 23);
        assert_eq!(
            state_against(dir.path(), &hash),
            State::Verified { size: 23 }
        );
    }

    #[test]
    fn a_wrong_hash_is_refused() {
        let dir = temp();
        let hash = fake_dll(dir.path());
        // Against the real pinned value: a stand-in is not MFG Unlocker.
        assert_eq!(
            verify_against(&dir.path().join(DLL), PINNED.dll_sha256).unwrap_err(),
            Refused::WrongHash {
                found: hash.clone()
            }
        );
        assert!(matches!(
            state(dir.path()),
            State::Unverified(Refused::WrongHash { .. })
        ));
        // One changed byte.
        std::fs::write(dir.path().join(DLL), b"not really MFG Unlocker!").unwrap();
        assert!(matches!(
            verify_against(&dir.path().join(DLL), &hash),
            Err(Refused::WrongHash { .. })
        ));
    }

    #[test]
    fn missing_empty_and_folder_are_refused() {
        let dir = temp();
        assert_eq!(
            verify_against(&dir.path().join(DLL), ABC).unwrap_err(),
            Refused::Missing
        );
        assert_eq!(state(dir.path()), State::NotInstalled);
        assert_eq!(
            state(&dir.path().join("no such folder")),
            State::NotInstalled
        );
        std::fs::write(dir.path().join(DLL), b"").unwrap();
        assert_eq!(
            verify_against(&dir.path().join(DLL), EMPTY).unwrap_err(),
            Refused::Empty
        );
        std::fs::remove_file(dir.path().join(DLL)).unwrap();
        std::fs::create_dir(dir.path().join(DLL)).unwrap();
        assert_eq!(
            verify_against(&dir.path().join(DLL), ABC).unwrap_err(),
            Refused::NotAFile
        );
    }

    #[test]
    fn a_link_is_refused_even_to_the_right_file() {
        let dir = temp();
        std::fs::write(dir.path().join("real.dll"), b"abc").unwrap();
        // Creating a symbolic link needs Developer Mode or elevation; without either there is nothing to test.
        if std::os::windows::fs::symlink_file(dir.path().join("real.dll"), dir.path().join(DLL))
            .is_err()
        {
            eprintln!("symbolic links cannot be made here: skipped");
            return;
        }
        assert_eq!(
            verify_against(&dir.path().join(DLL), ABC).unwrap_err(),
            Refused::Link
        );
    }

    #[test]
    fn a_junction_is_refused() {
        // A directory junction needs no privilege, unlike a symbolic link: a reparse point by that name.
        let dir = temp();
        std::fs::create_dir(dir.path().join("elsewhere")).unwrap();
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(dir.path().join(DLL))
            .arg(dir.path().join("elsewhere"))
            .output()
            .unwrap();
        assert!(
            made.status.success(),
            "{}",
            String::from_utf8_lossy(&made.stderr)
        );
        assert_eq!(
            verify_against(&dir.path().join(DLL), ABC).unwrap_err(),
            Refused::Link
        );
        assert!(matches!(
            state(dir.path()),
            State::Unverified(Refused::Link)
        ));
    }

    #[test]
    fn a_file_being_written_cannot_be_checked() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = temp();
        fake_dll(dir.path());
        // Another writer holding it open: the check is refused, not done on a file that may change.
        let _writer = std::fs::OpenOptions::new()
            .write(true)
            .share_mode(3)
            .open(dir.path().join(DLL))
            .unwrap();
        assert!(matches!(
            verify_against(&dir.path().join(DLL), ABC),
            Err(Refused::Unreadable(_))
        ));
    }

    #[test]
    fn removal_takes_only_what_is_ours() {
        let dir = temp();
        let mfg = dir.path().join("mfg-unlocker");
        std::fs::create_dir(&mfg).unwrap();
        for name in [
            DLL,
            "LICENSE",
            "NOTICE.md",
            "last-run.json",
            "MFGUnlocker.dll.part",
            "declined",
            "mine.txt",
        ] {
            std::fs::write(mfg.join(name), b"x").unwrap();
        }
        let removed = remove(&mfg, None).unwrap();
        let names: Vec<String> = removed
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            [
                DLL,
                "LICENSE",
                "NOTICE.md",
                "last-run.json",
                "MFGUnlocker.dll.part"
            ]
        );
        assert!(
            !removed.folder_removed,
            "VIctory-NVIDIA's `declined` and the user's file stay, so does the folder"
        );
        assert!(mfg.join("declined").is_file() && mfg.join("mine.txt").is_file());
        assert_eq!(state(&mfg), State::NotInstalled);
    }

    #[test]
    fn removal_of_an_install_leaves_no_folder() {
        let dir = temp();
        let mfg = dir.path().join("mfg-unlocker");
        std::fs::create_dir(&mfg).unwrap();
        fake_dll(&mfg);
        std::fs::write(mfg.join("LICENSE"), b"MIT").unwrap();
        let removed = remove(&mfg, None).unwrap();
        assert_eq!(removed.files.len(), 2);
        assert!(removed.folder_removed && !mfg.exists());
        // Again, and on a folder that was never there: nothing to do, no error.
        assert_eq!(remove(&mfg, None).unwrap(), Removed::default());
    }

    #[test]
    fn the_mods_own_files_go_only_when_asked() {
        let dir = temp();
        let mfg = dir.path().join("mfg-unlocker");
        let beside = dir.path().join("program");
        std::fs::create_dir_all(&mfg).unwrap();
        std::fs::create_dir_all(&beside).unwrap();
        for name in [
            "RTXMFG-UI.ini",
            "rtxmfg-victory-1.log",
            "victory.exe",
            "settings.ini",
        ] {
            std::fs::write(beside.join(name), b"x").unwrap();
        }
        assert_eq!(mod_files(&beside).len(), 2);
        assert!(remove(&mfg, None).unwrap().mod_files.is_empty());
        assert_eq!(mod_files(&beside).len(), 2, "kept without asking");
        let removed = remove(&mfg, Some(&beside)).unwrap();
        assert_eq!(removed.mod_files.len(), 2);
        assert!(beside.join("victory.exe").is_file() && beside.join("settings.ini").is_file());
    }

    #[test]
    fn only_yes_agrees() {
        for yes in ["y", "Y", "yes", "YES", " y\r\n"] {
            assert!(agreed(yes), "{yes:?}");
        }
        for no in ["", "\r\n", "n", "no", "yeah", "1", "ok"] {
            assert!(!agreed(no), "{no:?}");
        }
    }

    #[test]
    fn status_says_it_is_off_by_default() {
        let dir = temp();
        let text = status_lines(dir.path(), None).join("\n");
        assert!(
            text.contains("not installed")
                && text.contains("experimental")
                && text.contains("off by default")
        );
        fake_dll(dir.path());
        let text = status_lines(dir.path(), None).join("\n");
        assert!(
            text.contains("UNVERIFIED") && text.contains("never be loaded"),
            "{text}"
        );
    }

    #[test]
    fn an_installed_file_is_not_fetched_again() {
        let dir = temp();
        let hash = fake_dll(dir.path());
        // The source does not exist: had the script run, this would fail.
        let source = Source::Package(dir.path().join("no.zip"));
        assert_eq!(
            install_against(dir.path(), &source, &hash).unwrap(),
            Installed::AlreadyThere
        );
    }

    // The fetch script itself (Windows PowerShell), offline: each failure leaves nothing behind.

    fn left_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn install_fails_cleanly_without_the_package() {
        let dir = temp();
        let to = dir.path().join("mfg-unlocker");
        let e = install(&to, &Source::Package(dir.path().join("missing.zip")))
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not exist"), "{e}");
        assert!(left_in(&to).is_empty(), "{:?}", left_in(&to));
        assert_eq!(state(&to), State::NotInstalled);
    }

    #[test]
    fn install_refuses_a_zip_that_is_not_the_release() {
        let dir = temp();
        let to = dir.path().join("mfg-unlocker");
        let zip = dir.path().join("MFGUnlocker-v1.7.2.zip");
        std::fs::write(&zip, b"PK\x05\x06 not the release").unwrap();
        let e = install(&to, &Source::Package(zip)).unwrap_err().to_string();
        assert!(e.contains("is not the v1.7.2 release"), "{e}");
        assert!(left_in(&to).is_empty(), "{:?}", left_in(&to));
    }

    #[test]
    fn install_fails_cleanly_when_the_download_fails() {
        let dir = temp();
        let to = dir.path().join("mfg-unlocker");
        // Nothing listens on port 9 of this PC: the connection is refused at once.
        let source = Source::Download {
            url: Some("http://127.0.0.1:9/MFGUnlocker-v1.7.2.zip".into()),
        };
        let e = install(&to, &source).unwrap_err().to_string();
        assert!(
            e.contains("the download failed") || e.contains("Unable to connect"),
            "{e}"
        );
        assert!(left_in(&to).is_empty(), "{:?}", left_in(&to));
    }

    #[test]
    fn a_failed_install_keeps_an_unverified_file_unverified() {
        let dir = temp();
        let to = dir.path().join("mfg-unlocker");
        std::fs::create_dir_all(&to).unwrap();
        fake_dll(&to);
        assert!(install(&to, &Source::Package(dir.path().join("missing.zip"))).is_err());
        assert!(matches!(
            state(&to),
            State::Unverified(Refused::WrongHash { .. })
        ));
    }

    /// The development PC: the copy VIctory-NVIDIA installed is the pinned file (read only).
    #[test]
    #[ignore = "needs MFG Unlocker v1.7.2 in %LOCALAPPDATA%\\victory\\mfg-unlocker"]
    fn development_pc_copy_is_verified() {
        assert!(matches!(state(&home().unwrap()), State::Verified { .. }));
    }

    /// Downloads the real release from GitHub into a temporary folder (needs the network;
    /// not run unless asked).
    #[test]
    #[ignore = "downloads about 5 MB from GitHub"]
    fn the_real_release_installs_and_verifies() {
        let dir = temp();
        assert_eq!(
            install(dir.path(), &Source::Download { url: None }).unwrap(),
            Installed::Fetched
        );
        assert!(matches!(state(dir.path()), State::Verified { .. }));
        remove(dir.path(), None).unwrap();
    }

    // ---- Stage 3: the conditions, one by one ----

    struct Fake {
        card: Option<RealAdapter>,
        hags: Option<bool>,
        interposer: Result<(), String>,
    }

    fn card(vendor: u32, device: u32) -> RealAdapter {
        RealAdapter {
            luid: 0xd548,
            id: PciId::new(vendor, device),
            subsystem: 0x147a_10de,
            revision: 0xa1,
            dedicated_memory: 8 << 30,
            description: "NVIDIA GeForce RTX 3060 Ti".into(),
        }
    }

    /// The development PC as it is: RTX 3060 Ti, HAGS on, Streamline there.
    fn rtx_3060_ti() -> Fake {
        Fake {
            card: Some(card(0x10de, 0x2486)),
            hags: Some(true),
            interposer: Ok(()),
        }
    }

    impl Probe for Fake {
        fn host_adapter(&self) -> Option<RealAdapter> {
            self.card.clone()
        }
        fn hags(&self) -> Option<bool> {
            self.hags
        }
        fn interposer(&self, _: &Path) -> Result<(), String> {
            self.interposer.clone()
        }
    }

    /// A start with everything the mod needs, as the launcher would set it.
    fn wanted() -> Request {
        Request {
            enabled: true,
            dlss: true,
            framegen: true,
            fsr_framegen: false,
            line: true,
            streamline_dir: PathBuf::from(r"C:\sl"),
            adapter_named: None,
            frames: None,
        }
    }

    // ---- Stage 4a: the multiplier, the mod's settings, the launcher's check ----

    #[test]
    fn the_multiplier_asked_for() {
        let with = |v: Option<&str>| Request {
            frames: v.map(str::to_owned),
            ..wanted()
        };
        assert_eq!(with(None).multiplier(), Ok(2));
        assert_eq!(with(Some("")).multiplier(), Ok(2));
        for n in 2..=6 {
            assert_eq!(with(Some(&format!(" {n} "))).multiplier(), Ok(n));
        }
        for v in ["1", "7", "0", "abc", "2.5", "-2"] {
            assert_eq!(
                with(Some(v)).multiplier(),
                Err(Refusal::BadMultiplier(v.to_owned()))
            );
            // Refused, not loaded at another multiplier.
            assert_eq!(
                gate(&with(Some(v)), &rtx_3060_ti()).unwrap_err(),
                Refusal::BadMultiplier(v.to_owned())
            );
        }
        assert!(gate(&with(Some("6")), &rtx_3060_ti()).is_ok());
        assert_eq!(
            Request::from_vars(|n| (n == "VICTORY_FRAMEGEN_FRAMES").then(|| "4".to_owned()))
                .multiplier(),
            Ok(4)
        );
    }

    #[test]
    fn the_mods_settings_are_pinned_to_the_multiplier() {
        let dir = temp();
        pin_settings(dir.path(), 3).unwrap();
        let universal = std::fs::read_to_string(dir.path().join("RTXMFG-Universal.json")).unwrap();
        assert!(
            universal.contains("\"followGame\":false,\"mode\":\"fixed\",\"multiplier\":3,")
                && universal.contains("\"version\":13"),
            "{universal}"
        );
        let ui = std::fs::read_to_string(dir.path().join("RTXMFG-UI.ini")).unwrap();
        assert!(
            ui.contains("FollowGameMode=0\r\nMultiplier=3\r\nDynamicMode=0"),
            "{ui}"
        );
        let compat = std::fs::read_to_string(dir.path().join("RTX40MFG-UI.ini")).unwrap();
        assert!(
            compat.contains("[Compatibility]\r\nGpuNameOverride=0")
                && compat.contains("[Overlay]\r\nFirstLaunchMenuShown=1"),
            "{compat}"
        );
        // Nothing of the player's to keep: no backups.
        assert!(!dir.path().join("RTXMFG-UI.ini.foxhound-backup").exists());
        assert!(pin_settings(dir.path(), 7).is_err() && pin_settings(dir.path(), 1).is_err());
    }

    #[test]
    fn the_players_own_settings_are_kept_once() {
        let dir = temp();
        // As the mod left them after run 1: 4x from its menu, name override on, the menu's layout.
        std::fs::write(
            dir.path().join("RTXMFG-UI.ini"),
            "[RTXMFG]\r\nMultiplier=4\r\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("RTX40MFG-UI.ini"),
            "[Overlay]\r\nFirstLaunchMenuShown=1\r\nLayoutScale=1.000000\r\n[Compatibility]\r\nGpuNameOverride=1\r\n[Keybinds]\r\nRaiseMultiplier=Ctrl+0x21\r\n",
        )
        .unwrap();
        pin_settings(dir.path(), 2).unwrap();
        let compat = std::fs::read_to_string(dir.path().join("RTX40MFG-UI.ini")).unwrap();
        assert!(
            compat.contains("GpuNameOverride=0") && !compat.contains("GpuNameOverride=1"),
            "{compat}"
        );
        assert!(
            compat.contains("LayoutScale=1.000000") && compat.contains("RaiseMultiplier=Ctrl+0x21"),
            "other lines kept: {compat}"
        );
        // The mod's menu on F8, not on Backspace (Foxhound's keyboard B button), in its [Overlay] section.
        assert!(
            compat.contains(
                "[Overlay]\r\nFirstLaunchMenuShown=1\r\nLayoutScale=1.000000\r\nToggleKey=119\r\n"
            ),
            "{compat}"
        );
        let backup = dir.path().join("RTXMFG-UI.ini.foxhound-backup");
        assert_eq!(
            std::fs::read_to_string(&backup).unwrap(),
            "[RTXMFG]\r\nMultiplier=4\r\n"
        );
        // The next start does not overwrite the player's backup with Foxhound's own file.
        pin_settings(dir.path(), 5).unwrap();
        assert_eq!(
            std::fs::read_to_string(&backup).unwrap(),
            "[RTXMFG]\r\nMultiplier=4\r\n"
        );
        assert!(
            std::fs::read_to_string(dir.path().join("RTXMFG-UI.ini"))
                .unwrap()
                .contains("Multiplier=5")
        );
        assert!(!dir.path().join("RTXMFG-UI.ini.part").exists());
    }

    #[test]
    fn settings_that_cannot_be_written_refuse_the_mod() {
        let dir = temp();
        // The folder is not there (or not writable): refused, nothing half written.
        let gone = dir.path().join("no such folder");
        assert!(pin_settings(&gone, 2).is_err());
        assert!(!gone.exists());
        // A folder where the file should be.
        std::fs::create_dir(dir.path().join("RTXMFG-Universal.json")).unwrap();
        assert!(pin_settings(dir.path(), 2).is_err());
    }

    #[test]
    fn ini_lines_set_in_their_section() {
        assert_eq!(
            set_ini("", "Compatibility", "GpuNameOverride", "0"),
            "[Compatibility]\r\nGpuNameOverride=0\r\n"
        );
        assert_eq!(
            set_ini(
                "[Overlay]\r\nA=1\r\n",
                "Compatibility",
                "GpuNameOverride",
                "0"
            ),
            "[Overlay]\r\nA=1\r\n\r\n[Compatibility]\r\nGpuNameOverride=0\r\n"
        );
        assert_eq!(
            set_ini(
                "[Compatibility]\r\nGpuNameOverride=1\r\nRtx30FlipMetering=0\r\n",
                "Compatibility",
                "GpuNameOverride",
                "0"
            ),
            "[Compatibility]\r\nGpuNameOverride=0\r\nRtx30FlipMetering=0\r\n"
        );
        // Added at the end of its own section, not of the file; another section's same key untouched.
        assert_eq!(
            set_ini(
                "[Overlay]\r\nX=1\r\n\r\n[Other]\r\nFirstLaunchMenuShown=0\r\n",
                "Overlay",
                "FirstLaunchMenuShown",
                "1"
            ),
            "[Overlay]\r\nX=1\r\nFirstLaunchMenuShown=1\r\n\r\n[Other]\r\nFirstLaunchMenuShown=0\r\n"
        );
        assert_eq!(
            set_ini(
                "[overlay]\nfirstlaunchmenushown = 0\n",
                "Overlay",
                "FirstLaunchMenuShown",
                "1"
            ),
            "[overlay]\r\nFirstLaunchMenuShown=1\r\n"
        );
    }

    // ---- Stage 4b: fingerprint, probe, history ----

    /// The development PC's setup: RTX 3060 Ti FE, driver 621.40, Streamline 2.14.16, the pinned mod.
    fn setup() -> Fingerprint {
        Fingerprint {
            card: "10DE:2486:147A10DE:A1".into(),
            driver: "32.0.16.2140".into(),
            streamline: "2.14.16.0 0123456789ABCDEF".into(),
            mod_: format!("1.7.2 {}", &PINNED.dll_sha256[..16]),
        }
    }

    fn probed(fp: &Fingerprint, ok: bool, max: Option<u32>, reason: Option<&str>) -> String {
        probe_json(&fp.id(), Some(fp), ok, max, reason, std::time::UNIX_EPOCH)
    }

    fn report(fp: &str, asked: u32, observed: &str, ok: bool, seconds: u32) -> String {
        format!(
            "{{\"version\":1,\"fingerprint\":\"{fp}\",\"requested_multiplier\":{asked},\"observed_multiplier\":{observed},\"as_requested\":{ok},\"frame_generation_seconds\":{seconds},\"driver_max_generated\":5}}\n"
        )
    }

    #[test]
    fn the_fingerprint_of_this_setup() {
        let real = card(0x10de, 0x2486);
        let dir = temp();
        let fp = Fingerprint::of(&real, Some("32.0.16.2140".into()), dir.path());
        assert_eq!(fp.card, "10DE:2486:147A10DE:A1");
        assert_eq!(fp.streamline, "missing");
        assert!(fp.mod_.starts_with("1.7.2 A9B1C01727FA7276"));
        assert_eq!(fp.id().len(), 16);
        assert_eq!(fp.id(), fp.clone().id(), "the same setup, the same name");
        assert_eq!(Fingerprint::of(&real, None, dir.path()).driver, "unknown");
    }

    #[test]
    fn any_change_of_the_setup_changes_the_fingerprint() {
        let base = setup();
        let changed = [
            Fingerprint {
                driver: "32.0.16.2150".into(),
                ..setup()
            },
            Fingerprint {
                streamline: "2.15.0.0 FEDCBA9876543210".into(),
                ..setup()
            },
            Fingerprint {
                mod_: "1.8.0 0000000000000000".into(),
                ..setup()
            },
            Fingerprint {
                card: "10DE:2489:147A10DE:A1".into(),
                ..setup()
            },
        ];
        for other in &changed {
            assert_ne!(other.id(), base.id(), "{other:?}");
        }
    }

    #[test]
    fn streamline_is_named_by_version_and_contents() {
        let dir = temp();
        // A file with a VS_FIXEDFILEINFO of 2.14.16.0 in it.
        let mut bytes = vec![0u8; 64];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((2u32 << 16) | 14).to_le_bytes());
        bytes.extend_from_slice(&(16u32 << 16).to_le_bytes());
        std::fs::write(dir.path().join("sl.dlss_g.dll"), &bytes).unwrap();
        let one = streamline_identity(dir.path());
        assert!(one.starts_with("2.14.16.0 "), "{one}");
        // The same version with other bytes (another build): another name.
        bytes.push(1);
        std::fs::write(dir.path().join("sl.dlss_g.dll"), &bytes).unwrap();
        assert_ne!(streamline_identity(dir.path()), one);
        assert_eq!(file_version(b"no version here"), None);
    }

    #[test]
    fn a_probe_for_this_setup_gives_its_multipliers() {
        let fp = setup();
        let state = probe_state(Some(&probed(&fp, true, Some(5), None)), &fp.id());
        assert_eq!(state, ProbeState::Ok(5));
        assert_eq!(state.most(), 6);
        assert_eq!(
            probe_state(Some(&probed(&fp, true, Some(3), None)), &fp.id()).most(),
            4
        );
        assert_eq!(
            probe_state(Some(&probed(&fp, true, Some(1), None)), &fp.id()).most(),
            2
        );
    }

    #[test]
    fn no_probe_or_another_setups_probe_means_2x_until_probed() {
        let fp = setup();
        assert_eq!(probe_state(None, &fp.id()), ProbeState::Needed);
        assert_eq!(ProbeState::Needed.most(), 2);
        // Probed with the driver before an update: not this setup.
        let before = Fingerprint {
            driver: "32.0.16.2100".into(),
            ..setup()
        };
        assert_eq!(
            probe_state(Some(&probed(&before, true, Some(5), None)), &fp.id()),
            ProbeState::Needed
        );
        // The mod updated: likewise.
        let old_mod = Fingerprint {
            mod_: "1.7.1 0000000000000000".into(),
            ..setup()
        };
        assert_eq!(
            probe_state(Some(&probed(&old_mod, true, Some(5), None)), &fp.id()),
            ProbeState::Needed
        );
    }

    #[test]
    fn a_failed_or_invalid_probe_falls_back_to_2x() {
        let fp = setup();
        let failed = probe_state(
            Some(&probed(&fp, false, None, Some("HAGS is off"))),
            &fp.id(),
        );
        assert_eq!(failed, ProbeState::Failed("HAGS is off".into()));
        assert_eq!(failed.most(), 2);
        // ok, but an answer that cannot be: refused, 2x.
        for bad in [Some(0), Some(6), Some(99), None] {
            let state = probe_state(Some(&probed(&fp, true, bad, None)), &fp.id());
            assert!(matches!(state, ProbeState::Failed(_)), "{bad:?}: {state:?}");
            assert_eq!(state.most(), 2);
        }
        // Text that is not a probe result.
        assert!(matches!(
            probe_state(Some("garbage"), &fp.id()),
            ProbeState::Needed
        ));
        assert!(matches!(
            probe_state(Some(""), &fp.id()),
            ProbeState::Needed
        ));
    }

    #[test]
    fn what_the_probe_read_is_judged() {
        assert_eq!(probe_answer(5), (true, Some(5), None));
        assert_eq!(probe_answer(1), (true, Some(1), None));
        assert!(!probe_answer(0).0 && probe_answer(0).2.is_some());
        assert!(!probe_answer(7).0);
        // What is kept says what it means.
        let fp = setup();
        let text = probed(&fp, true, Some(5), None);
        assert!(
            text.contains("\"most\":6")
                && text.contains("experimental")
                && text.contains("not frames shown in a game"),
            "{text}"
        );
        assert!(probed(&fp, false, None, Some("x")).contains("\"most\":2"));
    }

    #[test]
    fn available_until_a_game_shows_it() {
        let fp = setup();
        let state = ProbeState::Ok(5);
        let none = offered(&state, &BTreeMap::new());
        assert_eq!(none.len(), 5);
        assert!(none.iter().all(|(_, s)| *s == Shown::Available));
        // Run B: 2x shown at 2.00 for 150 s.
        let history = merge_report(
            None,
            Some(&report(&fp.id(), 2, "2.00", true, 150)),
            &fp.id(),
        )
        .unwrap();
        let map = read_history(Some(&history), &fp.id());
        let list = offered(&state, &map);
        assert_eq!(list[0], (2, Shown::Confirmed(2.0)));
        assert_eq!(list[1], (3, Shown::Available));
        // 6x asked, 4.1 shown: not as requested, kept beside 2x's confirmation.
        let history = merge_report(
            Some(&history),
            Some(&report(&fp.id(), 6, "4.10", false, 60)),
            &fp.id(),
        )
        .unwrap();
        let map = read_history(Some(&history), &fp.id());
        assert_eq!(offered(&state, &map)[4], (6, Shown::NotAsRequested(4.1)));
        assert_eq!(offered(&state, &map)[0], (2, Shown::Confirmed(2.0)));
    }

    #[test]
    fn what_games_showed_counts_only_for_the_same_setup() {
        let fp = setup();
        let history =
            merge_report(None, Some(&report(&fp.id(), 3, "3.00", true, 60)), &fp.id()).unwrap();
        // A driver update: the earlier confirmation counts for nothing.
        let updated = Fingerprint {
            driver: "32.0.16.2200".into(),
            ..setup()
        };
        assert!(read_history(Some(&history), &updated.id()).is_empty());
        // A report of another setup is not taken; nor one of under 10 s.
        assert!(
            merge_report(
                None,
                Some(&report(&updated.id(), 3, "3.00", true, 60)),
                &fp.id()
            )
            .is_none()
        );
        assert!(
            merge_report(None, Some(&report(&fp.id(), 3, "3.00", true, 9)), &fp.id()).is_none()
        );
        assert!(merge_report(None, None, &fp.id()).is_none());
        // Without a probe for this setup, only 2x is offered, whatever games showed before.
        let map = read_history(Some(&history), &fp.id());
        assert_eq!(
            offered(&ProbeState::Needed, &map),
            vec![(2, Shown::Available)]
        );
    }

    #[test]
    fn the_launchers_check() {
        let dir = temp();
        let fp = setup();
        let json = check_json(&rtx_3060_ti(), dir.path(), Some(&fp));
        assert!(json.contains("\"eligible\":true,\"reason\":null"), "{json}");
        assert!(
            json.contains("\"pci\":\"10DE:2486\",\"rtx_series\":30"),
            "{json}"
        );
        assert!(
            json.contains("\"installed\":\"not_installed\"") && json.contains("\"hags\":true"),
            "{json}"
        );
        // Not probed yet: probe needed, 2x only.
        assert!(json.contains("\"probe\":\"needed\",\"probe_reason\":null,\"most\":2,\"multipliers\":[{\"x\":2,\"state\":\"available\"}]"), "{json}");
        // Probed for this setup: up to 6x, all available.
        std::fs::write(dir.path().join(PROBE), probed(&fp, true, Some(5), None)).unwrap();
        let json = check_json(&rtx_3060_ti(), dir.path(), Some(&fp));
        assert!(
            json.contains("\"probe\":\"ok\"")
                && json.contains("\"most\":6")
                && json.contains("{\"x\":6,\"state\":\"available\"}"),
            "{json}"
        );
        // A game's report for this setup: 2x confirmed (and kept in the history).
        std::fs::write(
            dir.path().join(REPORT),
            report(&fp.id(), 2, "2.00", true, 150),
        )
        .unwrap();
        let json = check_json(&rtx_3060_ti(), dir.path(), Some(&fp));
        assert!(
            json.contains("{\"x\":2,\"state\":\"confirmed\",\"observed\":2.00}"),
            "{json}"
        );
        assert!(dir.path().join(HISTORY).is_file());
        // The driver updated: probe needed again, 2x only, the confirmation no longer counts.
        let updated = Fingerprint {
            driver: "32.0.16.2200".into(),
            ..setup()
        };
        let json = check_json(&rtx_3060_ti(), dir.path(), Some(&updated));
        assert!(
            json.contains("\"probe\":\"needed\"")
                && json.contains("\"multipliers\":[{\"x\":2,\"state\":\"available\"}]"),
            "{json}"
        );
        // A failed probe for this setup: 2x, and why.
        std::fs::write(
            dir.path().join(PROBE),
            probed(&updated, false, None, Some("Streamline is not ready")),
        )
        .unwrap();
        let json = check_json(&rtx_3060_ti(), dir.path(), Some(&updated));
        assert!(
            json.contains(
                "\"probe\":\"failed\",\"probe_reason\":\"Streamline is not ready\",\"most\":2"
            ),
            "{json}"
        );
        // Not eligible: no multipliers at all, and why.
        let ada = Fake {
            card: Some(card(0x10de, 0x2684)),
            ..rtx_3060_ti()
        };
        let json = check_json(&ada, dir.path(), Some(&fp));
        assert!(
            json.contains("\"eligible\":false")
                && json.contains("RTX 40")
                && json.contains("\"multipliers\":[]"),
            "{json}"
        );
        let amd = Fake {
            card: Some(card(0x1002, 0x73bf)),
            ..rtx_3060_ti()
        };
        assert!(check_json(&amd, dir.path(), Some(&fp)).contains("\"rtx_series\":null"));
        let hags_off = Fake {
            hags: Some(false),
            ..rtx_3060_ti()
        };
        assert!(check_json(&hags_off, dir.path(), Some(&fp)).contains("\"eligible\":false"));
        let none = Fake {
            card: None,
            ..rtx_3060_ti()
        };
        let json = check_json(&none, dir.path(), None);
        assert!(
            json.contains("\"card\":null") && json.contains("\"fingerprint\":null"),
            "{json}"
        );
        fake_dll(dir.path());
        assert!(
            check_json(&rtx_3060_ti(), dir.path(), Some(&fp))
                .contains("\"installed\":\"unverified\"")
        );
    }

    #[test]
    fn small_json_of_ours_is_read() {
        assert_eq!(
            json_text("{\"id\":\"ab12\",\"x\":1}", "id").as_deref(),
            Some("ab12")
        );
        assert_eq!(json_text("{\"id\":null}", "id"), None);
        assert_eq!(
            json_decimal("{\"observed_multiplier\":2.00,", "observed_multiplier"),
            Some(2.0)
        );
        assert_eq!(json_decimal("{}", "observed_multiplier"), None);
    }
    #[test]
    fn numbers_read_from_our_json() {
        assert_eq!(
            json_number("{\"driver_max_generated\":5}", "driver_max_generated"),
            Some(5)
        );
        assert_eq!(
            json_number("{\"driver_max_generated\":null}", "driver_max_generated"),
            None
        );
        assert_eq!(json_number("{}", "driver_max_generated"), None);
    }

    #[test]
    fn every_condition_met_on_the_rtx_3060_ti() {
        let real = gate(&wanted(), &rtx_3060_ti()).unwrap();
        assert_eq!(real.id, PciId::new(0x10de, 0x2486));
    }

    #[test]
    fn condition_1_off_by_default() {
        assert_eq!(
            Request::from_vars(|_| None),
            Request {
                streamline_dir: PathBuf::from(victory_hle::streamline::DEFAULT_DIR),
                ..Request::default()
            }
        );
        assert_eq!(
            gate(
                &Request {
                    enabled: false,
                    ..wanted()
                },
                &rtx_3060_ti()
            )
            .unwrap_err(),
            Refusal::NotEnabled
        );
        // Off: nothing is done, said or written.
        assert!(matches!(
            load_if_enabled(&Request {
                enabled: false,
                ..wanted()
            }),
            Outcome::Off
        ));
        assert!(outcome_lines(&Outcome::Off).is_empty());
        for value in ["0", "", "true", "yes", "2"] {
            assert!(
                !Request::from_vars(|n| (n == "VICTORY_MFG_UNLOCKER").then(|| value.to_owned()))
                    .enabled,
                "{value:?}"
            );
        }
    }

    #[test]
    fn condition_2_never_without_dlss_frame_generation() {
        let fake = rtx_3060_ti();
        assert_eq!(
            gate(
                &Request {
                    framegen: false,
                    ..wanted()
                },
                &fake
            )
            .unwrap_err(),
            Refusal::NoFrameGeneration
        );
        assert_eq!(
            gate(
                &Request {
                    dlss: false,
                    ..wanted()
                },
                &fake
            )
            .unwrap_err(),
            Refusal::NoDlss
        );
        assert_eq!(
            gate(
                &Request {
                    fsr_framegen: true,
                    ..wanted()
                },
                &fake
            )
            .unwrap_err(),
            Refusal::FsrChosen
        );
        assert_eq!(
            gate(
                &Request {
                    dlss: false,
                    framegen: false,
                    ..wanted()
                },
                &fake
            )
            .unwrap_err(),
            Refusal::NoDlss
        );
    }

    #[test]
    fn condition_3_the_line_of_submissions() {
        assert_eq!(
            gate(
                &Request {
                    line: false,
                    ..wanted()
                },
                &rtx_3060_ti()
            )
            .unwrap_err(),
            Refusal::NoSubmissionLine
        );
        let vars =
            |thin: &'static str| move |n: &str| (n == "VICTORY_THIN").then(|| thin.to_owned());
        assert!(Request::from_vars(vars("1")).line);
        // As the layer reads it: exactly "1".
        assert!(!Request::from_vars(vars(" 1")).line);
        assert!(Request::from_vars(|n| (n == "VICTORY_ASYNC_SUBMIT").then(|| "1".to_owned())).line);
    }

    #[test]
    fn condition_4_streamline_ready() {
        let fake = Fake {
            interposer: Err("no sl.interposer.dll in C:\\sl".into()),
            ..rtx_3060_ti()
        };
        assert!(
            matches!(gate(&wanted(), &fake).unwrap_err(), Refusal::Streamline(why) if why.contains("sl.interposer.dll"))
        );
    }

    #[test]
    fn condition_5_only_rtx_20_and_30_by_pci_id() {
        let with = |vendor, device| Fake {
            card: Some(card(vendor, device)),
            ..rtx_3060_ti()
        };
        // RTX 20 and 30 pass.
        for device in [0x1e04, 0x1f08, 0x2204, 0x2489, 0x2504, 0x25a9] {
            assert!(
                gate(&wanted(), &with(0x10de, device)).is_ok(),
                "{device:04X}"
            );
        }
        // RTX 40 (including the ID the mod reports) and 50: NVIDIA's own frame generation.
        for (device, series) in [(0x2684, 40), (0x2882, 40), (0x2b85, 50), (0x2d04, 50)] {
            match gate(&wanted(), &with(0x10de, device)).unwrap_err() {
                Refusal::NvidiaOffersFrameGeneration(_, arch) => assert_eq!(arch.series(), series),
                other => panic!("{device:04X}: {other:?}"),
            }
        }
        assert!(
            matches!(
                gate(&wanted(), &with(0x10de, 0x1f0a)).unwrap_err(),
                Refusal::NotRtx(_)
            ),
            "GTX 1650 on TU106"
        );
        assert!(
            matches!(
                gate(&wanted(), &with(0x10de, 0x25a6)).unwrap_err(),
                Refusal::NotRtx(_)
            ),
            "MX570"
        );
        assert!(matches!(
            gate(&wanted(), &with(0x10de, 0x3000)).unwrap_err(),
            Refusal::UnknownNvidia(_)
        ));
        assert!(matches!(
            gate(&wanted(), &with(0x1002, 0x73bf)).unwrap_err(),
            Refusal::NotNvidia(_)
        ));
        assert!(matches!(
            gate(&wanted(), &with(0x8086, 0x56a0)).unwrap_err(),
            Refusal::NotNvidia(_)
        ));
        // The name is never read: an RTX 30 ID with another name passes, an RTX 40 ID named "3060 Ti" does not.
        let mut renamed = card(0x10de, 0x2684);
        renamed.description = "NVIDIA GeForce RTX 3060 Ti".into();
        assert!(
            gate(
                &wanted(),
                &Fake {
                    card: Some(renamed),
                    ..rtx_3060_ti()
                }
            )
            .is_err()
        );
        assert_eq!(
            gate(
                &wanted(),
                &Fake {
                    card: None,
                    ..rtx_3060_ti()
                }
            )
            .unwrap_err(),
            Refusal::NoAdapter
        );
    }

    #[test]
    fn condition_6_no_card_picked_by_name() {
        let request = Request {
            adapter_named: Some("3060".into()),
            ..wanted()
        };
        assert_eq!(
            gate(&request, &rtx_3060_ti()).unwrap_err(),
            Refusal::AdapterNamed("3060".into())
        );
        assert_eq!(
            Request::from_vars(|n| (n == "VICTORY_ADAPTER").then(|| " ".to_owned())).adapter_named,
            None
        );
    }

    #[test]
    fn condition_7_hardware_gpu_scheduling() {
        assert_eq!(
            gate(
                &wanted(),
                &Fake {
                    hags: Some(false),
                    ..rtx_3060_ti()
                }
            )
            .unwrap_err(),
            Refusal::HagsOff
        );
        assert_eq!(
            gate(
                &wanted(),
                &Fake {
                    hags: None,
                    ..rtx_3060_ti()
                }
            )
            .unwrap_err(),
            Refusal::HagsUnknown
        );
        assert_eq!(hags_value(Some(2)), Some(true));
        assert_eq!(hags_value(Some(1)), Some(false));
        assert_eq!(hags_value(Some(0)), None);
        assert_eq!(hags_value(None), None);
    }

    /// A small Windows DLL, copied: something real to load in place of the mod.
    fn system_dll(dir: &Path) -> (PathBuf, String) {
        let system = std::env::var_os("SystemRoot")
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        let bytes = std::fs::read(system.join("System32").join("msimg32.dll")).unwrap();
        let path = dir.join("stand-in.dll");
        std::fs::write(&path, &bytes).unwrap();
        (path, sha256_hex(&bytes).unwrap())
    }

    fn free(module: usize) {
        use windows_sys::Win32::Foundation::FreeLibrary;
        // SAFETY: a module this test loaded.
        unsafe { FreeLibrary(module as _) };
    }

    fn loaded_from(path: &Path) -> bool {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a NUL-terminated path.
        !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null()
    }

    #[test]
    fn condition_8_only_the_checked_file_is_loaded() {
        let dir = temp();
        let (path, hash) = system_dll(dir.path());
        let module = load_verified(&path, &hash).expect("the checked stand-in loads");
        assert!(loaded_from(&path));
        free(module);
        assert!(!loaded_from(&path));
    }

    #[test]
    fn condition_8_a_wrong_file_is_never_loaded() {
        let dir = temp();
        let (path, _) = system_dll(dir.path());
        // The real DLL, but not the pinned file: refused before Windows sees it.
        assert!(matches!(
            load_verified(&path, PINNED.dll_sha256),
            Err(LoadError::Refused(Refused::WrongHash { .. }))
        ));
        assert!(!loaded_from(&path));
        assert_eq!(
            load_verified(&dir.path().join(DLL), ABC),
            Err(LoadError::Refused(Refused::Missing))
        );
    }

    #[test]
    fn a_file_windows_will_not_load_is_a_load_failure() {
        let dir = temp();
        let path = dir.path().join("not-a-dll.dll");
        std::fs::write(&path, b"abc").unwrap();
        // The right hash, but not a program: ERROR_BAD_EXE_FORMAT (193).
        assert_eq!(load_verified(&path, ABC), Err(LoadError::Windows(193)));
    }

    #[test]
    fn what_a_start_says() {
        let refused = outcome_lines(&Outcome::Refused(Refusal::NoFrameGeneration)).join("\n");
        assert!(
            refused.contains("NOT loaded")
                && refused.contains("never loaded without it")
                && refused.contains("no other frame generation"),
            "{refused}"
        );
        let real = card(0x10de, 0x2486);
        let mut faked = card(0x10de, 0x2684);
        faked.description = "NVIDIA GeForce RTX 4090".into();
        let loaded = outcome_lines(&Outcome::Loaded {
            real: real.clone(),
            reported_now: Some(faked),
        })
        .join("\n");
        assert!(
            loaded.contains("Real card: NVIDIA GeForce RTX 3060 Ti [10DE:2486]"),
            "{loaded}"
        );
        assert!(
            loaded.contains("EXPERIMENTAL") && loaded.contains("Loaded is not working"),
            "{loaded}"
        );
        assert!(
            loaded.contains("\"NVIDIA GeForce RTX 4090\" [10DE:2684]")
                && loaded.contains("goes by the real one, 10DE:2486"),
            "{loaded}"
        );
        // Nothing faked yet: no such line.
        let plain = outcome_lines(&Outcome::Loaded {
            real: real.clone(),
            reported_now: Some(real),
        })
        .join("\n");
        assert!(!plain.contains("describe this card as"), "{plain}");
    }

    #[test]
    fn last_run_records_the_real_card_and_no_success_claim() {
        let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000);
        let mut faked = card(0x10de, 0x2684);
        faked.description = "NVIDIA \"RTX\" 4090\\".into();
        let json = last_run_json(
            &Outcome::Loaded {
                real: card(0x10de, 0x2486),
                reported_now: Some(faked),
            },
            Some(2),
            at,
        );
        assert!(json.contains("\"requested_multiplier\":2"), "{json}");
        assert!(
            json.contains("\"state\":\"loaded\"") && json.contains("\"unix_time\":1800000000"),
            "{json}"
        );
        assert!(
            json.contains(
                "\"real_card\":{\"name\":\"NVIDIA GeForce RTX 3060 Ti\",\"pci\":\"10DE:2486\"}"
            ),
            "{json}"
        );
        assert!(
            json.contains("\"name\":\"NVIDIA \\\"RTX\\\" 4090\\\\\""),
            "escaped: {json}"
        );
        // Loading says nothing of frames shown: that is the layer's report, written while playing.
        assert!(
            json.contains("\"frame_generation_report\":\"frame-generation.json\"")
                && !json.contains("verified"),
            "{json}"
        );
        let json = last_run_json(&Outcome::Refused(Refusal::HagsOff), None, at);
        assert!(json.contains("\"requested_multiplier\":null"), "{json}");
        assert!(
            json.contains("\"state\":\"refused\"")
                && json.contains("\"real_card\":null")
                && json.contains("scheduling is off"),
            "{json}"
        );
        assert_eq!(json_string("a\nb"), "\"a\\u000ab\"");
    }

    #[test]
    fn the_mods_folder_never_loads_the_mod() {
        let dir = temp();
        assert!(
            is_the_mod(&dir.path().join("mfgunlocker.DLL")),
            "by name, whether or not it is there"
        );
        std::fs::write(dir.path().join("renamed.dll"), b"x").unwrap();
        assert!(!is_the_mod(&dir.path().join("renamed.dll")));
        assert!(!is_the_mod(&dir.path().join("SomeOtherMod.dll")));
    }

    /// The development PC: the gate as this PC answers it, the mod's DLL not loaded (read only).
    #[test]
    #[ignore = "needs the development PC (RTX 3060 Ti, HAGS on, Streamline in VICTORY_STREAMLINE_DIR)"]
    fn development_pc_passes_conditions_1_to_7() {
        let request = Request {
            streamline_dir: std::env::var_os("VICTORY_STREAMLINE_DIR")
                .map(PathBuf::from)
                .unwrap(),
            ..wanted()
        };
        let real = gate(&request, &System).unwrap();
        assert_eq!(real.id, PciId::new(0x10de, 0x2486));
        assert!(verify_against(&home().unwrap().join(DLL), PINNED.dll_sha256).is_ok());
    }
}
