//! What a graphics card is, by its PCI vendor and device IDs: never by its name.
//!
//! A card's name is not evidence of what it is. A third-party mod in the
//! process (MFG Unlocker, docs/MFG-INTEGRATION-PLAN.md) answers DXGI's
//! `GetDesc*` for the executable with another card's name *and* device ID
//! (an RTX 3060 Ti is reported as "NVIDIA GeForce RTX 4090", 0x2684). So:
//!
//! - [`classify`] tells a card's architecture from its vendor and device ID
//!   alone, by the chip ranges of the PCI ID database
//!   (<https://github.com/pciutils/pciids>, version 2026.11.30), with the
//!   cards inside an RTX chip's range that are not RTX cards (GTX 16 on TU106,
//!   CMP, MX570) listed as such. An ID outside the known ranges is
//!   [`Kind::NvidiaUnknown`]: callers that decide anything from it must refuse
//!   (fail closed).
//! - [`snapshot`] records every hardware adapter as DXGI describes it the
//!   first time it is called, and returns that same record for the rest of the
//!   process: called before any mod is loaded, it keeps the real IDs.
//!
//! [`snapshot`] is taken only by a start with MFG Unlocker turned on (`victory`'s mfg.rs),
//! before the mod is loaded; other starts never call it.

use std::fmt;

/// NVIDIA's PCI vendor ID.
pub const NVIDIA: u32 = 0x10de;
/// AMD's PCI vendor IDs (graphics, and the one some APUs report).
pub const AMD: u32 = 0x1002;
pub const AMD_ALT: u32 = 0x1022;
/// Intel's PCI vendor ID.
pub const INTEL: u32 = 0x8086;
/// Microsoft's (the Basic Render Driver, WARP).
pub const MICROSOFT: u32 = 0x1414;

/// A card's PCI vendor and device ID, shown as `10DE:2486`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PciId {
    pub vendor: u32,
    pub device: u32,
}

impl PciId {
    pub const fn new(vendor: u32, device: u32) -> Self {
        Self { vendor, device }
    }

    pub fn vendor(self) -> Vendor {
        Vendor::of(self.vendor)
    }

    pub fn kind(self) -> Kind {
        classify(self.vendor, self.device)
    }
}

impl fmt::Display for PciId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04X}:{:04X}", self.vendor, self.device)
    }
}

/// Who made the card, by its PCI vendor ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Microsoft,
    Other(u32),
}

impl Vendor {
    pub fn of(vendor: u32) -> Self {
        match vendor {
            NVIDIA => Self::Nvidia,
            AMD | AMD_ALT => Self::Amd,
            INTEL => Self::Intel,
            MICROSOFT => Self::Microsoft,
            other => Self::Other(other),
        }
    }
}

/// The NVIDIA architectures with RTX graphics cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Architecture {
    /// GeForce RTX 20, Quadro RTX.
    Turing,
    /// GeForce RTX 30 (and the RTX 2050, a GA107), RTX A series.
    Ampere,
    /// GeForce RTX 40, RTX Ada Generation.
    Ada,
    /// GeForce RTX 50, RTX PRO Blackwell.
    Blackwell,
}

impl Architecture {
    /// The GeForce series of the architecture: 20, 30, 40 or 50. (By chip, not
    /// by marketing name: an RTX 2050 is an Ampere card, series 30 here.)
    pub fn series(self) -> u32 {
        match self {
            Self::Turing => 20,
            Self::Ampere => 30,
            Self::Ada => 40,
            Self::Blackwell => 50,
        }
    }

    /// NVIDIA offers DLSS Frame Generation on it (Ada and later).
    pub fn nvidia_frame_generation(self) -> bool {
        self >= Self::Ada
    }

    /// NVIDIA offers DLSS Multi Frame Generation (3x and more) on it.
    pub fn nvidia_multi_frame_generation(self) -> bool {
        self >= Self::Blackwell
    }
}

/// What [`classify`] makes of a vendor and device ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An NVIDIA RTX card: its architecture and chip.
    Rtx {
        arch: Architecture,
        chip: &'static str,
    },
    /// An NVIDIA card known not to be an RTX graphics card (GTX, MX, CMP,
    /// data-centre parts, older generations), and its chip where known.
    NvidiaNotRtx { chip: &'static str },
    /// An NVIDIA device ID none of the known ranges holds.
    NvidiaUnknown,
    /// Not an NVIDIA card.
    NotNvidia(Vendor),
}

impl Kind {
    /// The RTX architecture, `None` for anything else.
    pub fn rtx_architecture(self) -> Option<Architecture> {
        match self {
            Self::Rtx { arch, .. } => Some(arch),
            _ => None,
        }
    }
}

/// A range of NVIDIA device IDs belonging to one chip.
struct Range {
    first: u32,
    last: u32,
    chip: &'static str,
    /// `Some`: an RTX chip of that architecture; `None`: a chip without RTX graphics.
    arch: Option<Architecture>,
}

const fn rtx(first: u32, last: u32, chip: &'static str, arch: Architecture) -> Range {
    Range {
        first,
        last,
        chip,
        arch: Some(arch),
    }
}

const fn not_rtx(first: u32, last: u32, chip: &'static str) -> Range {
    Range {
        first,
        last,
        chip,
        arch: None,
    }
}

use Architecture::{Ada, Ampere, Blackwell, Turing};

/// NVIDIA's chips by device-ID range (pci.ids 2026.11.30). Ranges do not overlap.
const RANGES: &[Range] = &[
    // Pascal and Volta: no RTX.
    not_rtx(0x1580, 0x15ff, "GP100"),
    not_rtx(0x1b00, 0x1dff, "Pascal/Volta"),
    // Turing.
    rtx(0x1e00, 0x1e7f, "TU102", Turing),
    rtx(0x1e80, 0x1eff, "TU104", Turing),
    rtx(0x1f00, 0x1f7f, "TU106", Turing),
    not_rtx(0x1f80, 0x1fff, "TU117"),
    // Ampere: GA100 is a compute part without RTX graphics.
    not_rtx(0x2080, 0x20ff, "GA100"),
    not_rtx(0x2180, 0x21ff, "TU116"),
    rtx(0x2200, 0x223f, "GA102", Ampere),
    // Hopper.
    not_rtx(0x2300, 0x233f, "GH100"),
    rtx(0x2400, 0x247f, "GA103", Ampere),
    rtx(0x2480, 0x24ff, "GA104", Ampere),
    rtx(0x2500, 0x257f, "GA106", Ampere),
    rtx(0x2580, 0x25ff, "GA107", Ampere),
    // Ada.
    rtx(0x2680, 0x26ff, "AD102", Ada),
    rtx(0x2700, 0x277f, "AD103", Ada),
    rtx(0x2780, 0x27ff, "AD104", Ada),
    rtx(0x2800, 0x287f, "AD106", Ada),
    rtx(0x2880, 0x28ff, "AD107", Ada),
    // Blackwell: GB100 is a data-centre part.
    not_rtx(0x2900, 0x29ff, "GB100"),
    rtx(0x2b80, 0x2bff, "GB202", Blackwell),
    rtx(0x2c00, 0x2cff, "GB203", Blackwell),
    rtx(0x2d00, 0x2d7f, "GB206", Blackwell),
    rtx(0x2d80, 0x2dff, "GB207", Blackwell),
    rtx(0x2f00, 0x2f7f, "GB205", Blackwell),
];

/// Device IDs inside an RTX chip's range that are not RTX graphics cards
/// (pci.ids 2026.11.30): the TU106 parts without "RTX" in their entry (two of
/// them GTX 16, one a CMP mining card, two unnamed), and the GA107 MX570s.
const NOT_RTX_IN_RTX_RANGE: &[u32] = &[0x1f04, 0x1f09, 0x1f0a, 0x1f0b, 0x1f2e, 0x25a6, 0x25aa];

/// What a card is, from its PCI vendor and device ID only.
pub fn classify(vendor: u32, device: u32) -> Kind {
    if vendor != NVIDIA {
        return Kind::NotNvidia(Vendor::of(vendor));
    }
    let Some(range) = RANGES.iter().find(|r| (r.first..=r.last).contains(&device)) else {
        return Kind::NvidiaUnknown;
    };
    match range.arch {
        Some(arch) if !NOT_RTX_IN_RTX_RANGE.contains(&device) => Kind::Rtx {
            arch,
            chip: range.chip,
        },
        _ => Kind::NvidiaNotRtx { chip: range.chip },
    }
}

/// A hardware adapter as DXGI described it when [`snapshot`] was first taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RealAdapter {
    /// The adapter's LUID (high part in the upper 32 bits), the key to find it again.
    pub luid: u64,
    pub id: PciId,
    pub subsystem: u32,
    pub revision: u32,
    /// Its own memory, in bytes.
    pub dedicated_memory: u64,
    /// DXGI's description: for logs only, never for a decision.
    pub description: String,
}

impl RealAdapter {
    pub fn kind(&self) -> Kind {
        self.id.kind()
    }
}

impl fmt::Display for RealAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", self.description, self.id)
    }
}

/// An adapter LUID as one number (high part in the upper 32 bits).
pub fn luid_value(low: u32, high: i32) -> u64 {
    (u64::from(high as u32) << 32) | u64::from(low)
}

static SNAPSHOT: std::sync::OnceLock<Vec<RealAdapter>> = std::sync::OnceLock::new();

/// Every hardware adapter (software adapters left out), as DXGI described them
/// the first time this was called in this process; the same list from then on.
/// Empty where DXGI could not be asked (and on other systems).
pub fn snapshot() -> &'static [RealAdapter] {
    SNAPSHOT.get_or_init(|| {
        let adapters = enumerate();
        for a in &adapters {
            tracing::info!(adapter = %a, kind = ?a.kind(), luid = a.luid, "adapter identity recorded (by PCI ID)");
        }
        adapters
    })
}

/// Whether [`snapshot`] has been taken in this process.
pub fn snapshot_taken() -> bool {
    SNAPSHOT.get().is_some()
}

/// The adapter of this LUID in the [`snapshot`].
pub fn by_luid(luid: u64) -> Option<&'static RealAdapter> {
    snapshot().iter().find(|a| a.luid == luid)
}

/// The hardware adapters as DXGI describes them *now*, not recorded: after a
/// mod changed what DXGI says, compared with the [`snapshot`] to tell that it did.
pub fn as_reported_now() -> Vec<RealAdapter> {
    enumerate()
}

/// The graphics driver's version for the adapter of this LUID, as Windows shows it
/// ("32.0.16.2140"): DXGI's user-mode driver version. `None` where it cannot be asked.
pub fn driver_version(luid: u64) -> Option<String> {
    driver_version_of(luid)
}

/// A driver version (four 16-bit parts, high first) as text.
pub fn version_text(umd: i64) -> String {
    let v = umd as u64;
    format!(
        "{}.{}.{}.{}",
        v >> 48,
        (v >> 32) & 0xffff,
        (v >> 16) & 0xffff,
        v & 0xffff
    )
}

#[cfg(windows)]
fn driver_version_of(luid: u64) -> Option<String> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIDevice, IDXGIFactory1};
    use windows::core::Interface;
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for i in 0.. {
            let adapter = factory.EnumAdapters1(i).ok()?;
            let desc = adapter.GetDesc1().ok()?;
            if luid_value(desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart) == luid {
                return adapter
                    .CheckInterfaceSupport(&IDXGIDevice::IID)
                    .ok()
                    .map(version_text);
            }
        }
    }
    None
}

#[cfg(not(windows))]
fn driver_version_of(_: u64) -> Option<String> {
    None
}

/// The adapter the host device is made on when none is named (`VICTORY_ADAPTER`
/// unset): the one with the most memory of its own, the first of equals, as
/// `victory_shader::emit::host::hardware_adapter` picks it.
pub fn largest(adapters: &[RealAdapter]) -> Option<&RealAdapter> {
    let mut best: Option<&RealAdapter> = None;
    for a in adapters {
        if best.is_none_or(|b| a.dedicated_memory > b.dedicated_memory) {
            best = Some(a);
        }
    }
    best
}

#[cfg(windows)]
fn enumerate() -> Vec<RealAdapter> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };
    // SAFETY: plain DXGI queries.
    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(error = %e, "adapter identity: DXGI factory not made; no adapters recorded");
            return Vec::new();
        }
    };
    let mut adapters = Vec::new();
    for i in 0.. {
        // SAFETY: as above.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
            break;
        };
        // SAFETY: as above.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
            continue;
        }
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        adapters.push(RealAdapter {
            luid: luid_value(desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart),
            id: PciId::new(desc.VendorId, desc.DeviceId),
            subsystem: desc.SubSysId,
            revision: desc.Revision,
            dedicated_memory: desc.DedicatedVideoMemory as u64,
            description: String::from_utf16_lossy(&desc.Description[..len]),
        });
    }
    adapters
}

#[cfg(not(windows))]
fn enumerate() -> Vec<RealAdapter> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arch(device: u32) -> Option<Architecture> {
        classify(NVIDIA, device).rtx_architecture()
    }

    #[test]
    fn rtx_3060_ti_founders_edition() {
        // The development PC: PCI\VEN_10DE&DEV_2486&SUBSYS_147A10DE.
        let id = PciId::new(0x10de, 0x2486);
        assert_eq!(
            id.kind(),
            Kind::Rtx {
                arch: Ampere,
                chip: "GA104"
            }
        );
        assert_eq!(id.to_string(), "10DE:2486");
        assert_eq!(Ampere.series(), 30);
        assert!(!Ampere.nvidia_frame_generation());
    }

    #[test]
    fn rtx_20_series() {
        // TITAN RTX, 2080 Ti, 2080, 2070 SUPER, 2060 (TU104), 2070, 2060 12GB, 2060 SUPER, 2060 Mobile, Quadro RTX 6000/8000.
        for device in [
            0x1e02, 0x1e04, 0x1e82, 0x1e84, 0x1e89, 0x1f02, 0x1f03, 0x1f06, 0x1f42, 0x1f11, 0x1e30,
        ] {
            assert_eq!(arch(device), Some(Turing), "{device:04X}");
        }
    }

    #[test]
    fn rtx_30_series() {
        // 3090 Ti, 3090, 3080, 3080 Ti, 3060 Ti (GA103), 3070 Ti, 3070, 3060 Ti, 3060 (GA104), 3060 Ti LHR,
        // 3060 Ti GDDR6X, 3060, 3050, 3050 8GB, RTX A6000, RTX 2050 (a GA107).
        for device in [
            0x2203, 0x2204, 0x2206, 0x2208, 0x2414, 0x2482, 0x2484, 0x2486, 0x2487, 0x2489, 0x24c9,
            0x2503, 0x2507, 0x2582, 0x2230, 0x25a9,
        ] {
            assert_eq!(arch(device), Some(Ampere), "{device:04X}");
        }
    }

    #[test]
    fn rtx_40_series() {
        // 4090, 4090 D, 4080 SUPER, 4080, 4070 Ti, 4070 SUPER, 4070, 4060 Ti, 4060, 4060 Mobile, RTX 6000 Ada.
        for device in [
            0x2684, 0x2685, 0x2702, 0x2704, 0x2782, 0x2783, 0x2786, 0x2803, 0x2882, 0x28a0, 0x26b1,
        ] {
            assert_eq!(arch(device), Some(Ada), "{device:04X}");
        }
        assert!(Ada.nvidia_frame_generation() && !Ada.nvidia_multi_frame_generation());
    }

    #[test]
    fn rtx_50_series() {
        // 5090, 5090 D, 5080, 5070 Ti, 5070, 5070 SUPER, 5060 Ti, 5060, 5050, 5090 Mobile, RTX PRO 6000.
        for device in [
            0x2b85, 0x2b87, 0x2c02, 0x2c05, 0x2f04, 0x2f02, 0x2d04, 0x2d05, 0x2d83, 0x2c18, 0x2bb1,
        ] {
            assert_eq!(arch(device), Some(Blackwell), "{device:04X}");
        }
        assert!(Blackwell.nvidia_multi_frame_generation());
    }

    #[test]
    fn the_id_mfg_unlocker_reports_is_an_rtx_4090() {
        // What a faked GetDesc says on an RTX 30 card: only a snapshot taken before the mod has the real ID.
        assert_eq!(arch(0x2684), Some(Ada));
        assert_ne!(arch(0x2684), arch(0x2486));
    }

    #[test]
    fn nvidia_cards_without_rtx() {
        for device in [
            0x1f0a, // GTX 1650 on TU106
            0x1f09, // GTX 1660 SUPER on TU106
            0x1f0b, // CMP 40HX
            0x1f82, // GTX 1650 (TU117)
            0x2182, // GTX 1660 Ti (TU116)
            0x2189, // CMP 30HX
            0x25a6, // MX570 (GA107)
            0x25aa, // MX570 A
            0x20b0, // A100
            0x2330, // H100
            0x2901, // B200
            0x1b80, // GTX 1080
            0x1d01, // GT 1030
        ] {
            assert!(
                matches!(classify(NVIDIA, device), Kind::NvidiaNotRtx { .. }),
                "{device:04X}"
            );
        }
    }

    #[test]
    fn unknown_nvidia_devices_are_not_guessed() {
        // Outside every known range: a new generation, an audio function, an integrated part.
        for device in [0x0000, 0x2a00, 0x2b00, 0x2e12, 0x2f80, 0x3000, 0xffff] {
            assert_eq!(
                classify(NVIDIA, device),
                Kind::NvidiaUnknown,
                "{device:04X}"
            );
        }
    }

    #[test]
    fn other_vendors() {
        // The same device number from another vendor is not an NVIDIA card.
        assert_eq!(classify(AMD, 0x2486), Kind::NotNvidia(Vendor::Amd));
        assert_eq!(classify(AMD_ALT, 0x73bf), Kind::NotNvidia(Vendor::Amd));
        assert_eq!(classify(INTEL, 0x56a0), Kind::NotNvidia(Vendor::Intel));
        assert_eq!(
            classify(MICROSOFT, 0x008c),
            Kind::NotNvidia(Vendor::Microsoft)
        );
        assert_eq!(
            classify(0x5143, 0x0001),
            Kind::NotNvidia(Vendor::Other(0x5143))
        );
    }

    #[test]
    fn ranges_are_ordered_and_do_not_overlap() {
        for pair in RANGES.windows(2) {
            assert!(
                pair[0].first <= pair[0].last && pair[0].last < pair[1].first,
                "{} / {}",
                pair[0].chip,
                pair[1].chip
            );
        }
        for &device in NOT_RTX_IN_RTX_RANGE {
            let range = RANGES.iter().find(|r| (r.first..=r.last).contains(&device));
            assert!(
                range.is_some_and(|r| r.arch.is_some()),
                "{device:04X} is listed but not in an RTX range"
            );
        }
    }

    fn adapter(device: u32, memory: u64) -> RealAdapter {
        RealAdapter {
            luid: u64::from(device),
            id: PciId::new(NVIDIA, device),
            subsystem: 0,
            revision: 0,
            dedicated_memory: memory,
            description: String::new(),
        }
    }

    #[test]
    fn the_host_card_is_the_largest_and_the_first_of_equals() {
        let intel = RealAdapter {
            id: PciId::new(INTEL, 0x56a0),
            ..adapter(1, 128 << 20)
        };
        let cards = [intel, adapter(0x2486, 8 << 30), adapter(0x2684, 8 << 30)];
        assert_eq!(largest(&cards).map(|a| a.id.device), Some(0x2486));
        assert_eq!(largest(&cards[..1]).map(|a| a.id.vendor), Some(INTEL));
        assert!(largest(&[]).is_none());
    }

    #[test]
    fn driver_versions_as_windows_shows_them() {
        // NVIDIA 621.40 on the development PC: 32.0.16.2140.
        let umd = (32i64 << 48) | (16 << 16) | 2140;
        assert_eq!(version_text(umd), "32.0.16.2140");
        assert_eq!(version_text(-1), "65535.65535.65535.65535");
    }

    #[test]
    fn luids_keep_both_halves() {
        assert_eq!(luid_value(0x0000_d548, 0), 0xd548);
        assert_eq!(luid_value(1, 2), 0x0000_0002_0000_0001);
        assert_eq!(luid_value(0, -1), 0xffff_ffff_0000_0000);
    }

    #[test]
    fn the_snapshot_is_taken_once() {
        let first = snapshot();
        assert!(snapshot_taken());
        assert!(std::ptr::eq(first, snapshot()));
        for a in first {
            assert_eq!(by_luid(a.luid), Some(a));
        }
    }

    /// On the development PC only (`cargo test -p victory-gpu -- --ignored`): the
    /// RTX 3060 Ti Founders Edition is found by its IDs.
    #[test]
    #[ignore = "needs the development PC's RTX 3060 Ti"]
    fn development_pc_has_its_rtx_3060_ti() {
        let card = snapshot()
            .iter()
            .find(|a| a.id == PciId::new(NVIDIA, 0x2486))
            .expect("10DE:2486 among the adapters");
        assert_eq!(card.kind().rtx_architecture(), Some(Ampere));
        assert_eq!(card.subsystem, 0x147a_10de);
    }
}
