//! cpuscan: which CPU extensions does a 64-bit PE image's code use?
//!
//! Reads the executable you name, decodes its code sections (function by
//! function from the exception table, then the gaps between functions),
//! and prints TOTALS ONLY: counts per extension, per mnemonic, how many
//! sites are shorter than 5 bytes (too short for a `jmp rel32` patch) and
//! how many regions are affected. It prints no addresses, no bytes and no
//! disassembly, and writes nothing, in line with docs/asset-policy.md.
//!
//! Usage: cpuscan <image.exe> [--top N]

use iced_x86::{Decoder, DecoderOptions, Instruction};
use std::collections::HashMap;

const MEM_EXECUTE: u32 = 0x2000_0000;

/// Extensions the target CPU (Ivy Bridge i7-3770) lacks, or that are
/// AMD-only. Matched on the name iced-x86 gives each feature.
fn is_missing(name: &str) -> bool {
    name.starts_with("AVX512")
        || matches!(
            name,
            "AVX2"
                | "FMA"
                | "BMI1"
                | "BMI2"
                | "LZCNT"
                | "MOVBE"
                | "ADX"
                | "SHA"
                | "RDSEED"
                | "CLFLUSHOPT"
                | "CLWB"
                | "CLZERO"
                | "MONITORX"
                | "SSE4A"
                | "RDPRU"
                | "RDPID"
                | "XOP"
                | "FMA4"
                | "VAES"
                | "VPCLMULQDQ"
                | "GFNI"
                | "WBNOINVD"
        )
}

struct Section {
    vaddr: u32,
    vsize: u32,
    raw_ptr: u32,
    raw_size: u32,
    chars: u32,
}

struct Pe {
    sections: Vec<Section>,
    pdata_rva: u32,
    pdata_size: u32,
}

fn rd16(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}

fn rd32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn parse_pe(b: &[u8]) -> Result<Pe, String> {
    let bad = || "not a valid PE32+ (64-bit) image".to_string();
    if b.get(0..2) != Some(&b"MZ"[..]) {
        return Err(bad());
    }
    let pe = rd32(b, 0x3c).ok_or_else(bad)? as usize;
    if b.get(pe..pe + 4) != Some(&b"PE\0\0"[..]) {
        return Err(bad());
    }
    let nsec = rd16(b, pe + 6).ok_or_else(bad)? as usize;
    let opt_size = rd16(b, pe + 20).ok_or_else(bad)? as usize;
    let opt = pe + 24;
    if rd16(b, opt) != Some(0x20b) {
        return Err(bad());
    }
    // Data directory 3 is the exception table (.pdata).
    let pdata_rva = rd32(b, opt + 112 + 3 * 8).ok_or_else(bad)?;
    let pdata_size = rd32(b, opt + 112 + 3 * 8 + 4).ok_or_else(bad)?;
    let mut sections = Vec::new();
    for i in 0..nsec {
        let s = opt + opt_size + i * 40;
        sections.push(Section {
            vsize: rd32(b, s + 8).ok_or_else(bad)?,
            vaddr: rd32(b, s + 12).ok_or_else(bad)?,
            raw_size: rd32(b, s + 16).ok_or_else(bad)?,
            raw_ptr: rd32(b, s + 20).ok_or_else(bad)?,
            chars: rd32(b, s + 36).ok_or_else(bad)?,
        });
    }
    Ok(Pe {
        sections,
        pdata_rva,
        pdata_size,
    })
}

/// The file bytes of RVAs `start..end` inside section `s`, clipped to what
/// the file really holds.
fn bytes_for<'a>(b: &'a [u8], s: &Section, start: u32, end: u32) -> Option<&'a [u8]> {
    let avail_end = s.vaddr.checked_add(s.vsize.min(s.raw_size))?;
    let end = end.min(avail_end);
    if start < s.vaddr || start >= end {
        return None;
    }
    let off = (s.raw_ptr as usize).checked_add((start - s.vaddr) as usize)?;
    b.get(off..off.checked_add((end - start) as usize)?)
}

struct Stat {
    name: String,
    missing: bool,
    count: u64,
    short: u64,
    regions: u64,
    last_region: u64,
}

#[derive(Default)]
struct Totals {
    code_bytes: u64,
    insns: u64,
    invalid: u64,
    functions: u64,
    gaps: u64,
    flagged: u64,
    flagged_in_gaps: u64,
    feats: HashMap<u32, Stat>,
    mnemonics: HashMap<u32, (String, u64)>,
}

fn scan_region(code: &[u8], ip: u64, region: u64, in_gap: bool, t: &mut Totals) {
    t.code_bytes += code.len() as u64;
    let mut dec = Decoder::with_ip(64, code, ip, DecoderOptions::NONE);
    let mut ins = Instruction::default();
    while dec.can_decode() {
        dec.decode_out(&mut ins);
        t.insns += 1;
        if ins.is_invalid() {
            t.invalid += 1;
            continue;
        }
        let short = ins.len() < 5;
        let mut any_missing = false;
        for &f in ins.cpuid_features() {
            let e = t.feats.entry(f as u32).or_insert_with(|| {
                let name = format!("{f:?}");
                Stat {
                    missing: is_missing(&name),
                    name,
                    count: 0,
                    short: 0,
                    regions: 0,
                    last_region: u64::MAX,
                }
            });
            e.count += 1;
            if short {
                e.short += 1;
            }
            if e.last_region != region {
                e.last_region = region;
                e.regions += 1;
            }
            any_missing |= e.missing;
        }
        if any_missing {
            t.flagged += 1;
            if in_gap {
                t.flagged_in_gaps += 1;
            }
            let m = ins.mnemonic();
            t.mnemonics
                .entry(m as u32)
                .or_insert_with(|| (format!("{m:?}"), 0))
                .1 += 1;
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let mut top = 40usize;
    while let Some(a) = args.next() {
        if a == "--top" {
            top = args.next().and_then(|v| v.parse().ok()).unwrap_or(40);
        } else {
            path = Some(a);
        }
    }
    let Some(path) = path else {
        eprintln!("usage: cpuscan <image.exe> [--top N]");
        std::process::exit(2);
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("cannot read the file: {e}");
            std::process::exit(1);
        }
    };
    let pe = match parse_pe(&bytes) {
        Ok(pe) => pe,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    // Function ranges from the exception table.
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    if let Some(sec) = pe.sections.iter().find(|s| {
        pe.pdata_rva >= s.vaddr && pe.pdata_rva < s.vaddr.saturating_add(s.vsize.max(s.raw_size))
    }) {
        if let Some(data) = bytes_for(&bytes, sec, pe.pdata_rva, pe.pdata_rva + pe.pdata_size) {
            for chunk in data.chunks_exact(12) {
                let begin = rd32(chunk, 0).unwrap_or(0);
                let end = rd32(chunk, 4).unwrap_or(0);
                if end > begin {
                    ranges.push((begin, end));
                }
            }
        }
    }
    ranges.sort_unstable();

    let mut t = Totals::default();
    let mut region = 0u64;
    for s in pe.sections.iter().filter(|s| s.chars & MEM_EXECUTE != 0) {
        let sec_start = s.vaddr;
        let sec_end = s.vaddr.saturating_add(s.vsize.min(s.raw_size));
        let mut cur = sec_start;
        let scan = |from: u32, to: u32, in_gap: bool, t: &mut Totals, region: &mut u64| {
            if let Some(code) = bytes_for(&bytes, s, from, to) {
                *region += 1;
                if in_gap {
                    t.gaps += 1;
                } else {
                    t.functions += 1;
                }
                scan_region(code, from as u64, *region, in_gap, t);
            }
        };
        for &(bg, en) in ranges.iter().filter(|r| r.0 >= sec_start && r.0 < sec_end) {
            let bg = bg.max(cur);
            let en = en.min(sec_end);
            if bg > cur {
                scan(cur, bg, true, &mut t, &mut region);
            }
            if en > bg {
                scan(bg, en, false, &mut t, &mut region);
                cur = en;
            }
        }
        if cur < sec_end {
            scan(cur, sec_end, true, &mut t, &mut region);
        }
    }

    println!("== cpuscan totals (no addresses, bytes or disassembly are printed) ==");
    println!("code bytes scanned : {}", t.code_bytes);
    println!("instructions       : {}", t.insns);
    println!("undecodable        : {}", t.invalid);
    println!("functions (pdata)  : {}", t.functions);
    println!("gap regions        : {}", t.gaps);
    let pct = if t.insns > 0 {
        t.flagged as f64 * 100.0 / t.insns as f64
    } else {
        0.0
    };
    println!(
        "instructions needing handling on an Ivy Bridge CPU: {} ({pct:.2}%), {} of them in gaps",
        t.flagged, t.flagged_in_gaps
    );

    let mut feats: Vec<&Stat> = t.feats.values().collect();
    feats.sort_by(|a, b| b.count.cmp(&a.count));
    println!("\n== extensions the CPU LACKS (*) : count, shorter than 5 bytes, regions touched ==");
    for s in feats.iter().filter(|s| s.missing) {
        println!(
            "* {:<14} {:>10} {:>10} {:>8}",
            s.name, s.count, s.short, s.regions
        );
    }
    println!("\n== other extensions (top 15) ==");
    for s in feats.iter().filter(|s| !s.missing).take(15) {
        println!(
            "  {:<14} {:>10} {:>10} {:>8}",
            s.name, s.count, s.short, s.regions
        );
    }

    let mut mn: Vec<&(String, u64)> = t.mnemonics.values().collect();
    mn.sort_by(|a, b| b.1.cmp(&a.1));
    println!("\n== most common instructions among those the CPU lacks (top {top}) ==");
    for (name, n) in mn.iter().take(top).map(|m| (&m.0, m.1)) {
        println!("  {name:<18} {n:>10}");
    }

    let count_of = |wanted: &str| {
        mn.iter()
            .filter(|m| m.0.eq_ignore_ascii_case(wanted))
            .map(|m| m.1)
            .sum::<u64>()
    };
    println!(
        "\n== silent-divergence sites: these do NOT fault on this CPU (they run as BSR/BSF) ==\n  lzcnt {:>10}\n  tzcnt {:>10}",
        count_of("Lzcnt"),
        count_of("Tzcnt")
    );
}
