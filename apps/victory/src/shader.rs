//! Survey shader containers: bitcode, console additions and native code.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use victory_game::sgd5;
use victory_shader::gfx10::{self, Instruction};
use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderError, native_programs};

/// Files above this size are skipped (read whole into memory for now).
pub(crate) const MAX_FILE: u64 = 2 << 30;

type ErrorCounts = BTreeMap<(&'static str, String), usize>;

/// A shader container in a file: as is, or packed in an SGD5 record.
pub(crate) enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    /// The declared container bytes; `None` if a packed record is corrupt.
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(record) => {
                let mut bytes = record.unpack()?;
                let (_, size) = Container::parse_with_size(&bytes).ok()?;
                bytes.truncate(size);
                Some(Cow::Owned(bytes))
            }
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    let raw = memchr::memmem::find_iter(data, b"DXBC").filter_map(|offset| {
        let (_, size) = Container::parse_with_size(&data[offset..]).ok()?;
        Some(Source::Raw {
            offset,
            data: &data[offset..offset + size],
        })
    });
    out.extend(raw);
    out
}

#[derive(Default)]
struct Totals {
    containers: usize,
    with_dxil_part: usize,
    with_bitcode: usize,
    standard_layout: usize,
    xdat: usize,
    xbop: usize,
    kinds: BTreeMap<String, usize>,
    with_native: usize,
    native_stages: BTreeMap<HwStage, usize>,
    dxil_errors: ErrorCounts,
    native_errors: ErrorCounts,
    decoded: usize,
    instructions: usize,
    unnamed: BTreeMap<OpcodeKey, UnnamedOpcode>,
    decode_errors: ErrorCounts,
    files_with_shaders: usize,
}

#[derive(Default)]
struct UnnamedOpcode {
    occurrences: usize,
    example: Option<OpcodeExample>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct OpcodeKey {
    encoding: String,
    opcode: u16,
    stage: HwStage,
    wave64: bool,
}

struct OpcodeExample {
    hash: String,
    offset: usize,
}

#[derive(Default)]
struct ScanStats {
    files_seen: usize,
    files_scanned: usize,
    bytes_read: u64,
    oversized_files: usize,
    unreadable_files: usize,
    traversal_failures: usize,
    corrupt_records: usize,
}

pub fn run(paths: Vec<PathBuf>, verbose: bool, disasm: bool, json_output: bool) -> Result<()> {
    let paths = match crate::default_paths(paths) {
        Ok(paths) => paths,
        Err(error) => {
            if json_output {
                let issue = json!({
                    "kind": "setup_error",
                    "path": null,
                    "message": format!("{error:#}"),
                });
                write_json_report(&ScanStats::default(), &Totals::default(), &[], &[issue])?;
            }
            return Err(error);
        }
    };

    let mut t = Totals::default();
    let mut scan = ScanStats::default();
    let mut containers = Vec::new();
    let mut errors = Vec::new();
    let mut fatal_error = None;

    // `VICTORY_SHADER_ONLY=<hash>,<hash>`: only the containers with these hashes (the 16
    // digits a run's log names a shader by); `VICTORY_SHADER_SAVE=<folder>`: each one's
    // bytes written there as `<hash>.bin`.
    let only: Option<Vec<String>> = std::env::var("VICTORY_SHADER_ONLY").ok().map(|v| {
        v.split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    let save = std::env::var_os("VICTORY_SHADER_SAVE").map(PathBuf::from);
    let mut save_ready = false;
    if let Some(dir) = save.as_ref().filter(|_| only.is_some()) {
        match victory_core::ensure_outside_repo(dir).map_err(anyhow::Error::from) {
            Ok(()) => save_ready = true,
            Err(error) if !json_output => return Err(error),
            Err(error) => {
                let message = format!("{error:#}");
                record_issue(
                    &mut errors,
                    true,
                    json!({
                        "kind": "save_error",
                        "path": dir.display().to_string(),
                        "message": message,
                    }),
                    format!(
                        "cannot prepare shader save folder {}: {error:#}",
                        dir.display()
                    ),
                );
                fatal_error = Some(error);
            }
        }
    }

    for root in &paths {
        for result in walkdir::WalkDir::new(root) {
            let entry = match result {
                Ok(entry) => entry,
                Err(error) => {
                    scan.traversal_failures += 1;
                    let path = error.path().unwrap_or(root).display().to_string();
                    let message = error.to_string();
                    record_issue(
                        &mut errors,
                        json_output,
                        json!({
                            "kind": "traversal_failure",
                            "path": path,
                            "message": message,
                        }),
                        format!("cannot traverse {}: {error}", path),
                    );
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                continue;
            }

            scan.files_seen += 1;
            let path = entry.path();
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) => {
                    scan.unreadable_files += 1;
                    let path_text = path.display().to_string();
                    let message = format!("cannot read file metadata: {error}");
                    record_issue(
                        &mut errors,
                        json_output,
                        json!({
                            "kind": "unreadable_file",
                            "path": path_text,
                            "message": message,
                        }),
                        format!("unreadable file {}: {error}", path.display()),
                    );
                    continue;
                }
            };
            if metadata.len() > MAX_FILE {
                scan.oversized_files += 1;
                let path_text = path.display().to_string();
                let message = format!(
                    "file is {} bytes; limit is {MAX_FILE} bytes",
                    metadata.len()
                );
                record_issue(
                    &mut errors,
                    json_output,
                    json!({
                        "kind": "oversized_file",
                        "path": path_text,
                        "size_bytes": metadata.len(),
                        "limit_bytes": MAX_FILE,
                        "message": message,
                    }),
                    format!("skipping large file {} ({message})", path.display()),
                );
                continue;
            }
            let data = match std::fs::read(path) {
                Ok(data) => data,
                Err(error) => {
                    scan.unreadable_files += 1;
                    let path_text = path.display().to_string();
                    let message = format!("cannot read file: {error}");
                    record_issue(
                        &mut errors,
                        json_output,
                        json!({
                            "kind": "unreadable_file",
                            "path": path_text,
                            "message": message,
                        }),
                        format!("unreadable file {}: {error}", path.display()),
                    );
                    continue;
                }
            };
            scan.files_scanned += 1;
            scan.bytes_read = scan.bytes_read.saturating_add(data.len() as u64);

            let mut found_here = 0;
            for source in sources(&data) {
                let source_label = source.label();
                let source_is_packed = matches!(&source, Source::Packed(_));
                let Some(bytes) = source.bytes() else {
                    scan.corrupt_records += 1;
                    let path_text = path.display().to_string();
                    let message =
                        "record could not be unpacked or does not contain a valid DXBC container";
                    record_issue(
                        &mut errors,
                        json_output,
                        json!({
                            "kind": "corrupt_record",
                            "path": path_text,
                            "source": source_label,
                            "message": message,
                        }),
                        format!(
                            "corrupt record {}{}: {message}",
                            path.display(),
                            source.label()
                        ),
                    );
                    continue;
                };
                let container = match Container::parse_with_size(&bytes) {
                    Ok((container, _)) => container,
                    Err(error) => {
                        if source_is_packed {
                            scan.corrupt_records += 1;
                            let path_text = path.display().to_string();
                            let message = error.to_string();
                            record_issue(
                                &mut errors,
                                json_output,
                                json!({
                                    "kind": "corrupt_record",
                                    "path": path_text,
                                    "source": source_label,
                                    "message": message,
                                }),
                                format!(
                                    "corrupt record {}{}: {error}",
                                    path.display(),
                                    source.label()
                                ),
                            );
                        }
                        continue;
                    }
                };
                let hash = blake3::hash(&bytes).to_hex().to_string();
                let short_hash = &hash[..16];
                if let Some(only) = &only
                    && !only.iter().any(|wanted| wanted == short_hash)
                {
                    continue;
                }

                if let Some(dir) = save.as_ref().filter(|_| save_ready) {
                    let target = dir.join(format!("{short_hash}.bin"));
                    let save_result = std::fs::create_dir_all(dir)
                        .with_context(|| {
                            format!("cannot create shader save folder {}", dir.display())
                        })
                        .and_then(|()| {
                            std::fs::write(&target, &bytes).with_context(|| {
                                format!("cannot save shader to {}", target.display())
                            })
                        });
                    if let Err(error) = save_result {
                        if !json_output {
                            return Err(error);
                        }
                        let message = format!("{error:#}");
                        record_issue(
                            &mut errors,
                            true,
                            json!({
                                "kind": "save_error",
                                "path": target.display().to_string(),
                                "message": message,
                            }),
                            format!("{error:#}"),
                        );
                        if fatal_error.is_none() {
                            fatal_error = Some(error);
                        }
                    }
                }

                found_here += 1;
                t.containers += 1;
                let dxil = container
                    .part(FourCC::DXIL)
                    .or(container.part(FourCC::ACCC));
                t.with_dxil_part += usize::from(dxil.is_some());
                let (program, dxil_error) = match dxil {
                    Some(part) => match DxilProgram::parse(part.data) {
                        Ok(program) => (Some(program), None),
                        Err(error) => {
                            let category = error_category(&error);
                            *t.dxil_errors
                                .entry((category, error.to_string()))
                                .or_default() += 1;
                            (None, Some(error))
                        }
                    },
                    None => (None, None),
                };

                let mut listing = Vec::new();
                let mut native_program_rows = Vec::new();
                let mut native_error_message = None;
                // Independent of the bitcode: titles may strip it.
                let native = match dxil.map(|part| native_programs(part.data)) {
                    Some(Ok(programs)) if !programs.is_empty() => {
                        t.with_native += 1;
                        let mut list = Vec::new();
                        for native_program in &programs {
                            *t.native_stages.entry(native_program.stage).or_default() += 1;
                            list.push(format!(
                                "{:?} {} B",
                                native_program.stage,
                                native_program.code.len()
                            ));
                            if disasm && !json_output {
                                listing.push(format!(
                                    "    {:?} stage I/O: {:?}",
                                    native_program.stage, native_program.io
                                ));
                                listing.extend(
                                    native_program
                                        .layout
                                        .iter()
                                        .map(|parameter| format!("    {parameter:?}")),
                                );
                                listing.extend(
                                    native_program
                                        .used
                                        .iter()
                                        .map(|resource| format!("    {resource:?}")),
                                );
                            }

                            let (decode_status, instruction_count, decode_error, instructions) =
                                match gfx10::decode(&native_program.code) {
                                    Ok(instructions) => {
                                        t.decoded += 1;
                                        t.instructions += instructions.len();
                                        for instruction in
                                            instructions.iter().filter(|i| i.name().is_none())
                                        {
                                            record_unnamed_opcode(
                                                &mut t,
                                                instruction,
                                                native_program.stage,
                                                native_program.wave64,
                                                short_hash,
                                            );
                                        }
                                        if disasm && !json_output {
                                            listing.extend(instructions.iter().map(
                                                |instruction| {
                                                    format_instruction(
                                                        instruction,
                                                        native_program.wave64,
                                                    )
                                                },
                                            ));
                                        }
                                        let json_instructions = if json_output && disasm {
                                            instructions
                                                .iter()
                                                .map(|instruction| {
                                                    instruction_json(
                                                        instruction,
                                                        native_program.wave64,
                                                    )
                                                })
                                                .collect()
                                        } else {
                                            Vec::new()
                                        };
                                        (
                                            "decoded",
                                            Some(instructions.len()),
                                            None,
                                            json_instructions,
                                        )
                                    }
                                    Err(error) => {
                                        let category = error_category(&error);
                                        let message = error.to_string();
                                        *t.decode_errors
                                            .entry((category, message.clone()))
                                            .or_default() += 1;
                                        list.push(format!("({error})"));
                                        ("error", None, Some(message), Vec::new())
                                    }
                                };
                            if json_output {
                                native_program_rows.push(json!({
                                    "stage": format!("{:?}", native_program.stage),
                                    "wave_mode": wave_mode(native_program.wave64),
                                    "code_bytes": native_program.code.len(),
                                    "decode_status": decode_status,
                                    "instruction_count": instruction_count,
                                    "decode_error": decode_error,
                                    "instructions": instructions,
                                }));
                            }
                        }
                        format!(", native {}", list.join(" "))
                    }
                    Some(Err(error)) => {
                        let category = error_category(&error);
                        let message = error.to_string();
                        *t.native_errors
                            .entry((category, message.clone()))
                            .or_default() += 1;
                        native_error_message = Some(message);
                        format!(", native: {error}")
                    }
                    _ => String::new(),
                };

                if let Some(program) = &program {
                    t.with_bitcode += 1;
                    let extras = program.xbox_extras();
                    t.standard_layout += usize::from(program.is_standard_layout());
                    t.xdat += usize::from(extras.xdat);
                    t.xbop += usize::from(extras.xbop);
                    *t.kinds.entry(format!("{:?}", program.kind)).or_default() += 1;
                }
                let line = match (&program, &dxil_error) {
                    (Some(program), _) => {
                        let extras = program.xbox_extras();
                        format!(
                            "{:?} sm{}.{} bitcode {} B, xdat {}, xbop {}",
                            program.kind,
                            program.shader_model.0,
                            program.shader_model.1,
                            program.bitcode.len(),
                            extras.xdat,
                            extras.xbop
                        )
                    }
                    (None, Some(error)) => {
                        format!("DXIL parse failed: [{}] {error}", error_category(error))
                    }
                    (None, None) => "no parsable DXIL program".to_owned(),
                } + &native;

                if verbose && !json_output {
                    println!("{}{} #{}: {line}", path.display(), source_label, short_hash);
                    for line in &listing {
                        println!("{line}");
                    }
                }

                if json_output {
                    let native_status = if dxil.is_none() {
                        "missing_part"
                    } else if native_error_message.is_some() {
                        "error"
                    } else if native_program_rows.is_empty() {
                        "none"
                    } else {
                        "parsed"
                    };
                    let dxil_json = match (&program, &dxil_error) {
                        (Some(program), _) => {
                            let extras = program.xbox_extras();
                            json!({
                                "status": "parsed",
                                "kind": format!("{:?}", program.kind),
                                "shader_model": [program.shader_model.0, program.shader_model.1],
                                "bitcode_bytes": program.bitcode.len(),
                                "standard_layout": program.is_standard_layout(),
                                "xdat": extras.xdat,
                                "xbop": extras.xbop,
                            })
                        }
                        (None, Some(error)) => json!({
                            "status": "error",
                            "category": error_category(error),
                            "message": error.to_string(),
                        }),
                        (None, None) => json!({"status": "missing"}),
                    };
                    containers.push(json!({
                        "path": path.display().to_string(),
                        "source": source_label,
                        "hash": short_hash,
                        "size_bytes": bytes.len(),
                        "dxil": dxil_json,
                        "native": {
                            "status": native_status,
                            "error": native_error_message,
                            "programs": native_program_rows,
                        },
                    }));
                }
            }
            t.files_with_shaders += usize::from(found_here > 0);
        }
    }

    if json_output {
        write_json_report(&scan, &t, &containers, &errors)?;
    } else {
        print_human_report(&scan, &t);
    }

    if let Some(error) = fatal_error {
        Err(error)
    } else {
        Ok(())
    }
}

fn error_category(error: &ShaderError) -> &'static str {
    match error {
        ShaderError::NotDxbc => "not_dxbc",
        ShaderError::Malformed(_) => "malformed",
        ShaderError::Isa { .. } => "isa",
        ShaderError::Unsupported { .. } => "unsupported",
    }
}

fn wave_mode(wave64: bool) -> &'static str {
    if wave64 { "wave64" } else { "wave32" }
}

fn record_issue(errors: &mut Vec<Value>, json_output: bool, issue: Value, human: String) {
    if json_output {
        errors.push(issue);
    } else {
        eprintln!("{human}");
    }
}

fn error_rows(errors: &ErrorCounts) -> Vec<Value> {
    errors
        .iter()
        .map(|((category, message), count)| {
            json!({
                "category": category,
                "message": message,
                "count": count,
            })
        })
        .collect()
}

fn opcode_rows(t: &Totals) -> Vec<Value> {
    let mut opcodes: Vec<_> = t.unnamed.iter().collect();
    opcodes.sort_by(|(left_key, left), (right_key, right)| {
        right
            .occurrences
            .cmp(&left.occurrences)
            .then_with(|| left_key.cmp(right_key))
    });
    opcodes
        .into_iter()
        .map(|(key, stat)| {
            let example = stat.example.as_ref().map(|example| {
                json!({
                    "shader_hash": example.hash,
                    "stage": format!("{:?}", key.stage),
                    "wave_mode": wave_mode(key.wave64),
                    "instruction_offset": example.offset,
                })
            });
            json!({
                "encoding": key.encoding,
                "opcode": key.opcode,
                "opcode_hex": format!("{:#x}", key.opcode),
                "occurrences": stat.occurrences,
                "example": example,
            })
        })
        .collect()
}

fn record_unnamed_opcode(
    totals: &mut Totals,
    instruction: &Instruction,
    stage: HwStage,
    wave64: bool,
    hash: &str,
) {
    let key = OpcodeKey {
        encoding: format!("{:?}", instruction.encoding),
        opcode: instruction.opcode,
        stage,
        wave64,
    };
    let occurrence = totals.unnamed.entry(key).or_default();
    occurrence.occurrences += 1;
    if occurrence.example.is_none() {
        occurrence.example = Some(OpcodeExample {
            hash: hash.to_owned(),
            offset: instruction.offset,
        });
    }
}

fn write_json_report(
    scan: &ScanStats,
    t: &Totals,
    containers: &[Value],
    errors: &[Value],
) -> Result<()> {
    let report = json_report(scan, t, containers, errors);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn json_report(scan: &ScanStats, t: &Totals, containers: &[Value], errors: &[Value]) -> Value {
    let native_stages: BTreeMap<String, usize> = t
        .native_stages
        .iter()
        .map(|(stage, count)| (format!("{stage:?}"), *count))
        .collect();
    json!({
        "schema_version": 1,
        "scan": {
            "files_seen": scan.files_seen,
            "files_scanned": scan.files_scanned,
            "bytes_read": scan.bytes_read,
            "files_with_shaders": t.files_with_shaders,
            "oversized_files": scan.oversized_files,
            "unreadable_files": scan.unreadable_files,
            "traversal_failures": scan.traversal_failures,
            "corrupt_records": scan.corrupt_records,
        },
        "summary": {
            "containers": t.containers,
            "with_dxil_part": t.with_dxil_part,
            "with_bitcode": t.with_bitcode,
            "standard_layout": t.standard_layout,
            "xdat": t.xdat,
            "xbop": t.xbop,
            "kinds": t.kinds,
            "with_native": t.with_native,
            "native_stages": native_stages,
            "decoded_programs": t.decoded,
            "instructions": t.instructions,
        },
        "diagnostics": {
            "dxil_parse_errors": error_rows(&t.dxil_errors),
            "native_errors": error_rows(&t.native_errors),
            "decode_errors": error_rows(&t.decode_errors),
            "unnamed_opcodes": opcode_rows(t),
        },
        "containers": containers,
        "errors": errors,
    })
}

fn print_human_report(scan: &ScanStats, t: &Totals) {
    println!(
        "containers found       {} (in {} files)",
        t.containers, t.files_with_shaders
    );
    println!(
        "files scanned          {} of {} seen ({} bytes)",
        scan.files_scanned, scan.files_seen, scan.bytes_read
    );
    println!("  oversized files      {}", scan.oversized_files);
    println!("  unreadable files     {}", scan.unreadable_files);
    println!("  traversal failures   {}", scan.traversal_failures);
    println!("  corrupt records      {}", scan.corrupt_records);
    println!("  with DXIL part       {}", t.with_dxil_part);
    println!("  with LLVM bitcode    {}", t.with_bitcode);
    println!("  PC-standard layout   {}", t.standard_layout);
    println!("  XDAT prefix          {}", t.xdat);
    println!("  xbop trailer         {}", t.xbop);
    for (kind, count) in &t.kinds {
        println!("  {kind:<20} {count}");
    }
    println!("  with native code     {}", t.with_native);
    for (stage, count) in &t.native_stages {
        println!("    {:<18} {count}", format!("{stage:?}"));
    }
    print_error_counts("DXIL parse failed", &t.dxil_errors);
    print_error_counts("native unreadable", &t.native_errors);
    if t.with_native > 0 {
        println!(
            "  decoded programs     {} ({} instructions)",
            t.decoded, t.instructions
        );
        print_error_counts("decode failed", &t.decode_errors);
        for row in opcode_rows(t).iter().take(10) {
            let encoding = row["encoding"].as_str().unwrap_or("?");
            let opcode = row["opcode_hex"].as_str().unwrap_or("?");
            let occurrences = row["occurrences"].as_u64().unwrap_or(0);
            let example = &row["example"];
            println!(
                "  opcode not in table  {encoding} {opcode} x{occurrences} \
                 (example: stage {}, {}, hash={}, offset={:#x})",
                example["stage"].as_str().unwrap_or("?"),
                example["wave_mode"].as_str().unwrap_or("?"),
                example["shader_hash"].as_str().unwrap_or("?"),
                example["instruction_offset"].as_u64().unwrap_or(0),
            );
        }
    }
    if t.containers == 0 {
        println!("(none found: shaders may sit in compressed or encrypted archives)");
    }
}

fn print_error_counts(label: &str, errors: &ErrorCounts) {
    for ((category, message), count) in errors {
        println!("  {label:<20} {count}: [{category}] {message}");
    }
}

fn instruction_json(instruction: &Instruction, wave64: bool) -> Value {
    let text = match instruction.name() {
        Some(_) => instruction.text(wave64),
        None => format!("<{:?} {:#x}>", instruction.encoding, instruction.opcode),
    };
    json!({
        "offset": instruction.offset,
        "encoding": format!("{:?}", instruction.encoding),
        "opcode": instruction.opcode,
        "name": instruction.name(),
        "words": &instruction.words,
        "text": text,
    })
}

fn format_instruction(i: &Instruction, wave64: bool) -> String {
    let words: Vec<_> = i.words.iter().map(|w| format!("{w:08X}")).collect();
    let text = match i.name() {
        Some(_) => i.text(wave64),
        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
    };
    format!("    {:06x}: {:<44} {text}", i.offset, words.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashSet};
    use victory_shader::gfx10::Encoding;

    fn synthetic_container(fourcc: FourCC, body: &[u8]) -> Vec<u8> {
        let part_offset = 0x24usize;
        let total = part_offset + 8 + body.len();
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(b"DXBC");
        bytes.extend_from_slice(&[0; 16]);
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&(total as u32).to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(part_offset as u32).to_le_bytes());
        bytes.extend_from_slice(&fourcc.0);
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(body);
        bytes
    }

    fn stored_deflate(payload: &[u8]) -> Vec<u8> {
        let len = u16::try_from(payload.len()).unwrap();
        let mut stream = vec![0x01];
        stream.extend_from_slice(&len.to_le_bytes());
        stream.extend_from_slice(&(!len).to_le_bytes());
        stream.extend_from_slice(payload);
        stream
    }

    fn synthetic_sgd5_record(payload: &[u8]) -> Vec<u8> {
        let name = b"CS_Synthetic";
        let deflate = stored_deflate(payload);
        let record_size = u32::try_from(12 + deflate.len()).unwrap();
        let mut file = sgd5::MAGIC.to_vec();
        file.push((name.len() + 1) as u8);
        file.extend_from_slice(name);
        file.extend_from_slice(&[0, 0x3c]);
        file.extend_from_slice(&record_size.to_le_bytes());
        file.extend_from_slice(&0x000D_DCE7u32.to_le_bytes());
        file.extend_from_slice(&record_size.to_le_bytes());
        file.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        file.extend_from_slice(&deflate);
        file
    }

    #[test]
    fn raw_source_is_bounded_to_its_declared_size_for_hashing() {
        let container = synthetic_container(FourCC::SFI0, b"synthetic payload");
        let mut input = vec![0xA5, 0x5A];
        input.extend_from_slice(&container);
        input.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

        let found = sources(&input);
        assert_eq!(found.len(), 1);
        let Source::Raw { offset, data } = &found[0] else {
            panic!("expected raw DXBC source");
        };
        assert_eq!(*offset, 2);
        assert_eq!(*data, container);

        let source_bytes = found[0].bytes().unwrap();
        assert_eq!(blake3::hash(&source_bytes), blake3::hash(&container));

        let mut other_tail = container.clone();
        other_tail.extend_from_slice(b"different trailing bytes");
        let other = sources(&other_tail);
        assert_eq!(other.len(), 1);
        assert_eq!(
            blake3::hash(&other[0].bytes().unwrap()),
            blake3::hash(&container)
        );
    }

    #[test]
    fn concatenated_containers_have_separate_hash_and_warmup_inputs() {
        let first = synthetic_container(FourCC::SFI0, b"first");
        let second = synthetic_container(FourCC::STAT, b"second");
        let mut input = first.clone();
        input.extend_from_slice(&second);
        input.extend_from_slice(b"trailing");

        let found = sources(&input);
        assert_eq!(found.len(), 2);
        let bytes: Vec<_> = found
            .iter()
            .map(|source| source.bytes().unwrap().into_owned())
            .collect();
        assert_eq!(bytes, [first.clone(), second.clone()]);

        let full_hashes: HashSet<_> = bytes.iter().map(|bytes| blake3::hash(bytes)).collect();
        let warmup_hashes: BTreeSet<_> = bytes
            .iter()
            .map(|container| blake3::hash(container).to_hex()[..16].to_owned())
            .collect();
        assert_eq!(full_hashes.len(), 2);
        assert_eq!(warmup_hashes.len(), 2);
        let first_short = blake3::hash(&first).to_hex()[..16].to_owned();
        let second_short = blake3::hash(&second).to_hex()[..16].to_owned();
        assert!(warmup_hashes.contains(&first_short));
        assert!(warmup_hashes.contains(&second_short));

        let repeated = [first.as_slice(), first.as_slice()].concat();
        let repeated_sources = sources(&repeated);
        let unique_hashes: HashSet<_> = repeated_sources
            .iter()
            .filter_map(|source| source.bytes())
            .map(|bytes| blake3::hash(&bytes))
            .collect();
        assert_eq!(repeated_sources.len(), 2);
        assert_eq!(unique_hashes.len(), 1);
    }

    #[test]
    fn finds_embedded_containers_as_independent_sources() {
        let inner = synthetic_container(FourCC::HASH, b"inner");
        let outer = synthetic_container(FourCC::SFI0, &inner);

        let found = sources(&outer);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].bytes().unwrap().as_ref(), outer.as_slice());
        assert_eq!(found[1].bytes().unwrap().as_ref(), inner.as_slice());
        assert_eq!(found[0].label(), "@0x0");
        assert_eq!(found[1].label(), "@0x2c");
    }

    #[test]
    fn packed_source_is_bounded_and_hashed_as_declared_container() {
        let container = synthetic_container(FourCC::SFI0, b"packed payload");
        let mut unpacked = container.clone();
        unpacked.extend_from_slice(b"record trailing bytes");
        let archive = synthetic_sgd5_record(&unpacked);

        let packed = sources(&archive)
            .into_iter()
            .find(|source| matches!(source, Source::Packed(_)))
            .expect("synthetic SGD5 record");
        let bytes = packed.bytes().expect("valid packed DXBC container");
        assert_eq!(bytes.as_ref(), container.as_slice());
        assert_eq!(blake3::hash(&bytes), blake3::hash(&container));
    }

    #[test]
    fn dxil_error_categories_retain_parser_context() {
        let error = ShaderError::Malformed("missing DXIL magic");
        assert_eq!(error_category(&error), "malformed");
        assert!(error.to_string().contains("missing DXIL magic"));
    }

    #[test]
    fn json_schema_is_versioned_and_reports_scan_errors() {
        let scan = ScanStats {
            files_seen: 2,
            files_scanned: 1,
            bytes_read: 24,
            oversized_files: 1,
            unreadable_files: 0,
            traversal_failures: 1,
            corrupt_records: 1,
        };
        let totals = Totals {
            files_with_shaders: 1,
            containers: 1,
            ..Totals::default()
        };
        let report = json_report(
            &scan,
            &totals,
            &[json!({"hash": "0123456789abcdef"})],
            &[json!({"kind": "traversal_failure"})],
        );
        let encoded = serde_json::to_string_pretty(&report).unwrap();
        let decoded: Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded["schema_version"], 1);
        assert_eq!(decoded["scan"]["files_seen"], 2);
        assert_eq!(decoded["scan"]["files_scanned"], 1);
        assert_eq!(decoded["scan"]["oversized_files"], 1);
        assert_eq!(decoded["scan"]["traversal_failures"], 1);
        assert_eq!(decoded["scan"]["corrupt_records"], 1);
        assert_eq!(decoded["summary"]["containers"], 1);
        assert_eq!(decoded["containers"][0]["hash"], "0123456789abcdef");
        assert_eq!(decoded["errors"][0]["kind"], "traversal_failure");
    }

    #[test]
    fn opcode_coverage_examples_include_context() {
        let mut totals = Totals::default();
        let instruction = Instruction::new(0x24, Encoding::Sop1, 7, vec![7]);
        record_unnamed_opcode(
            &mut totals,
            &instruction,
            HwStage::Vs,
            false,
            "0123456789abcdef",
        );
        let rows = opcode_rows(&totals);
        assert_eq!(rows[0]["occurrences"], 1);
        assert_eq!(rows[0]["encoding"], "Sop1");
        assert_eq!(rows[0]["opcode"], 7);
        assert_eq!(rows[0]["example"]["stage"], "Vs");
        assert_eq!(rows[0]["example"]["wave_mode"], "wave32");
        assert_eq!(rows[0]["example"]["shader_hash"], "0123456789abcdef");
        assert_eq!(rows[0]["example"]["instruction_offset"], 0x24);
    }

    #[test]
    fn opcode_coverage_counts_vertex_wave32_and_compute_wave64_separately() {
        let mut totals = Totals::default();
        let instruction = Instruction::new(0x40, Encoding::Sop1, u16::MAX, vec![0]);
        assert!(instruction.name().is_none());
        record_unnamed_opcode(
            &mut totals,
            &instruction,
            HwStage::Vs,
            false,
            "0123456789abcdef",
        );
        record_unnamed_opcode(
            &mut totals,
            &instruction,
            HwStage::Vs,
            false,
            "0123456789abcdef",
        );
        record_unnamed_opcode(
            &mut totals,
            &instruction,
            HwStage::Cs,
            true,
            "fedcba9876543210",
        );

        let rows = opcode_rows(&totals);
        assert_eq!(rows.len(), 2);
        let vertex = rows
            .iter()
            .find(|row| row["example"]["stage"] == "Vs")
            .unwrap();
        let compute = rows
            .iter()
            .find(|row| row["example"]["stage"] == "Cs")
            .unwrap();
        assert_eq!(vertex["encoding"], "Sop1");
        assert_eq!(vertex["opcode"], u16::MAX);
        assert_eq!(vertex["example"]["wave_mode"], "wave32");
        assert_eq!(vertex["occurrences"], 2);
        assert_eq!(compute["encoding"], "Sop1");
        assert_eq!(compute["opcode"], u16::MAX);
        assert_eq!(compute["example"]["wave_mode"], "wave64");
        assert_eq!(compute["occurrences"], 1);
    }
}
