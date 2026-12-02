use std::path::Path;
use std::process::{Command, Output};

use tempfile::tempdir;
use victory_shader::FourCC;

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

fn shader_info(path: &Path, flags: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_victory"))
        .arg("shader-info")
        .args(flags)
        .arg(path)
        .output()
        .unwrap()
}

#[test]
fn json_reports_concatenated_containers_and_exact_hashes() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("synthetic.bin");
    let first = synthetic_container(FourCC::SFI0, b"first");
    let second = synthetic_container(FourCC::STAT, b"second");
    let mut input = first.clone();
    input.extend_from_slice(&second);
    input.extend_from_slice(b"trailing bytes");
    std::fs::write(&file, &input).unwrap();

    let output = shader_info(&file, &["--json"]);
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["scan"]["files_seen"], 1);
    assert_eq!(report["scan"]["files_scanned"], 1);
    assert_eq!(report["scan"]["bytes_read"], input.len());
    assert_eq!(report["summary"]["containers"], 2);
    assert_eq!(report["containers"].as_array().unwrap().len(), 2);
    assert!(report["errors"].as_array().unwrap().is_empty());

    for (row, expected) in report["containers"]
        .as_array()
        .unwrap()
        .iter()
        .zip([first, second])
    {
        let expected_hash = blake3::hash(&expected).to_hex().to_string();
        assert_eq!(row["size_bytes"], expected.len());
        assert_eq!(row["hash"].as_str(), Some(&expected_hash[..16]));
        assert_eq!(row["dxil"]["status"], "missing");
    }
}

#[test]
fn human_output_keeps_the_existing_summary_and_verbose_shader_line() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("synthetic.bin");
    let container = synthetic_container(FourCC::SFI0, b"payload");
    let mut input = container.clone();
    input.extend_from_slice(b"ignored trailing data");
    std::fs::write(&file, input).unwrap();

    let output = shader_info(&file, &["--verbose"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let hash = blake3::hash(&container).to_hex().to_string();
    assert!(stdout.contains(&format!("{}@0x0 #{}:", file.display(), &hash[..16])));
    assert!(stdout.contains("containers found       1 (in 1 files)"));
    assert!(!stdout.trim_start().starts_with('{'));
}

#[test]
fn selected_shader_save_contains_only_declared_container_bytes() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("synthetic.bin");
    let save_dir = dir.path().join("saved");
    let container = synthetic_container(FourCC::SFI0, b"payload");
    let mut input = container.clone();
    input.extend_from_slice(b"not part of the container");
    std::fs::write(&file, input).unwrap();
    let hash = blake3::hash(&container).to_hex().to_string();

    let output = Command::new(env!("CARGO_BIN_EXE_victory"))
        .arg("shader-info")
        .arg(&file)
        .env("VICTORY_SHADER_ONLY", &hash[..16])
        .env("VICTORY_SHADER_SAVE", &save_dir)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        std::fs::read(save_dir.join(format!("{}.bin", &hash[..16]))).unwrap(),
        container
    );
}

#[test]
fn json_reports_traversal_failures_without_invalidating_the_document() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("missing");
    let output = shader_info(&missing, &["--json"]);
    assert!(output.status.success(), "{output:?}");

    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["scan"]["traversal_failures"], 1);
    assert_eq!(report["errors"][0]["kind"], "traversal_failure");
    let missing_text = missing.to_string_lossy().to_string();
    assert_eq!(
        report["errors"][0]["path"].as_str(),
        Some(missing_text.as_str())
    );
}

#[test]
fn json_preserves_dxil_parser_errors_with_categories() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("malformed.bin");
    let container = synthetic_container(FourCC::DXIL, &[1, 2, 3]);
    std::fs::write(&file, &container).unwrap();

    let output = shader_info(&file, &["--json"]);
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["containers"][0]["dxil"]["status"], "error");
    assert_eq!(report["containers"][0]["dxil"]["category"], "malformed");
    assert!(
        report["containers"][0]["dxil"]["message"]
            .as_str()
            .unwrap()
            .contains("truncated")
    );
    assert_eq!(
        report["diagnostics"]["dxil_parse_errors"][0]["category"],
        "malformed"
    );
}

#[test]
fn json_counts_corrupt_packed_records() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("synthetic.sgd5");
    let mut bytes = b"SGD5".to_vec();
    let record_size = 13u32;
    bytes.extend_from_slice(&[2, b'x', 0, 0x32]);
    bytes.extend_from_slice(&record_size.to_le_bytes());
    bytes.extend_from_slice(&0x000D_DCE7u32.to_le_bytes());
    bytes.extend_from_slice(&record_size.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.push(0xFF);
    std::fs::write(&file, bytes).unwrap();

    let output = shader_info(&file, &["--json"]);
    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["scan"]["corrupt_records"], 1);
    assert_eq!(report["errors"][0]["kind"], "corrupt_record");
    assert_eq!(report["summary"]["containers"], 0);
}
