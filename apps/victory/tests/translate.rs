use std::path::Path;
use std::process::Command;

#[test]
fn translate_rejects_zero_workers() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    for extra_args in [&[][..], &["--cache"][..]] {
        let output = Command::new(env!("CARGO_BIN_EXE_victory"))
            .arg("translate")
            .arg(&input)
            .args(["--jobs", "0"])
            .args(extra_args)
            .output()
            .expect("run victory translate");

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{extra_args:?}: {stderr}");
        assert!(stderr.contains("--jobs"), "{extra_args:?}: {stderr}");
    }
}

#[test]
fn cache_warmup_keeps_results_and_reports_missing_roots() {
    let temp = std::env::temp_dir().canonicalize().unwrap();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = temp.join(format!("victory-warmup-{}-{unique}", std::process::id()));
    std::fs::create_dir(&scratch).unwrap();
    let cache = scratch.join("cache");
    let input = scratch.join("fixture.dxbc");
    let first = scratch.join("first-input-missing");
    let last = scratch.join("last-input-missing");

    // A synthetic empty DXBC container. Its translation refusal is cached.
    let mut container = [0u8; 32];
    container[..4].copy_from_slice(b"DXBC");
    container[20..24].copy_from_slice(&1u32.to_le_bytes());
    container[24..28].copy_from_slice(&32u32.to_le_bytes());
    std::fs::write(&input, container).unwrap();

    let warm = |paths: &[&Path]| {
        Command::new(env!("CARGO_BIN_EXE_victory"))
            .current_dir(&scratch)
            .env_remove("VICTORY_CONFIG")
            .env("VICTORY_CACHE_DIR", &cache)
            .env("VICTORY_DATA_DIR", scratch.join("data"))
            .args(["translate", "--cache", "--jobs", "1"])
            .args(paths)
            .output()
            .expect("run cached translation")
    };
    let partial = warm(&[&first, &input, &last]);
    let clean = warm(&[&input]);
    assert_eq!(
        scratch.canonicalize().unwrap().parent(),
        Some(temp.as_path())
    );
    std::fs::remove_dir_all(&scratch).unwrap();

    let stderr = String::from_utf8_lossy(&partial.stderr);
    assert_eq!(partial.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("first-input-missing"), "{stderr}");
    assert!(stderr.contains("last-input-missing"), "{stderr}");
    assert!(
        stderr.contains("warm-up scan incomplete (traversal errors: 2)"),
        "{stderr}"
    );
    assert!(String::from_utf8_lossy(&partial.stdout).contains("1 refused"));
    assert!(clean.status.success(), "{clean:?}");
    assert!(String::from_utf8_lossy(&clean.stdout).contains("1 already cached"));
}
