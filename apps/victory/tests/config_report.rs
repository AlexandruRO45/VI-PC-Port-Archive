use std::process::Command;

fn config() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_victory"));
    cmd.arg("config")
        .env_remove("VICTORY_CONFIG")
        .env_remove("VICTORY_D3D12_WARP")
        .env("VICTORY_FIDELITYFX_DIR", "private-report-fixture")
        .env("VICTORY_GAME_DIR", "private-report-fixture");
    cmd
}

#[test]
fn report_uses_launch_settings_without_exposing_configured_paths() {
    for (args, console, window) in [
        (&["--report"][..], "series-x", "private-report-fixture"),
        (&["--report", "--console", "series-s"][..], "series-s", "1920X1080"),
    ] {
        let out = config()
            .args(args)
            .env("VICTORY_WINDOW_MAX", window)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(!stdout.contains("private-report-fixture"));
        assert!(!String::from_utf8_lossy(&out.stderr).contains("private-report-fixture"));
        let report: toml::Table = toml::from_str(&stdout).unwrap();
        assert_eq!(report["schema_version"].as_integer(), Some(1));
        if let Some(gpu) = report.get("gpu").and_then(|section| section.as_table()) {
            for segment in ["local", "nonlocal"] {
                let budget = gpu.get(&format!("{segment}_budget_bytes"));
                let usage = gpu.get(&format!("{segment}_process_usage_bytes"));
                assert_eq!(budget.is_some(), usage.is_some());
                for bytes in [budget, usage].into_iter().flatten() {
                    assert!(bytes.as_integer().is_some_and(|n| n >= 0));
                }
            }
        }
        let settings = report["settings"].as_table().unwrap();
        assert_eq!(settings["console"].as_str(), Some(console));
        assert_eq!(settings["fidelityfx_dir_configured"].as_bool(), Some(true));
        #[cfg(windows)]
        match settings.get("window_max_pixels") {
            Some(value) => {
                assert_eq!(window, "1920X1080");
                let pair = value.as_array().unwrap();
                assert_eq!(pair[0].as_integer(), Some(1920));
                assert_eq!(pair[1].as_integer(), Some(1080));
            }
            None => assert_eq!(window, "private-report-fixture"),
        }
    }
}

#[test]
fn report_errors_do_not_print_private_paths_and_plain_config_still_checks_them() {
    let missing = "private-report-fixture/missing-config.toml";
    for report in [true, false] {
        let mut cmd = config();
        if report {
            cmd.arg("--report");
        }
        let out = cmd.env("VICTORY_CONFIG", missing).output().unwrap();
        assert!(!out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&out.stderr).contains(missing),
            !report
        );
    }
    assert!(!config()
        .args(["--console", "series-s"])
        .output()
        .unwrap()
        .status
        .success());
}
