use std::collections::BTreeMap;
use std::fmt::Write;
use std::{env, fs, path::PathBuf};

use serde::Deserialize;

#[derive(Deserialize)]
struct Locale {
    tag: String,
    #[serde(default)]
    aliases: Vec<String>,
    messages: BTreeMap<String, String>,
}

// victory.exe exports `D3D12SDKVersion` and `D3D12SDKPath` (src/agility.rs):
// Direct3D 12 reads them from the process's executable to load Microsoft's
// newer runtime from `D3D12\` beside it (Windows 10). An executable exports
// nothing by itself, so the linker is told to. `d3d12.dll` is delay-loaded:
// imported the usual way it loads before `main`, and would read the version
// before `agility::match_d3d12_core` has set it (Windows 11 without the
// folder would then be asked for a runtime it does not have).
fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    println!("cargo:rerun-if-changed=build.rs");
    embed_locales();
}

fn embed_locales() {
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../../locales");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = fs::read_dir(dir)
        .expect("read locales")
        .map(|entry| entry.expect("read locale entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    files.sort();

    let locales: Vec<Locale> = files
        .iter()
        .map(|file| {
            let json = fs::read_to_string(file)
                .unwrap_or_else(|err| panic!("cannot read {}: {err}", file.display()));
            serde_json::from_str(json.trim_start_matches('\u{feff}'))
                .unwrap_or_else(|err| panic!("invalid locale {}: {err}", file.display()))
        })
        .collect();
    let english = locales
        .iter()
        .position(|locale| locale.tag.eq_ignore_ascii_case("en"))
        .expect("English locale catalog");
    // Each pipeline worker can use the same read-only tables without parsing JSON.
    let mut generated =
        format!("const ENGLISH: usize = {english};\nstatic CATALOGS: &[Catalog] = &[\n");
    for locale in &locales {
        writeln!(
            generated,
            "Catalog {{ tag: {:?}, aliases: &{:?}, messages: &[",
            locale.tag, locale.aliases
        )
        .unwrap();
        for (key, value) in locale
            .messages
            .iter()
            .filter(|(key, _)| key.starts_with("cli."))
        {
            writeln!(generated, "({key:?}, {value:?}),").unwrap();
        }
        // The embedded PowerShell script gets the same English fallback as the CLI.
        let d3d12: BTreeMap<_, _> = locales[english]
            .messages
            .iter()
            .filter(|(key, _)| key.starts_with("script.d3d12_"))
            .map(|(key, value)| (key, locale.messages.get(key).unwrap_or(value)))
            .collect();
        let d3d12 = serde_json::to_string(&d3d12).expect("serialize D3D12 messages");
        writeln!(
            generated,
            "], #[cfg(windows)] d3d12_messages: {d3d12:?} }},"
        )
        .unwrap();
    }
    generated.push_str("];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("locales.rs"), generated).expect("embed locales");
}
