use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt::{Display, Write};
use std::path::PathBuf;
use std::sync::{LazyLock, OnceLock};

use serde::Deserialize;

include!(concat!(env!("OUT_DIR"), "/locales.rs"));

#[derive(Deserialize)]
struct Catalog {
    tag: String,
    #[serde(default)]
    aliases: Vec<String>,
    messages: HashMap<String, String>,
}

static LOCALES: LazyLock<Vec<Catalog>> = LazyLock::new(|| {
    CATALOGS
        .iter()
        .map(|json| serde_json::from_str(json.trim_start_matches('\u{feff}')).expect("valid locale catalog"))
        .collect()
});
static LANGUAGE: OnceLock<&Catalog> = OnceLock::new();

fn english() -> &'static Catalog {
    find("en").expect("English locale catalog")
}

fn find(tag: &str) -> Option<&'static Catalog> {
    let tag = tag.trim().replace('_', "-");
    let mut candidate = tag.as_str();
    loop {
        if let Some(locale) = LOCALES
            .iter()
            .find(|locale| locale.tag.eq_ignore_ascii_case(candidate))
            .or_else(|| LOCALES.iter().find(|locale| {
                locale.aliases.iter().any(|alias| alias.eq_ignore_ascii_case(candidate))
            }))
        {
            return Some(locale);
        }
        (candidate, _) = candidate.rsplit_once('-')?;
    }
}

pub fn select(args: &[OsString]) {
    let mut args = args.iter().skip(1).take_while(|arg| *arg != "--");
    // Inspect only this one flag before Clap constructs the localized help.
    let explicit = loop {
        let Some(arg) = args.next() else { break None };
        let Some(arg) = arg.to_str() else { continue };
        if arg == "--language" {
            break args.next().and_then(|value| value.to_str());
        }
        if let Some(tag) = arg.strip_prefix("--language=") {
            break Some(tag);
        }
    };
    let env = std::env::var("VICTORY_MENU_LANGUAGE").ok();
    let saved = || {
        let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA")?);
        let ini = std::fs::read_to_string(dir.join("foxhound").join("launcher.ini")).ok()?;
        let value = ini.trim_start_matches('\u{feff}').lines().rev()
            .find_map(|line| line.strip_prefix("language="))?;
        (!value.trim().is_empty()).then(|| value.to_owned())
    };
    let requested = [explicit, env.as_deref()].into_iter().flatten()
        .find(|tag| !tag.trim().is_empty())
        .map(str::to_owned)
        .or_else(saved);
    let locale = match requested.as_deref().map(str::trim) {
        Some(tag) if !tag.eq_ignore_ascii_case("auto") && !tag.eq_ignore_ascii_case("system") => find(tag),
        _ => system_languages().iter().find_map(|tag| find(tag)),
    };
    let _ = LANGUAGE.set(locale.unwrap_or_else(english));
}

#[cfg(windows)]
fn system_languages() -> Vec<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserPreferredUILanguages(flags: u32, count: *mut u32, names: *mut u16, size: *mut u32) -> i32;
    }

    const MUI_LANGUAGE_NAME: u32 = 8;
    let (mut count, mut size) = (0, 0);
    // SAFETY: a null buffer queries the required number of UTF-16 code units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, std::ptr::null_mut(), &mut size) } == 0 {
        return Vec::new();
    }
    let mut names = vec![0; size as usize];
    // SAFETY: names points to a buffer of size UTF-16 code units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, names.as_mut_ptr(), &mut size) } == 0 {
        return Vec::new();
    }
    names.split(|&unit| unit == 0).take_while(|tag| !tag.is_empty())
        .map(String::from_utf16_lossy).collect()
}

#[cfg(not(windows))]
fn system_languages() -> Vec<String> {
    ["LC_ALL", "LC_MESSAGES", "LANG"].into_iter()
        .find_map(|var| std::env::var(var).ok().filter(|tag| !tag.is_empty()))
        .map(|tag| tag.split(['.', '@']).next().unwrap_or_default().to_owned())
        .into_iter().collect()
}

fn selected() -> &'static Catalog {
    LANGUAGE.get().copied().unwrap_or_else(english)
}

pub fn text(key: &'static str) -> &'static str {
    selected().messages.get(key)
        .or_else(|| english().messages.get(key))
        .map_or(key, String::as_str)
}

pub fn format(key: &'static str, args: &[&dyn Display]) -> String {
    let mut message = text(key);
    let mut out = String::new();
    while let Some((before, rest)) = message.split_once('{') {
        out.push_str(before);
        if let Some((index, after)) = rest.split_once('}')
            && let Ok(index) = index.parse::<usize>()
            && let Some(arg) = args.get(index)
        {
            write!(out, "{arg}").unwrap();
            message = after;
        } else {
            out.push('{');
            message = rest;
        }
    }
    out.push_str(message);
    out
}

macro_rules! tr {
    ($key:literal $(, $arg:expr)* $(,)?) => {
        $crate::i18n::format($key, &[$(&$arg),*])
    };
}
pub(crate) use tr;

#[cfg(windows)]
pub fn d3d12_messages() -> String {
    let messages: HashMap<_, _> = english().messages.keys()
        .filter(|key| key.starts_with("script.d3d12_"))
        .map(|key| (key, text(key)))
        .collect();
    serde_json::to_string(&messages).expect("serialize D3D12 messages")
}

pub fn exit_clap(error: clap::Error) -> ! {
    use clap::error::{ContextKind as C, ErrorKind as E};

    if std::ptr::eq(selected(), english()) {
        error.exit();
    }

    let lookup = |kind| error.get(kind).map(ToString::to_string).unwrap_or_default();
    let rendered = match error.kind() {
        E::DisplayHelp | E::DisplayHelpOnMissingArgumentOrSubcommand => help(&error.render().to_string()),
        kind => {
            let arg = lookup(C::InvalidArg);
            let value = lookup(C::InvalidValue);
            let message = match kind {
                E::UnknownArgument => tr!("cli.parser.unknown_argument", arg),
                E::InvalidSubcommand => tr!("cli.parser.unknown_command", lookup(C::InvalidSubcommand)),
                E::MissingRequiredArgument => tr!("cli.parser.missing_args", arg),
                E::MissingSubcommand => tr!("cli.parser.missing_command", lookup(C::InvalidSubcommand)),
                E::InvalidValue if value.is_empty() => tr!("cli.parser.missing_value", arg),
                E::InvalidValue | E::ValueValidation => tr!("cli.parser.invalid_value", value, arg),
                E::ArgumentConflict if arg == lookup(C::PriorArg) => tr!("cli.parser.duplicate_arg", arg),
                E::TooManyValues => tr!("cli.parser.excess_value", value, arg),
                _ => error.exit(),
            };
            let mut out = format!("Error: {message}\n");
            if let Some(source) = std::error::Error::source(&error) {
                writeln!(out, "  {source}").unwrap();
            }
            for (context, key) in [
                (C::ValidValue, "cli.parser.valid_values"),
                (C::SuggestedArg, "cli.parser.suggestion"),
                (C::SuggestedSubcommand, "cli.parser.suggestion"),
                (C::SuggestedValue, "cli.parser.suggestion"),
            ] {
                if let Some(value) = error.get(context) {
                    writeln!(out, "{}", format(key, &[value])).unwrap();
                }
            }
            if let Some(usage) = error.get(C::Usage) {
                writeln!(out, "\n{}", help(&usage.to_string())).unwrap();
            }
            writeln!(out, "\n{}", text("cli.parser.hint")).unwrap();
            out
        }
    };
    if error.use_stderr() {
        eprint!("{rendered}");
    } else {
        print!("{rendered}");
    }
    std::process::exit(error.exit_code());
}

// Clap owns the layout and these built-in headings and descriptions.
fn help(rendered: &str) -> String {
    let mut out = String::new();
    for line in rendered.split_inclusive('\n') {
        let mut line = if let Some(rest) = line.strip_prefix("Usage:") {
            format!("{}{rest}", text("cli.help.usage"))
        } else {
            line.to_owned()
        };
        for (from, key) in [
            ("Commands:", "cli.help.commands"),
            ("Options:", "cli.help.options"),
            ("Arguments:", "cli.help.arguments"),
            ("Print help (see more with '--help')", "cli.help.short_help"),
            ("Print help (see a summary with '-h')", "cli.help.long_help"),
            ("Print help", "cli.help.help_flag"),
            ("Print version", "cli.help.version"),
            ("Print this message or the help of the given subcommand(s)", "cli.help.help_command"),
            ("[default: ", "cli.help.default"),
            ("[possible values: ", "cli.help.values"),
            ("Possible values:", "cli.help.values_heading"),
        ] {
            if line.contains(from) {
                line = line.replacen(from, text(key), 1);
            }
        }
        out.push_str(&line);
    }
    out
}
