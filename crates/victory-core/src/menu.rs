//! The settings of the in-game menu (F1; off with `VICTORY_MENU=0`): the ones the
//! README lists for `run.conf`. The menu shows and edits that file itself
//! (`VICTORY_MENU_FILE`): a line that is set shows its value, a commented or
//! missing one is not set, and shows what the selected preset gives it, else
//! its default. Every setting takes effect at the next start.

use std::path::Path;

/// One setting, from `run.conf.default`: a `run.conf` variable, what it does,
/// the values the menu cycles through (besides "not set") and what applies
/// when nothing sets it.
#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
    pub name: String,
    pub help: String,
    pub choices: Vec<String>,
    pub default: String,
}

/// The settings in the text of `run.conf.default`: comment lines above a
/// `NAME=default` line describe it, and `# choices: a|b|c` lists its values
/// (else `0|1`). Anything that isn't a plain variable name is skipped.
pub fn parse_defs(text: &str) -> Vec<Setting> {
    let mut out = Vec::new();
    let (mut help, mut choices): (Vec<&str>, Option<Vec<String>>) = (Vec::new(), None);
    for line in text.lines().map(str::trim) {
        if let Some(c) = line.strip_prefix('#') {
            let c = c.trim();
            if let Some(list) = c.strip_prefix("choices:") {
                choices = Some(list.split('|').map(|v| v.trim().to_owned()).collect());
            } else if !c.is_empty() {
                help.push(c);
            }
        } else if let Some((name, default)) = line.split_once('=') {
            let plain = |s: &str, extra: &str| {
                s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || extra.contains(c))
            };
            if !name.is_empty() && plain(name, "_") && plain(default, "-_.") {
                out.push(Setting {
                    name: name.to_owned(),
                    help: help.join(" "),
                    choices: choices
                        .take()
                        .unwrap_or_else(|| vec!["0".into(), "1".into()]),
                    default: default.to_owned(),
                });
            }
            help.clear();
            choices = None;
        } else {
            help.clear();
            choices = None;
        }
    }
    out
}

/// The rows below the settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Whether the benchmark runs with ray tracing: Left/Right.
    BenchMode,
    /// How long the benchmark runs (Left/Right); Enter saves and restarts as
    /// one.
    BenchStart,
    /// Save, and start the game again with the settings.
    Restart,
    /// Save and close the game.
    Quit,
}

/// The rows below the settings, in order.
const ACTIONS: [Action; 4] = [
    Action::BenchMode,
    Action::BenchStart,
    Action::Restart,
    Action::Quit,
];

/// The lengths a benchmark can be given, in minutes.
const BENCH_MINUTES: [u32; 5] = [5, 10, 20, 30, 60];

impl Action {
    pub fn label(self) -> &'static str {
        match self {
            Action::BenchMode => "Benchmark mode",
            Action::BenchStart => "Start benchmark",
            Action::Restart => "Save settings and restart game",
            Action::Quit => "Quit game",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Action::BenchMode => {
                "Left/Right: benchmark with ray tracing or without it. Results are saved in local/benchmark/."
            }
            Action::BenchStart => {
                "Left/Right: length. Enter: runs it (pressing Enter itself at first), then restarts. Results and a 4K screenshot are saved in local/benchmark/<date>/."
            }
            Action::Restart => "Enter: closes the game and starts it again with the settings.",
            Action::Quit => "Enter: closes the game. The settings are already saved.",
        }
    }
}

/// `text` broken at spaces into at most `lines` lines of `width` characters;
/// the last takes what is left (the drawing cuts it).
pub fn wrap(text: &str, width: usize, lines: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let full = out.len() >= lines;
        match out.last_mut() {
            Some(line) if full || line.chars().count() + 1 + word.chars().count() <= width => {
                line.push(' ');
                line.push_str(word);
            }
            _ => out.push(word.to_owned()),
        }
    }
    out
}

/// The file whose presence at exit asks `run.sh` to start the game again, in
/// the menu's state folder (`VICTORY_MENU_STATE`).
pub fn restart_flag(state: &Path) -> std::path::PathBuf {
    state.join("restart")
}

/// The file the game lists the settings it turned off in: `NAME=reason`
/// lines, rewritten at every start.
pub fn attention_file(state: &Path) -> std::path::PathBuf {
    state.join("attention")
}

/// Where the restart flag and the attention list go.
pub fn state_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("VICTORY_MENU_STATE").map(Into::into)
}

/// Forgets the settings turned off by an earlier start.
pub fn clear_attention() {
    if let Some(state) = state_dir() {
        let _ = std::fs::remove_file(attention_file(&state));
    }
}

/// The game turned `name` off for this run (`reason`) instead of failing:
/// said on the console, and listed for the menu to mark.
pub fn needs_attention(name: &str, reason: &str) {
    eprintln!("VIctory: {name} is off: {reason}");
    let Some(state) = state_dir() else { return };
    let line = format!("{name}={}\n", reason.replace(['\n', '\r'], " "));
    let path = attention_file(&state);
    let _ = std::fs::create_dir_all(&state);
    let mut text = std::fs::read_to_string(&path).unwrap_or_default();
    text.push_str(&line);
    let _ = std::fs::write(path, text);
}

/// What `needs_attention` listed: (name, reason).
pub fn read_attention(path: &Path) -> Vec<(String, String)> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(n, r)| (n.to_owned(), r.to_owned()))
        .collect()
}

static OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the menu is open: the title gets no keyboard or mouse input then.
pub fn is_open() -> bool {
    OPEN.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_open(open: bool) {
    OPEN.store(open, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the menu is enabled: unless `VICTORY_MENU=0`, and not in a
/// benchmark run, whose settings must not be saved as the user's.
pub fn enabled() -> bool {
    !crate::bench::running() && std::env::var("VICTORY_MENU").map_or(true, |v| v.trim() != "0")
}

/// The menu's state: a value (or none) for each setting, and the selected
/// row.
pub struct Menu {
    pub settings: Vec<Setting>,
    values: Vec<Option<String>>,
    /// `run.<preset>.conf` values, by preset name.
    presets: Vec<(String, Vec<(String, String)>)>,
    /// Settings the game turned off at this start, and why.
    pub attention: Vec<(String, String)>,
    pub selected: usize,
    /// The benchmark asked for: without ray tracing, and which of the
    /// lengths.
    bench_without_rt: bool,
    bench_length: usize,
}

impl Menu {
    /// The values set in `conf`, the text of `run.conf`; a setting it does
    /// not set has none, and its default applies.
    pub fn new(settings: Vec<Setting>, conf: &str) -> Menu {
        let values = settings.iter().map(|s| set_in(conf, &s.name)).collect();
        Menu {
            settings,
            values,
            presets: Vec::new(),
            attention: Vec::new(),
            selected: 0,
            bench_without_rt: false,
            bench_length: 0,
        }
    }

    /// `defs`: `run.conf.default`; `conf`: `run.conf`; `state`: the folder of
    /// the attention list.
    pub fn load(defs: &Path, conf: &Path, state: &Path) -> Menu {
        let text = std::fs::read_to_string(defs).unwrap_or_default();
        let conf = std::fs::read_to_string(conf).unwrap_or_default();
        let mut menu = Menu::new(parse_defs(&text), &conf);
        menu.presets = load_presets(defs, &menu.settings);
        menu.attention = read_attention(&attention_file(state));
        menu
    }

    /// What the selected preset gives `row`'s setting.
    fn from_preset(&self, row: usize) -> Option<&str> {
        let chosen = self.value(self.preset_row()?)?;
        let (_, values) = self.presets.iter().find(|(n, _)| n == chosen)?;
        let name = &self.settings[row].name;
        let (_, value) = values.iter().find(|(n, _)| n == name)?;
        Some(value)
    }

    fn preset_row(&self) -> Option<usize> {
        self.settings
            .iter()
            .position(|s| s.name == "VICTORY_PRESET")
    }

    /// Unsets every setting a preset names, so that the selected one applies.
    fn clear_preset_values(&mut self) {
        for (setting, value) in self.settings.iter().zip(&mut self.values) {
            let owned = self
                .presets
                .iter()
                .any(|(_, v)| v.iter().any(|(n, _)| *n == setting.name));
            if owned && setting.name != "VICTORY_PRESET" {
                *value = None;
            }
        }
    }

    /// Why the game turned `row`'s setting off at this start, if it did.
    pub fn attention_for(&self, row: usize) -> Option<&str> {
        let name = &self.settings.get(row)?.name;
        self.attention
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, r)| r.as_str())
    }

    /// The rows: each setting, then the actions.
    pub fn rows(&self) -> usize {
        self.settings.len() + ACTIONS.len()
    }

    /// The action the selected row is, if it is not a setting.
    pub fn action(&self) -> Option<Action> {
        self.action_at(self.selected)
    }

    pub fn action_at(&self, row: usize) -> Option<Action> {
        ACTIONS.get(row.checked_sub(self.settings.len())?).copied()
    }

    /// The lines as drawn, top to bottom: a row, or a blank line (before the
    /// benchmark rows, and before restart and quit).
    pub fn lines(&self) -> Vec<Option<usize>> {
        let mut lines = Vec::new();
        for row in 0..self.rows() {
            if matches!(
                self.action_at(row),
                Some(Action::BenchMode | Action::Restart)
            ) {
                lines.push(None);
            }
            lines.push(Some(row));
        }
        lines
    }

    /// What is chosen on an action row that takes a value.
    pub fn action_value(&self, action: Action) -> Option<String> {
        match action {
            Action::BenchMode if self.bench_without_rt => Some("ray tracing off".into()),
            Action::BenchMode => Some("ray tracing on".into()),
            Action::BenchStart => Some(match BENCH_MINUTES[self.bench_length] {
                60 => "1 h".into(),
                m => format!("{m} min"),
            }),
            Action::Restart | Action::Quit => None,
        }
    }

    /// What Enter does on the selected row: nothing, or leave the game, with
    /// what the restart flag is to say (none: no restart).
    pub fn enter(&self) -> Option<Option<String>> {
        match self.action()? {
            Action::BenchMode => None,
            Action::BenchStart => {
                let rt = if self.bench_without_rt { "nort" } else { "rt" };
                Some(Some(format!("{rt}:{}", BENCH_MINUTES[self.bench_length])))
            }
            Action::Restart => Some(Some(String::new())),
            Action::Quit => Some(None),
        }
    }

    pub fn up(&mut self) {
        let n = self.rows();
        self.selected = (self.selected + n - 1) % n;
    }

    pub fn down(&mut self) {
        self.selected = (self.selected + 1) % self.rows();
    }

    /// The selected setting to its next (`step` 1) or previous (-1) value;
    /// "not set" sits before the first and after the last.
    pub fn change(&mut self, step: i32) {
        let Some((name, choices)) = self
            .settings
            .get(self.selected)
            .map(|s| (s.name.clone(), s.choices.clone()))
        else {
            match self.action() {
                Some(Action::BenchMode) => self.bench_without_rt = !self.bench_without_rt,
                Some(Action::BenchStart) => {
                    let n = BENCH_MINUTES.len() as i32;
                    self.bench_length = (self.bench_length as i32 + step).rem_euclid(n) as usize;
                }
                _ => {}
            }
            return;
        };
        let at = match &self.values[self.selected] {
            None => 0,
            Some(v) => choices.iter().position(|c| c == v).map_or(0, |i| i + 1),
        };
        let n = choices.len() as i32 + 1;
        let next = (at as i32 + step).rem_euclid(n) as usize;
        self.values[self.selected] = (next > 0).then(|| choices[next - 1].clone());
        if name == "VICTORY_PRESET" {
            self.clear_preset_values();
        }
    }

    pub fn reset(&mut self) {
        let preset = self
            .settings
            .get(self.selected)
            .is_some_and(|s| s.name == "VICTORY_PRESET");
        if let Some(v) = self.values.get_mut(self.selected) {
            *v = None;
        }
        if preset {
            self.clear_preset_values();
        }
    }

    pub fn value(&self, row: usize) -> Option<&str> {
        self.values[row].as_deref()
    }

    /// What applies for `row`: its value, else (`true`) the preset's or the
    /// default.
    pub fn effective(&self, row: usize) -> (&str, bool) {
        match self.value(row) {
            Some(v) => (v, false),
            None => (
                self.from_preset(row)
                    .unwrap_or(&self.settings[row].default),
                true,
            ),
        }
    }

    /// `conf` with the lines of the settings whose value differs from what it
    /// sets changed; every other line is kept as it is.
    pub fn apply(&self, conf: &str) -> String {
        let mut lines: Vec<String> = conf.lines().map(str::to_owned).collect();
        for (setting, value) in self.settings.iter().zip(&self.values) {
            if set_in(conf, &setting.name) != *value {
                edit(&mut lines, &setting.name, value.as_deref());
            }
        }
        lines.iter().map(|l| format!("{l}\n")).collect()
    }

    /// Writes the changes to `run.conf`, by way of a file next to it.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let old = match std::fs::read_to_string(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            read => read?,
        };
        let new = self.apply(&old);
        if new == old {
            return Ok(());
        }
        let aside = path.with_extension("conf.new");
        std::fs::write(&aside, new)?;
        std::fs::rename(aside, path)
    }
}

/// Reads `run.<preset>.conf` next to `run.conf.default` for each choice of
/// `VICTORY_PRESET`.
fn load_presets(defs: &Path, settings: &[Setting]) -> Vec<(String, Vec<(String, String)>)> {
    let Some(choice) = settings.iter().find(|s| s.name == "VICTORY_PRESET") else {
        return Vec::new();
    };
    let dir = defs.parent().unwrap_or(Path::new("."));
    choice
        .choices
        .iter()
        .filter_map(|name| {
            let text = std::fs::read_to_string(dir.join(format!("run.{name}.conf"))).ok()?;
            let values = settings
                .iter()
                .filter_map(|s| set_in(&text, &s.name).map(|v| (s.name.clone(), v)))
                .collect();
            Some((name.clone(), values))
        })
        .collect()
}

/// The name and the value's text of a line that sets a variable.
fn assignment(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    if line.starts_with('#') {
        return None;
    }
    line.strip_prefix("export ").unwrap_or(line).split_once('=')
}

/// What `conf` sets `name` to (its last line for it): none if no line does,
/// or the value is not a plain word the menu can show.
fn set_in(conf: &str, name: &str) -> Option<String> {
    let (_, value) = conf
        .lines()
        .rev()
        .filter_map(assignment)
        .find(|(n, _)| *n == name)?;
    let value = value.split(" #").next().unwrap_or_default().trim();
    let value = ['"', '\'']
        .iter()
        .find_map(|&q| value.strip_prefix(q)?.strip_suffix(q))
        .unwrap_or(value);
    let plain = value
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    (!value.is_empty() && plain).then(|| value.to_owned())
}

/// Sets `name` in `lines` (its last line that sets it, else its commented
/// `#NAME=` line, else a new one), or comments out every line that does.
fn edit(lines: &mut Vec<String>, name: &str, value: Option<&str>) {
    let sets = |l: &String| assignment(l).is_some_and(|(n, _)| n == name);
    let Some(value) = value else {
        for line in lines.iter_mut().filter(|l| sets(l)) {
            line.insert(0, '#');
        }
        return;
    };
    let new = format!("{name}={value}");
    let commented = format!("#{name}=");
    let at = lines
        .iter()
        .rposition(sets)
        .or_else(|| lines.iter().position(|l| l.starts_with(&commented)));
    match at {
        Some(at) => lines[at] = new,
        None => lines.push(new),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFS: &str = "# header\n\n# Warm up.\n# More.\nVICTORY_WARM=\n\n# Size.\n# choices: a|b\nVICTORY_OUTPUT=a\nbad name=1\nMUTE=\n";

    fn menu(conf: &str) -> Menu {
        Menu::new(parse_defs(DEFS), conf)
    }

    #[test]
    fn the_defaults_file_gives_names_help_choices_and_defaults() {
        let s = parse_defs(DEFS);
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].name, "VICTORY_WARM");
        assert_eq!(s[0].help, "Warm up. More.");
        assert_eq!(s[0].choices, ["0", "1"]);
        assert_eq!(s[1].choices, ["a", "b"]);
        assert_eq!(s[1].default, "a");
        assert_eq!(s[2].help, "");
    }

    #[test]
    fn the_real_defaults_file_parses() {
        let text = include_str!("../../../run.conf.default");
        let s = parse_defs(text);
        assert!(s.len() >= 24);
        assert!(
            s.iter()
                .all(|s| !s.help.is_empty() && !s.choices.is_empty())
        );
        assert!(
            s.iter()
                .any(|s| s.name == "VICTORY_OUTPUT" && s.default == "2560x1440")
        );
        for (name, default) in [
            ("VICTORY_PILLARBOX", ""),
            ("VICTORY_LOD_SCALE", "1.0"),
            ("VICTORY_SMALL_CULL", "1.0"),
            ("VICTORY_VEHICLE_LOD_BIAS", "0.0"),
        ] {
            assert!(
                s.iter().any(|s| s.name == name && s.default == default),
                "missing {name}={default} in run.conf.default"
            );
        }
    }

    #[test]
    fn all_real_defaults_choices_round_trip() {
        let settings = parse_defs(include_str!("../../../run.conf.default"));
        for (row, setting) in settings.iter().enumerate() {
            for choice in &setting.choices {
                let conf = format!("{}={choice}\n", setting.name);
                let menu = Menu::new(settings.clone(), &conf);
                assert_eq!(menu.value(row), Some(choice.as_str()), "{conf}");
                assert_eq!(menu.apply(&conf), conf);
            }
        }
    }

    #[test]
    fn presets_load_from_the_files_next_to_the_defaults() {
        const PRESETS: &str = "# Preset.\n# choices: potato|low\nVICTORY_PRESET=\n\n# LOD.\nVICTORY_LOD_SCALE=1.0\n\n# Cull.\nVICTORY_SMALL_CULL=1.0\n";
        let dir = tempfile::tempdir().unwrap();
        let defs = dir.path().join("run.conf.default");
        std::fs::write(&defs, PRESETS).unwrap();
        std::fs::write(
            dir.path().join("run.potato.conf"),
            "VICTORY_LOD_SCALE=0.05\nVICTORY_SMALL_CULL=16.0\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("run.low.conf"), "VICTORY_LOD_SCALE=0.1\n").unwrap();
        let settings = parse_defs(PRESETS);
        let presets = load_presets(&defs, &settings);
        assert_eq!(presets.len(), 2);
        assert_eq!(presets[0].0, "potato");
        assert_eq!(
            presets[0].1,
            [
                ("VICTORY_LOD_SCALE".to_owned(), "0.05".to_owned()),
                ("VICTORY_SMALL_CULL".to_owned(), "16.0".to_owned()),
            ]
        );
        assert_eq!(
            presets[1].1,
            [("VICTORY_LOD_SCALE".to_owned(), "0.1".to_owned())]
        );
    }

    #[test]
    fn the_real_presets_load_next_to_the_defaults() {
        let defs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../run.conf.default");
        let settings = parse_defs(include_str!("../../../run.conf.default"));
        let presets = load_presets(&defs, &settings);
        assert_eq!(
            presets.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            ["potato", "low", "medium", "high", "ultra"]
        );
        assert!(
            presets
                .iter()
                .all(|(_, values)| values.iter().any(|(n, _)| n == "VICTORY_LOD_SCALE"))
        );

        let mut menu = Menu::new(settings, "VICTORY_PRESET=potato\n");
        menu.presets = presets;
        let row = menu
            .settings
            .iter()
            .position(|s| s.name == "VICTORY_LOD_SCALE")
            .unwrap();
        assert_eq!(menu.effective(row), ("0.05", true));
        assert_eq!(menu.apply("VICTORY_PRESET=potato\n"), "VICTORY_PRESET=potato\n");
    }

    #[test]
    fn a_preset_unsets_the_rows_it_owns_and_shows_its_values() {
        const PRESETS: &str = "# Preset.\n# choices: potato|low\nVICTORY_PRESET=\n\n# LOD.\nVICTORY_LOD_SCALE=1.0\n";
        let conf = "#VICTORY_PRESET=\nVICTORY_LOD_SCALE=0.5\n";
        let mut m = Menu::new(parse_defs(PRESETS), conf);
        m.presets = vec![(
            "potato".into(),
            vec![("VICTORY_LOD_SCALE".into(), "0.05".into())],
        )];
        m.change(1);
        assert_eq!(m.effective(1), ("0.05", true));
        assert_eq!(m.apply(conf), "VICTORY_PRESET=potato\n#VICTORY_LOD_SCALE=0.5\n");
        m.reset();
        assert_eq!(m.effective(1), ("1.0", true));
    }

    #[test]
    fn cycles_through_unset_and_the_choices() {
        let mut m = menu("");
        assert_eq!(m.effective(0), ("", true));
        m.change(1);
        assert_eq!(m.value(0), Some("0"));
        m.change(1);
        assert_eq!(m.value(0), Some("1"));
        m.change(1);
        assert_eq!(m.value(0), None);
        m.change(-1);
        assert_eq!(m.value(0), Some("1"));
        m.reset();
        assert_eq!(m.effective(1), ("a", true));
    }

    #[test]
    fn the_values_are_those_run_conf_sets() {
        let m = menu("GAME=/x\n#MUTE=1\nVICTORY_OUTPUT=a\nexport VICTORY_OUTPUT=\"b\" # big\n");
        assert_eq!(m.value(1), Some("b"));
        assert_eq!(m.value(2), None);
        assert_eq!(m.value(0), None);
    }

    #[test]
    fn saving_changes_only_the_lines_of_changed_settings() {
        let conf = "GAME=/a b\n# Warm.\n#VICTORY_WARM=\nVICTORY_OUTPUT=a\nOTHER=$HOME\n";
        let mut m = menu(conf);
        assert_eq!(m.apply(conf), conf);
        m.change(1);
        m.down();
        m.reset();
        m.down();
        m.change(-1);
        assert_eq!(
            m.apply(conf),
            "GAME=/a b\n# Warm.\nVICTORY_WARM=0\n#VICTORY_OUTPUT=a\nOTHER=$HOME\nMUTE=1\n"
        );
    }

    #[test]
    fn a_value_the_menu_cannot_show_is_left_alone() {
        let conf = "MUTE=$(date)\nEVIL=1\n";
        assert_eq!(menu(conf).value(2), None);
        assert_eq!(menu(conf).apply(conf), conf);
    }

    #[test]
    fn rows_the_game_turned_off_are_marked() {
        let dir = std::env::temp_dir().join(format!("victory-menu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("menu.conf");
        std::fs::write(attention_file(&dir), "MUTE=needs a sound card\nOTHER=x\n").unwrap();
        let defs = dir.join("defs");
        std::fs::write(&defs, DEFS).unwrap();
        let m = Menu::load(&defs, &file, &dir);
        assert_eq!(m.attention_for(2), Some("needs a sound card"));
        assert_eq!(m.attention_for(0), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_benchmark_rows_choose_what_enter_starts() {
        let mut m = menu("");
        assert_eq!(m.enter(), None);
        m.selected = m.settings.len();
        assert_eq!(m.enter(), None);
        m.change(1);
        m.down();
        m.change(-1);
        assert_eq!(m.action_value(Action::BenchStart).as_deref(), Some("1 h"));
        assert_eq!(m.enter(), Some(Some("nort:60".into())));
        m.change(1);
        m.change(1);
        assert_eq!(m.enter(), Some(Some("nort:10".into())));
        m.down();
        assert_eq!(m.enter(), Some(Some(String::new())));
        m.down();
        assert_eq!(m.enter(), Some(None));
        let blanks: Vec<usize> = (0..m.lines().len())
            .filter(|&i| m.lines()[i].is_none())
            .collect();
        assert_eq!(blanks, [3, 6]);
    }

    #[test]
    fn descriptions_break_into_lines() {
        assert_eq!(wrap("one two three", 7, 2), ["one two", "three"]);
        assert_eq!(
            wrap("one two three four five", 7, 2),
            ["one two", "three four five"]
        );
        assert!(wrap("", 7, 2).is_empty());
    }

    #[test]
    fn selection_wraps() {
        let mut m = menu("");
        for action in ACTIONS.iter().rev() {
            m.up();
            assert_eq!(m.action(), Some(*action));
        }
        m.reset();
        assert_eq!(m.apply(""), "");
        m.up();
        assert_eq!(m.selected, 2);
        (0..5).for_each(|_| m.down());
        assert_eq!(m.selected, 0);
        assert_eq!(m.action(), None);
        assert_eq!(restart_flag(Path::new("local")), Path::new("local/restart"));
    }
}
