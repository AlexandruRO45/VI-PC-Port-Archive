//! The settings of the in-game menu (`F1`; `VICTORY_MENU=0` turns it off): the
//! ones the README lists for `run.conf`. The menu edits a file of `NAME=value` lines
//! (`VICTORY_MENU_FILE`, `local/menu.conf` under `run.sh`) that `run.sh`
//! sources after `run.conf`; every setting takes effect at the next start.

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
    /// Save, close the game and start it again.
    Restart,
    /// Save and close the game.
    Quit,
}

impl Action {
    pub fn label(self) -> &'static str {
        match self {
            Action::Restart => "Save and restart game",
            Action::Quit => "Quit game",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Action::Restart => "Enter: closes the game and starts it again with the settings.",
            Action::Quit => "Enter: closes the game. The settings are already saved.",
        }
    }
}

/// The file whose presence at exit asks `run.sh` to start the game again,
/// next to the menu's own file.
pub fn restart_flag(menu_file: &Path) -> std::path::PathBuf {
    menu_file.with_file_name("restart")
}

/// The file the game lists the settings it turned off in, next to the
/// menu's own file: `NAME=reason` lines, rewritten at every start.
pub fn attention_file(menu_file: &Path) -> std::path::PathBuf {
    menu_file.with_file_name("attention")
}

fn menu_file() -> Option<std::path::PathBuf> {
    std::env::var_os("VICTORY_MENU_FILE").map(Into::into)
}

/// Forgets the settings turned off by an earlier start.
pub fn clear_attention() {
    if let Some(file) = menu_file() {
        let _ = std::fs::remove_file(attention_file(&file));
    }
}

/// The game turned `name` off for this run (`reason`) instead of failing:
/// said on the console, and listed for the menu to mark.
pub fn needs_attention(name: &str, reason: &str) {
    eprintln!("VIctory: {name} is off: {reason}");
    let Some(file) = menu_file() else { return };
    let line = format!("{name}={}\n", reason.replace(['\n', '\r'], " "));
    let path = attention_file(&file);
    let _ = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")));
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

/// Whether the menu is enabled (`VICTORY_MENU=0` turns it off; on by default).
pub fn enabled() -> bool {
    std::env::var("VICTORY_MENU").map_or(true, |v| v.trim() != "0")
}

/// The menu's state: a value (or none) for each setting, and the selected
/// row.
pub struct Menu {
    pub settings: Vec<Setting>,
    values: Vec<Option<String>>,
    /// `presets/<preset>.conf` values, by preset name.
    presets: Vec<(String, Vec<(String, String)>)>,
    /// Settings the game turned off at this start, and why.
    pub attention: Vec<(String, String)>,
    pub selected: usize,
}

impl Menu {
    /// The values in `conf` (`NAME=value` lines), else those the process was
    /// started with; none: the setting's default applies.
    pub fn new(settings: Vec<Setting>, conf: &str, env: impl Fn(&str) -> Option<String>) -> Menu {
        let parsed = parse(&settings, conf);
        let values = settings
            .iter()
            .map(|s| {
                parsed
                    .iter()
                    .find(|(n, _)| *n == s.name)
                    .map(|(_, v)| v.clone())
                    .or_else(|| env(&s.name).filter(|v| !v.is_empty()))
            })
            .collect();
        Menu {
            settings,
            values,
            presets: Vec::new(),
            attention: Vec::new(),
            selected: 0,
        }
    }

    /// `defs`: the text of `run.conf.default`; `file`: the menu's own file.
    pub fn load(defs: &Path, file: &Path) -> Menu {
        let defs_text = std::fs::read_to_string(defs).unwrap_or_default();
        let conf = std::fs::read_to_string(file).unwrap_or_default();
        let mut menu = Menu::new(parse_defs(&defs_text), &conf, |n| std::env::var(n).ok());
        menu.presets = load_presets(defs, &menu.settings);
        menu.fill_from_preset();
        menu.attention = read_attention(&attention_file(file));
        menu
    }

    /// Fills rows the menu file and environment leave unset from the selected
    /// preset, so the menu shows the values that will apply.
    fn fill_from_preset(&mut self) {
        let Some(row) = self.preset_row() else { return };
        let Some(name) = self.values[row].clone() else {
            return;
        };
        let Some((_, values)) = self.presets.iter().find(|(n, _)| *n == name) else {
            return;
        };
        let values = values.clone();
        for (name, value) in values {
            let Some(row) = self.settings.iter().position(|s| s.name == name) else {
                continue;
            };
            if self.values[row].is_none() {
                self.values[row] = Some(value);
            }
        }
    }

    /// Applies the selected preset after its row changed, clearing the rows
    /// the old preset set first.
    fn apply_preset_change(&mut self) {
        let Some(row) = self.preset_row() else { return };
        self.clear_preset_values();
        let Some(name) = self.values[row].clone() else {
            return;
        };
        let Some((_, values)) = self.presets.iter().find(|(n, _)| *n == name) else {
            return;
        };
        let values = values.clone();
        for (name, value) in values {
            let Some(row) = self.settings.iter().position(|s| s.name == name) else {
                continue;
            };
            self.values[row] = Some(value);
        }
    }

    fn preset_row(&self) -> Option<usize> {
        self.settings
            .iter()
            .position(|s| s.name == "VICTORY_PRESET")
    }

    fn clear_preset_values(&mut self) {
        let mut names = Vec::new();
        for (_, values) in &self.presets {
            for (name, _) in values {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
        for (row, setting) in self.settings.iter().enumerate() {
            if setting.name != "VICTORY_PRESET" && names.contains(&setting.name) {
                self.values[row] = None;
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
        self.settings.len() + 2
    }

    /// The action the selected row is, if it is not a setting.
    pub fn action(&self) -> Option<Action> {
        match self.selected.checked_sub(self.settings.len()) {
            Some(0) => Some(Action::Restart),
            Some(_) => Some(Action::Quit),
            None => None,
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
            // The action row takes no value.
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
            self.apply_preset_change();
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

    /// What applies for `row`: its value, else the default (`true`).
    pub fn effective(&self, row: usize) -> (&str, bool) {
        match self.value(row) {
            Some(v) => (v, false),
            None => (&self.settings[row].default, true),
        }
    }

    /// The file's text: a line for each setting that has a value.
    pub fn conf(&self) -> String {
        self.settings
            .iter()
            .zip(&self.values)
            .filter_map(|(s, v)| v.as_ref().map(|v| format!("{}={v}\n", s.name)))
            .collect()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.conf())
    }
}

/// Reads `presets/<preset>.conf` next to `run.conf.default` for each choice of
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
            let text =
                std::fs::read_to_string(dir.join("presets").join(format!("{name}.conf"))).ok()?;
            Some((name.clone(), parse(settings, &text)))
        })
        .collect()
}

/// `NAME=value` lines of the known settings (anything else is ignored, so a
/// hand-edited file can't make `run.sh` run what the menu doesn't list).
fn parse(settings: &[Setting], conf: &str) -> Vec<(String, String)> {
    conf.lines()
        .filter_map(|l| l.trim().split_once('='))
        .filter(|(n, v)| {
            settings.iter().any(|s| s.name == *n)
                && !v.is_empty()
                && v.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        })
        .map(|(n, v)| (n.to_owned(), v.to_owned()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFS: &str = "# header\n\n# Warm up.\n# More.\nVICTORY_WARM=\n\n# Size.\n# choices: a|b\nVICTORY_OUTPUT=a\nbad name=1\nMUTE=\n";

    fn none(_: &str) -> Option<String> {
        None
    }

    fn menu(conf: &str) -> Menu {
        Menu::new(parse_defs(DEFS), conf, none)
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
                let menu = Menu::new(settings.clone(), &conf, none);
                assert_eq!(
                    menu.value(row),
                    Some(choice.as_str()),
                    "{}={choice} should round-trip through parse()",
                    setting.name
                );
                assert_eq!(menu.conf(), conf);
            }
        }
    }

    #[test]
    fn presets_load_from_the_files_next_to_the_defaults() {
        const PRESETS: &str = "# Preset.\n# choices: potato|low\nVICTORY_PRESET=\n\n# LOD.\nVICTORY_LOD_SCALE=1.0\n\n# Cull.\nVICTORY_SMALL_CULL=1.0\n";
        let dir = tempfile::tempdir().unwrap();
        let defs = dir.path().join("run.conf.default");
        std::fs::write(&defs, PRESETS).unwrap();
        std::fs::create_dir(dir.path().join("presets")).unwrap();
        std::fs::write(
            dir.path().join("presets/potato.conf"),
            "VICTORY_LOD_SCALE=0.05\nVICTORY_SMALL_CULL=16.0\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("presets/low.conf"),
            "VICTORY_LOD_SCALE=0.1\n",
        )
        .unwrap();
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

        let mut menu = Menu::new(
            parse_defs(include_str!("../../../run.conf.default")),
            "VICTORY_PRESET=potato\n",
            none,
        );
        menu.presets = presets;
        menu.fill_from_preset();
        let row = menu
            .settings
            .iter()
            .position(|s| s.name == "VICTORY_LOD_SCALE")
            .unwrap();
        assert_eq!(menu.value(row), Some("0.05"));
    }

    #[test]
    fn a_preset_fills_and_clears_the_rows_it_owns() {
        const PRESETS: &str = "# Preset.\n# choices: potato|low\nVICTORY_PRESET=\n\n# LOD.\nVICTORY_LOD_SCALE=1.0\n\n# Cull.\nVICTORY_SMALL_CULL=1.0\n";
        let mut m = Menu::new(parse_defs(PRESETS), "", none);
        m.presets = vec![
            (
                "potato".into(),
                vec![
                    ("VICTORY_LOD_SCALE".into(), "0.05".into()),
                    ("VICTORY_SMALL_CULL".into(), "16.0".into()),
                ],
            ),
            (
                "low".into(),
                vec![("VICTORY_LOD_SCALE".into(), "0.1".into())],
            ),
        ];
        m.selected = 0;
        m.change(1);
        assert_eq!(m.value(0), Some("potato"));
        assert_eq!(m.value(1), Some("0.05"));
        assert_eq!(m.value(2), Some("16.0"));
        m.change(1);
        assert_eq!(m.value(0), Some("low"));
        assert_eq!(m.value(1), Some("0.1"));
        assert_eq!(m.value(2), None);
        m.change(1);
        assert_eq!(m.value(0), None);
        assert_eq!(m.value(1), None);
        assert_eq!(m.value(2), None);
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
    fn the_file_round_trips_and_wins_over_the_environment() {
        let env = |n: &str| (n == "MUTE").then(|| "1".to_owned());
        let m = Menu::new(parse_defs(DEFS), "VICTORY_OUTPUT=b\nMUTE=0\n", env);
        assert_eq!(m.value(1), Some("b"));
        assert_eq!(m.value(2), Some("0"));
        assert_eq!(m.conf(), "VICTORY_OUTPUT=b\nMUTE=0\n");
        let m = Menu::new(parse_defs(DEFS), "", env);
        assert_eq!(m.value(2), Some("1"));
    }

    #[test]
    fn unknown_names_and_odd_values_are_dropped() {
        let m = menu("EVIL=1\nMUTE=$(rm -rf ~)\nVICTORY_WARM=0\n");
        assert_eq!(m.conf(), "VICTORY_WARM=0\n");
    }

    #[test]
    fn rows_the_game_turned_off_are_marked() {
        let dir = std::env::temp_dir().join(format!("victory-menu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("menu.conf");
        std::fs::write(attention_file(&file), "MUTE=needs a sound card\nOTHER=x\n").unwrap();
        let defs = dir.join("defs");
        std::fs::write(&defs, DEFS).unwrap();
        let m = Menu::load(&defs, &file);
        assert_eq!(m.attention_for(2), Some("needs a sound card"));
        assert_eq!(m.attention_for(0), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn selection_wraps() {
        let mut m = menu("");
        m.up();
        assert_eq!(m.action(), Some(Action::Quit));
        m.up();
        assert_eq!(m.action(), Some(Action::Restart));
        m.change(1);
        m.reset();
        assert_eq!(m.conf(), "");
        m.up();
        assert_eq!(m.selected, 2);
        m.down();
        m.down();
        m.down();
        assert_eq!(m.selected, 0);
        assert_eq!(m.action(), None);
        assert_eq!(
            restart_flag(Path::new("local/menu.conf")),
            Path::new("local/restart")
        );
    }
}
