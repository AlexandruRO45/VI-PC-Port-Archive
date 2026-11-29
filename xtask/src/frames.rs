//! `cargo xtask frames <log>...`: a run's frame time from its log, and how
//! several runs of the same scene compare.
//!
//! Reads the line the GPU host logs every five seconds:
//!
//! `12.3 fps, 81.3 ms/frame (40.1 preparing: ...; 35.0 on the GPU; ...),
//! 1520 draws/frame, dropped 3 without a host pipeline ...`
//!
//! The first reports of a run (loading, pipelines still being made) are
//! skipped with `--skip`. For an A/B, record a path once with
//! `VICTORY_INPUT_RECORD` and replay it with `VICTORY_INPUT_REPLAY` on each
//! build, so every log covers the same frames.

use std::path::Path;

use anyhow::{Context, Result};

/// One five-second report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sample {
    pub ms: f64,
    pub preparing: f64,
    pub gpu: f64,
    pub draws: f64,
    pub dropped: f64,
}

/// The number before `suffix` in `line`, read backwards from it.
fn number_before(line: &str, suffix: &str) -> Option<f64> {
    let end = line.find(suffix)?;
    let head = line[..end].trim_end();
    let start = head
        .rfind(|c: char| !(c.is_ascii_digit() || c == '.'))
        .map_or(0, |i| i + 1);
    head[start..].parse().ok()
}

/// A report line's numbers; `None` for every other line.
pub(crate) fn parse_line(line: &str) -> Option<Sample> {
    let at = line.find(" ms/frame (")?;
    // The figures, from the frame time on: before it, the log's own prefix.
    let ms = number_before(line, " ms/frame (")?;
    let rest = &line[at..];
    Some(Sample {
        ms,
        preparing: number_before(rest, " preparing").unwrap_or(0.0),
        gpu: number_before(rest, " on the GPU").unwrap_or(0.0),
        draws: number_before(rest, " draws/frame").unwrap_or(0.0),
        dropped: number_before(rest, " without a host pipeline").unwrap_or(0.0),
    })
}

/// Every report in a log, in order.
pub(crate) fn parse(log: &str) -> Vec<Sample> {
    log.lines().filter_map(parse_line).collect()
}

/// One run, summed up.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Summary {
    pub name: String,
    pub samples: usize,
    pub mean: f64,
    pub median: f64,
    pub worst: f64,
    pub preparing: f64,
    pub gpu: f64,
    pub draws: f64,
    pub dropped: f64,
}

/// `samples` without the first `skip`, summed up; `None` if none are left.
pub(crate) fn summarize(name: &str, samples: &[Sample], skip: usize) -> Option<Summary> {
    let kept = samples.get(skip..).filter(|s| !s.is_empty())?;
    let n = kept.len() as f64;
    let mean = |f: fn(&Sample) -> f64| kept.iter().map(f).sum::<f64>() / n;
    let mut ms: Vec<f64> = kept.iter().map(|s| s.ms).collect();
    ms.sort_by(f64::total_cmp);
    let median = if ms.len() % 2 == 1 {
        ms[ms.len() / 2]
    } else {
        (ms[ms.len() / 2 - 1] + ms[ms.len() / 2]) / 2.0
    };
    Some(Summary {
        name: name.to_string(),
        samples: kept.len(),
        mean: mean(|s| s.ms),
        median,
        worst: ms[ms.len() - 1],
        preparing: mean(|s| s.preparing),
        gpu: mean(|s| s.gpu),
        draws: mean(|s| s.draws),
        dropped: mean(|s| s.dropped),
    })
}

/// A Markdown table of the runs; from the second on, the mean frame time
/// against the first run's.
pub(crate) fn table(runs: &[Summary]) -> String {
    let mut out = String::from(
        "| run | reports | ms/frame mean | median | worst | fps | preparing | GPU | draws/frame | dropped/frame | vs first |\n\
         |---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    let first = runs.first().map(|r| r.mean);
    for r in runs {
        let vs = match first {
            Some(f) if f > 0.0 && !std::ptr::eq(r, &runs[0]) => {
                format!("{:+.1}%", (r.mean - f) / f * 100.0)
            }
            _ => "-".to_string(),
        };
        let fps = if r.mean > 0.0 { 1000.0 / r.mean } else { 0.0 };
        out.push_str(&format!(
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.0} | {:.1} | {} |\n",
            r.name,
            r.samples,
            r.mean,
            r.median,
            r.worst,
            fps,
            r.preparing,
            r.gpu,
            r.draws,
            r.dropped,
            vs
        ));
    }
    out
}

/// Reads each log and prints the table.
pub(crate) fn run(logs: &[std::path::PathBuf], skip: usize) -> Result<()> {
    let mut runs = Vec::new();
    for path in logs {
        let text = read_log(path)?;
        let name = path.file_stem().map_or_else(
            || path.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        );
        let samples = parse(&text);
        match summarize(&name, &samples, skip) {
            Some(s) => runs.push(s),
            None => eprintln!(
                "{}: {} frame reports, none left after skipping {skip}",
                path.display(),
                samples.len()
            ),
        }
    }
    anyhow::ensure!(!runs.is_empty(), "no frame reports in the logs given");
    print!("{}", table(&runs));
    Ok(())
}

/// A log as text, whether PowerShell wrote it as UTF-16 or not.
fn read_log(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if let [0xFF, 0xFE, rest @ ..] = bytes.as_slice() {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        return Ok(String::from_utf16_lossy(&units));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = "2026-11-29T12:00:05.123Z  INFO victory_gpu::host: 12.3 fps, 81.3 ms/frame \
        (40.1 preparing: copies 30.0 ms 12.5 MB, textures 5.0 ms 3.0 MB; 35.0 on the GPU; \
        0.5 copying back 0.1 MB), 1520 draws/frame, dropped 3 without a host pipeline (0 being made) \
        and 2 indirect; 10 root-view slots/frame";

    #[test]
    fn a_report_line_gives_its_figures() {
        let s = parse_line(LINE).expect("a report");
        assert_eq!(s.ms, 81.3);
        assert_eq!(s.preparing, 40.1);
        assert_eq!(s.gpu, 35.0);
        assert_eq!(s.draws, 1520.0);
        assert_eq!(s.dropped, 3.0);
    }

    #[test]
    fn colour_codes_and_other_lines_are_no_report() {
        let coloured = format!(
            "\x1b[32m INFO\x1b[0m \x1b[2mvictory_gpu::host\x1b[0m: {}",
            &LINE[48..]
        );
        assert_eq!(parse_line(&coloured).map(|s| s.ms), Some(81.3));
        assert!(parse_line("host textures: 120 (300 MB)").is_none());
        assert!(parse_line("GPU 3.20 ms/frame in 10.0 commands/frame: draw").is_none());
    }

    #[test]
    fn warm_up_reports_are_skipped_and_the_rest_summed() {
        let ms = [900.0, 500.0, 100.0, 120.0, 80.0];
        let samples: Vec<Sample> = ms
            .iter()
            .map(|&ms| Sample {
                ms,
                preparing: ms / 2.0,
                gpu: ms / 4.0,
                draws: 1000.0,
                dropped: 1.0,
            })
            .collect();
        let s = summarize("main", &samples, 2).expect("three left");
        assert_eq!(s.samples, 3);
        assert_eq!(s.mean, 100.0);
        assert_eq!(s.median, 100.0);
        assert_eq!(s.worst, 120.0);
        assert_eq!(s.preparing, 50.0);
        assert!(summarize("main", &samples, 5).is_none());
    }

    #[test]
    fn the_table_compares_each_run_with_the_first() {
        let run = |name: &str, mean: f64| Summary {
            name: name.into(),
            samples: 10,
            mean,
            median: mean,
            worst: mean,
            preparing: 0.0,
            gpu: 0.0,
            draws: 0.0,
            dropped: 0.0,
        };
        let t = table(&[run("main", 1000.0), run("perf-1", 850.0)]);
        let rows: Vec<&str> = t.lines().collect();
        assert_eq!(rows.len(), 4);
        assert!(rows[2].starts_with("| main |") && rows[2].ends_with("| - |"));
        assert!(
            rows[3].contains("| 1.2 |") && rows[3].ends_with("| -15.0% |"),
            "{}",
            rows[3]
        );
    }

    #[test]
    fn a_utf16_log_from_powershell_reads_as_text() {
        let dir = std::env::temp_dir().join("xtask-frames-utf16");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("run.log");
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend(LINE.encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&path, bytes).unwrap();
        let text = read_log(&path).unwrap();
        assert_eq!(parse(&text).len(), 1);
    }
}
