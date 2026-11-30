//! Per-program loop caps (`VICTORY_LOOP_CAPS`), off unless set.
//!
//! `VICTORY_LOOP_CAPS=<hash>=<cap>[,<hash>=<cap>..]` gives the programs whose
//! container's BLAKE3 starts with `<hash>` (the 16 hex digits a run's log
//! names a shader by) their own iteration limit instead of the stage's
//! (`lower.rs` `iteration_limit`; compute is 4,096).
//!
//! Why: the ray traversal a1b20bc47e3c9597 walks acceleration structures
//! that still hold bad nodes, and ~800 of its lanes run to the 4,096 limit
//! every frame (`VICTORY_FAULT_TAGS=1` run: 1.4M caps in 1,453 frames, a
//! few hundred faults). A capped lane is killed and stores nothing, so that
//! work is thrown away; on an RX 7800 XT that one dispatch was the largest
//! event of the frame in RGP. A lower cap for that program throws it away
//! sooner.
//!
//! shortcut: a genuine loop longer than the cap is cut short too; remove the
//! caps once the structures stop holding bad nodes.
//!
//! The value is part of the translation: the shader cache keys on it
//! ([`revision`]); a changed program's native pipelines are rejected by name
//! and made again.

use std::sync::OnceLock;

fn caps() -> &'static [(String, u32)] {
    static CAPS: OnceLock<Vec<(String, u32)>> = OnceLock::new();
    CAPS.get_or_init(|| {
        let Ok(spec) = crate::envs::var("VICTORY_LOOP_CAPS") else {
            return Vec::new();
        };
        spec.split(',')
            .filter_map(|item| {
                let (hash, cap) = item.trim().split_once('=')?;
                let hash = hash.trim().to_ascii_lowercase();
                let cap = cap.trim().parse::<u32>().ok().filter(|&c| c >= 1)?;
                (hash.len() >= 8 && hash.chars().all(|c| c.is_ascii_hexdigit()))
                    .then_some((hash, cap))
            })
            .collect()
    })
}

/// The cap `VICTORY_LOOP_CAPS` gives this container's program, if any.
pub fn cap_for(container: &[u8]) -> Option<u32> {
    let caps = caps();
    if caps.is_empty() {
        return None;
    }
    let hex = blake3::hash(container).to_hex();
    caps.iter()
        .find(|(hash, _)| hex.starts_with(hash.as_str()))
        .map(|&(_, cap)| cap)
}

/// The shader cache key's revision for a capped program.
pub fn revision(container: &[u8]) -> Option<String> {
    cap_for(container).map(|cap| format!("victory loop cap 1 {cap}"))
}
