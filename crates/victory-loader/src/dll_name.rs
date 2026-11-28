//! Validation of the DLL names a title's import table asks the loader to map.
//!
//! Import names are untrusted: they come from the title image, not from us.
//! Only a plain file name may be joined to the title directory, so that a
//! hostile image cannot point the loader at a file elsewhere.

use std::path::{Path, PathBuf};

/// Whether `name` is a plain file name, safe to join to a directory.
///
/// Rejects empty names, `.`/`..`, anything containing a path separator or a
/// drive/stream colon, and ASCII control characters. Ordinary Windows module
/// names (`kernel32.dll`, `api-ms-win-crt-runtime-l1-1-0.dll`, names with
/// spaces or dots inside) are accepted.
pub(crate) fn is_plain_dll_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    // A separator, drive letter or NTFS stream would escape the directory.
    if name.contains(['/', '\\', ':']) {
        return false;
    }
    // Control characters can hide truncation or make the OS reinterpret the name.
    if name.chars().any(|c| c.is_ascii_control()) {
        return false;
    }
    // Redundant after rejecting separators, but states the traversal rule directly.
    !name.split(['/', '\\']).any(|segment| segment == "..")
}

/// `dir/name` when `name` is a plain file name; `None` otherwise.
///
/// The caller must not join an untrusted name without going through this.
pub(crate) fn title_dll_path(name: &str, dir: &Path) -> Option<PathBuf> {
    is_plain_dll_name(name).then(|| dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_ordinary_dll_names() {
        for name in [
            "kernel32.dll",
            "d3d12core.dll",
            "api-ms-win-crt-runtime-l1-1-0.dll",
            "my game.dll",
            "a..b.dll",
            "xbox.extension.dll",
        ] {
            assert!(is_plain_dll_name(name), "{name:?} should be accepted");
        }
    }

    #[test]
    fn rejects_names_that_escape_the_title_directory() {
        for name in [
            "..\\x.dll",
            "../x.dll",
            "a/b.dll",
            "/abs.dll",
            "C:\\x.dll",
            "..",
            ".",
            "",
            "a\x01b.dll",
            "dir\\..\\x.dll",
            "\\\\server\\share\\x.dll",
            "C:x.dll",
            "a:b.dll",
        ] {
            assert!(!is_plain_dll_name(name), "{name:?} should be rejected");
        }
    }

    #[test]
    fn title_dll_path_skips_traversal_names() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "..\\..\\evil.dll",
            "../evil.dll",
            "/etc/ld.so.preload",
            "C:\\evil.dll",
        ] {
            assert_eq!(title_dll_path(name, dir.path()), None, "{name:?}");
        }
        assert_eq!(
            title_dll_path("kernel32.dll", dir.path()),
            Some(dir.path().join("kernel32.dll"))
        );
    }
}
