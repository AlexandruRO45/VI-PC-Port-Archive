# Mod callback (experimental)

**Experimental.** The callback and the struct below may change between releases; do not build on them as a stable
interface yet. A fault seen with a mod has to be reproduced without it before it is reported.

Every `.dll` in `%LOCALAPPDATA%\victory\mods` is loaded, in name order, just before the title starts. The first lines
of the log say `Mods: none` or list the mods the run loaded, each is named, loaded or not, and every crash report
has a `mods loaded:` line. A mod runs inside the game's process with full access: only put DLLs there that you
trust, and say so when you report a crash.

## `victory_on_title_mapped`

A mod DLL may export `int __cdecl victory_on_title_mapped(const TitleInfo *info)`.

- **When:** once per run, after the title's image is mapped and its imports are bound, before any title code runs.
  Mods are called in name order, on the thread that runs the layer's start-up, before the thread that runs the
  title is created: the title's own DLL attach and TLS callbacks have not run. A DLL without the export is still
  loaded, so its `DllMain` runs, but it is not called. Only mods the layer already loaded are called.
- **Argument:** `TitleInfo` is `{ uint32_t struct_size; uint32_t version; void *image_base; uint64_t image_size;
  const wchar_t *exe_path; }`. `struct_size` is the size of the struct as passed, `version` is 1, `image_base` and
  `image_size` describe the mapped title image, and `exe_path` is the absolute, NUL-terminated path of the title's
  exe. The struct is valid only during the call, so copy what you need; `image_base`, `image_size` and the
  `exe_path` buffer stay valid for the whole run.
- **Return value:** 0 means the mod took the notification. Nonzero means the mod declined (for example an
  unsupported build): the value is logged, the mod stays loaded and the title runs on. Nothing else changes.
- **Growth:** new fields are only appended after `exe_path`, and only together with a higher `version`; existing
  fields keep their meaning. A mod should check `version` and `struct_size` before reading past `exe_path`.
- The layer does not catch a mod's crashes.
