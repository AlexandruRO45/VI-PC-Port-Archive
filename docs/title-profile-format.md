# Title profiles

The engine is generic: a translator of console and system interfaces. What it knows of one title (where to patch its executable, which of its shaders play which role for the engine, and data tables) lives in a **title profile**, a file kept outside this repository. The engine reads one at start if one is there; without one, it runs the title as generically as it can, and every feature that needs the profile is off (said once in the log).

This repository holds the engine side only: the reader (`crates/victory-profile`), the roles it knows, the refusal rules, and tests with a made-up executable. It holds no profile of any real title.

## Where a profile is looked for

In order, the first that has a `profile.toml` for this executable:

1. the folder named by `VICTORY_TITLE_PROFILE_DIR`;
2. the folder of the title's executable;
3. `%LOCALAPPDATA%\foxhound\profiles\<hash>`, where `<hash>` is the BLAKE3 hash of the executable's file in hex.

A profile found for another executable is passed by, with a line. The launcher's **Load title profile…** button runs `victory title-profile install <profile.toml> <executable>`: the chosen profile is checked against the executable (another version, or a malformed profile, is refused and nothing is copied), then it and the table files beside it are copied into the third place. `victory title-profile status <executable>` prints one line (`loaded`, `other-version`, `refused`, `not-loaded`), which the launcher shows; without a profile loaded it greys the options that need one. The shader commands take the executable from `VICTORY_TITLE_EXE` (the launcher sets it), else the folder they are given.

## The file

`profile.toml`, plain text, with binary tables beside it:

```toml
format = 1

[image]
blake3 = "…64 hex digits…"     # the executable's file

[[patch]]
group = "some_group"            # applied all or nothing
offset = 0x1234                 # in the executable's image, as loaded
stock_len = 8                   # bytes checked from offset (default: as many as `replace` has)
stock_blake3 = "…64 hex…"       # BLAKE3 of those bytes; or stock = "…hex…", the bytes themselves
replace = "b8 {rate:u32} .. 90" # a template: hex bytes, `..` keeps a byte, {value:width} the engine fills in

[[place]]                       # an offset read while running (diagnostics), never written
name = "some_place"
offset = 0x5678                 # or value = 0x48, a number

[[shader]]
role = "bake"                   # what the engine does with it
hash = "0123456789abcdef"       # the engine's 16-hex id of the program
# or, for shaders known by name:
# name_len = 24
# name_fnv = "…16 hex…"         # FNV-1a 64 of the name

# or by the 16-byte digest the shader's container carries:
# digest = "…32 hex…"

[[code_patch]]                  # a patch of a shader's own code before translation
role = "tiled_light_writers"
digest = "…32 hex…"             # or hash = "…16 hex…"
offset = 0x40                   # in the program
expect = "…hex…"                # the bytes there; a shader that differs is left alone
replace = "…hex…"               # as many bytes as `expect`

[[table]]
name = "bcpack"
file = "bcpack-tables.dat"     # beside profile.toml
blake3 = "…64 hex…"
```

Unknown keys refuse the file (a misspelling is not silently ignored).

## Patch templates and the values the engine fills in

A patch's `replace` is a template. Each value is written little-endian, and only the engine fills it in, from its own settings, never from the profile:

| Value | Width | What it is |
|---|---|---|
| `rate` | u32 | the frame rate the program is given (`VICTORY_FRAME_INTERVAL_MS`, `VICTORY_TITLE_FPS`); 0 for no limit |
| `sim_rate` | u32 | the rate its shortest timer step is made of: `rate`, or 1000 for no limit |
| `output_width`, `output_height` | u32 | the display mode of a native output |
| `scanout_bytes` | u32 | the scanout reservation for that mode (two tiled RGBA8 surfaces, rounded to 2 MiB) |
| `ui_width`, `ui_height` | u32 | the optional wide interface canvas |
| `scene_scale` | f32 | the scene's scale of the output |
| `upscaler_mode` | u8 | the FidelityFX quality mode (0 native AA to 4 ultra performance) |
| `upscaler_scale` | f32 | that mode's scale |

The engine applies these groups when asked: `native_output` and `scene_scale` for a native output (`VICTORY_NATIVE_1440P`, `VICTORY_NATIVE_ULTRAWIDE`, `VICTORY_RENDER_1080P`), `upscaler_path` for the upscaler route (DLSS, FSR in its place, `VICTORY_FSR_PATH`), and `frame_rate` for a frame rate. A group is applied all or nothing: every site's stock bytes are checked first, and nothing is written if one differs or if the group asks for a value the run has not given. A template value the engine does not know refuses that group (not the profile); a width other than the value's own refuses the profile. Without a profile, or without the group, the program keeps its own output, upscaling and frame rate, and the run says so once.

A group writes every one of its sites each time it is applied, whatever the values. For some values a site's result can equal what the program already holds there, or a site can redirect a load to a literal holding the same value the stock constant holds. The engine does not skip such sites, because a rule that skips sites for particular values would be logic about one program. The program behaves the same, but its image is not byte for byte what code that skipped those writes made. Profiles are checked against such code by behaviour, not by bytes alone, where this applies.

## Roles

A role names what the engine does with a shader, never what the title calls it:

| Role | The engine… |
|---|---|
| `bake` | uploads the textures it picks by index before it draws |
| `bake_geometry` | treats it as the geometry stage of a bake |
| `interface_composite` | takes the picture before it as the scene without the interface (frame generation) |
| `scene_kernel_64` | runs it 64 lanes wide |
| `leave_out` | does not run it by default (`VICTORY_LEAVE_OUT` adds hashes; `VICTORY_LEAVE_OUT_PROFILE=0` runs the role's shaders) |
| `early_pipeline` | makes its pipeline early |
| `face_shapes` | gives it the blend-shape map made at creation |
| `ambient.*` | uses it for the stand-in for indirect light (each sub-role one input) |
| `water.*` | applies the water fixes to it; `water.leave_out`: does not run it with `VICTORY_WATER_LEAVE_OUT=1` (the launcher's water setting "nopatches") |
| `pass.*` | counts it in the culling census under that number (`pass.0` to `pass.8`) |

The translator's roles (`scene_kernel_64`, `wave_wide`, `wave_wide_refused`, `tile_list_append`, `tiled_light_writers`, `tile_list_local_plain`, `shadow_rays`) and code patches decide how shaders are translated: the profile's translation key (a digest of those alone, with the format number) is part of the shader cache's key, so a profile that changes a translation translates anew, and one that changes only other roles does not. The run and the shader commands (`victory shaders`, `victory warm`) read the same profile in the same way.

Other roles: `scene_input` (pipelines made at creation), `rt_resolve` and `probe_ray_activation` (left out of cold pipeline making), `cull_census` (a diagnostic count).

A role the engine does not know is left out with a line, not an error.

## Widescreen output and HUD

The launcher offers 3440x1440, 3840x1080 and 5120x1440. Set `VICTORY_NATIVE_ULTRAWIDE` to one of those sizes to select it from the command line. The value `1` still selects 3440x1440. With an ultrawide output selected, `VICTORY_ULTRAWIDE_HUD=1` enables the wide interface. Set `VICTORY_HUD_POSITION=centered` or `edges` to choose its placement.

| Patch group | When it is used |
|---|---|
| `native_output` and `scene_scale` | Every native output. With the wide HUD enabled, `scanout_bytes` includes both pairs of display and interface surfaces. |
| `native_viewport` | Optional additional settings viewport patch for native output with the wide HUD off. |
| `wide_scene_pool` | The effective scene has more pixels than 2560x1440. The profile supplies checked pool size and relocation patches. |
| `wide_target_heap` | 5120x1440 output with an effective scene above that pixel count. The profile supplies checked heap size and total budget patches. |
| `wide_hud` | Wide HUD enabled. The profile supplies checked layout and map patches. The engine provides `ui_width`, `ui_height`, `output_width` and `output_height`. |
| `wide_hud_hooks` | Wide HUD enabled. Exactly one stock check for each interface call site, each five bytes with `replace = ".. .. .. .. .."`. |

For the wide scene pool, `wide_scene_array_rva` must equal the original image size and `wide_scene_array_bytes` must be positive and at most 1 MiB. The loader reserves a writable, zero-filled section at that RVA. Supply `wide_scene_commit_bytes` for the pool alone and `wide_target_commit_bytes` when the target heap also applies. Each gives the minimum available Windows commit in bytes. The engine compares the scene after upscaler scaling. At 3440x1440 without an upscaler, the scene is 2408x1008 with either HUD setting.

A scene wider than 4096 pixels requires the wide directional-shadow tile layout. List every affected compute shader by digest in `[[shader]]` records for `wide_shadow_tiles.writer`, `wide_shadow_tiles.scalar_reader` and `wide_shadow_tiles.vector_reader`. Each role needs at least one shader. Supply matching, non-overlapping `[[code_patch]]` records under the role `wide_shadow_tiles` for all listed digests. The launcher checks coverage before selecting the layout, and translation refuses a listed shader if its expected bytes do not match. The shader cache keys this layout separately.

The wide HUD consumes named `[[place]]` records. These records are specific to the executable checked by the profile.

- The call locations are `hud.map_cursor_call`, `hud.map_snap_call`, `hud.map_ray.destination`, `hud.map_ray.pin`, `hud.map_ray.interior`, `hud.map_ray.region` and `hud.loading_viewport_call`.
- The image locations are `hud.frontend`, `hud.user_pause`, `hud.menu_pause`, `hud.pause_phase`, `hud.movie_ready`, `hud.modal_manager`, `hud.local_player`, `hud.manager` and `hud.component_function`.
- The interface fields are `hud.quick_select_id`, `hud.pause_menu_id`, `hud.shop_menu_id`, `hud.modal_state`, `hud.entries`, `hud.count`, `hud.entry_stride`, `hud.entry_component`, `hud.component_function_slot`, `hud.component_state`, `hud.component_flags`, `hud.component_transition`, `hud.movie_mode`, `hud.movie_surface`, `hud.movie_left` and `hud.movie_width`.

Use shader hashes for `ui.occluded_marker` and for the role pairs `ui.prompt.marker`, `ui.prompt.glyphs`, `ui.prompt.shape`, `ui.anchor.caption` and `ui.anchor.outline` with `.vs` and `.ps` suffixes. `ui.anchor.icon.vs` is a vertex-only role. The dialog roles are `ui.dialog.band`, `ui.dialog.panel` and `ui.dialog.shape`. The pause roles are `ui.pause.panel` and `ui.pause.shape`.

The prompt, anchor, dialog and pause bindings use `.slot` and `.bytes` on their respective unsuffixed names. Marker, caption and outline also use `.depth`. Dialog band and both pause roles use `.indices`. The layout fields `ui.transform.base`, `ui.transform.x` and `ui.transform.y` are byte offsets. `ui.prompt.button_x`, `ui.prompt.button_y` and `ui.backplate.horizontal_scale` hold the IEEE 754 bit patterns for their respective floats.

## Refusals

- **Another executable:** the whole profile is refused.
- **Another format number:** the whole profile is refused (read before the rest, so a newer format with new keys is said as such).
- **Patch sites that overlap**, in one group or in two: the whole profile is refused.
- **A table file that is not a plain name** beside the profile (a folder, a drive, a stream): the whole profile is refused.
- **A patch group whose stock bytes differ** at any of its sites (or cannot be read): the group is skipped whole; nothing of it is written. Other groups are checked on their own.
- **A table whose file is missing or hashes otherwise:** refused; the feature that needs it is off.
- **A malformed entry:** the whole profile is refused, with the entry named.

Every line says file names and hashes, never title words.

## Making a profile

A profile is made by whoever has the knowledge of a title, from the values that title needs. It is not part of this repository, and none is distributed from here.
