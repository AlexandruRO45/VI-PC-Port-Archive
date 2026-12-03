#!/usr/bin/env python3
"""Summarize a startup log directory (and optional shader cache) into Markdown.

Reads raw logs produced by tools/startup/run.ps1 / debug_launch.py. The report is
built only from allowlisted structured values: known reason/outcome tokens, decimal
IDs and counts, hexadecimal HRESULT/format/flag codes, slot numbers and known
gfx2hlsl mnemonic categories. Any other text (free-form debug messages, shader
failure lines, module/object names, paths, addresses, links) is never copied; it is
grouped under a fixed "other" label. Raw snippets stay in the local log files.
Uses only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any, Iterable


LOG_EXTENSIONS = {".txt", ".log", ".out"}

DSTORAGE_OK_OUTCOMES = {
    "done",
    "empty",
    "inflated",
    "inflated (larger/short)",
    "inflated (chunked stream piece 0)",
    "inflated (slice from stream cache)",
    "bcpack decoded",
    "inflated + bcpack decoded",
}

# Allowlists: the only values that may be copied from a log into the report.
# Every refusal reason src/startup_stubs/d3d12_memory_srv.inl can log, in the order of its checks.
SLOT70_REASONS = {
    "null_destination",
    "unreadable_resource",
    "unreadable_view",
    "null_address",
    "unsupported_description",
    "destination_outside_view_heaps",
    "gpu_written_resource",
    # the acceleration-structure holds of publish_as_srv (memory_srv_as.h, as_srv_refusal_name)
    "as_unaligned",
    "as_not_placed",
    "as_wrong_state",
    "buffer_unavailable",
    "texture_unavailable",
    "texture_no_resource",
    "texture_unreadable",
    "texture_over_64mib",
    # the partial-tile holds of device_memory_srv
    "partial_tile_xg_rows",
    "partial_tile_beyond_xg_size",
    # the console-layout holds of device_memory_srv (#2015)
    "unsupported_desktop_format",
    "console_layout_xg_rows",
    "console_layout_without_footprints",
    "console_layout_beyond_xg_size",
    "overlapping_resource",
}
# Fixed first-refusal reasons of the compute Dispatch path in src/startup_stubs/d3d12_compute_dispatch.inl.
# Only an exact match is counted under its own name; every other string is "other (text omitted)" and is
# never copied into the report. The program key, group counts, addresses and descriptor words are dropped.
# check_allowlist_covers_source_reasons scans the C++ sources and fails when a reason literal is added
# there without being added here too; update this set in the same PR that adds a refusal reason.
COMPUTE_DISPATCH_REASONS = frozenset({
    'a compute root SRV address is not 4-byte aligned',
    'a compute root SRV crosses the end of a placed buffer',
    'a compute root SRV has a null address',
    'a compute root SRV has fewer than 4 aligned bytes in its placed buffer',
    'a compute root SRV has fewer than 4 aligned bytes in its upload allocation',
    'a compute root SRV is in a placed buffer that does not alias title memory',
    'a compute root SRV is in a placed buffer with mixed GPU and CPU writes',
    'an input is in a placed buffer with mixed GPU and CPU writes',
    'an input range is outside its placed buffer',
    'a compute root SRV is in title memory outside any placed buffer',
    'a compute root SRV range is not 16-byte aligned in its resource',
    'a compute root SRV range is outside its desktop buffer',
    'a compute root SRV was not set since the compute root',
    "a compute root SRV's resource is on another device",
    "a compute root SRV's resource is released",
    "a compute root SRV's resource was not created in the common state",
    'a compute root UAV address is not 16-byte aligned',
    'a compute root UAV buffer has no unordered access',
    'a compute root UAV has a null address',
    'a compute root UAV has no original ISA descriptor words for entry constants',
    'a compute root UAV is in a placed buffer that does not alias title memory',
    'a compute root UAV is outside any placed buffer',
    'a compute root UAV range exceeds the D3D12 buffer view element limit',
    'a compute root UAV range is not 16-byte aligned in its resource',
    'a compute root UAV range is not whole dwords',
    'a compute root UAV range is not writable title memory',
    'a compute root UAV range is outside its desktop buffer',
    'a compute root UAV range is outside its placement',
    'a compute root UAV range overlaps or crosses active placements',
    'a compute root UAV was not set since the compute root',
    "a compute root UAV's resource could not be retained with the recording",
    "a compute root UAV's resource is released",
    "a compute root UAV's resource was not created in the common state",
    'a compute root input is not a shader resource view parameter',
    'a compute root output is not an unordered access view parameter',
    'a content view token is not readable',
    'a formatted input has no word 3 the program decodes',
    'a group count is over the limit',
    'a half buffer store requires matching format, stride and structured bounds',
    "a heap index word is not in the list's upload memory",
    'a heap index word is outside its table buffer',
    "a heap record is outside the list's view heap",
    'a null input could not get its zero bytes',
    'a placed material buffer has no coherent desktop backing',
    'a raw buffer writer was bound to a non-buffer UAV',
    'a raw buffer writer was bound to a non-buffer backing',
    'a resource heap range outside the supported layout',
    'a resource that is not a raw table buffer or a 1D/2D/2D-array/3D/cube texture',
    'a sampler from the sampler heap',
    'a sampler heap span that is not 16-byte entries below the fallback',
    'a sampler that is not a plain static one',
    'a table descriptor is not bound',
    'a typed input DST_SEL is not the identity',
    'a typed input FORMAT is not 32 bits per channel',
    'a typed input descriptor is swizzled or not bounds-checked by record',
    'a typed input has fewer channels than the program reads',
    'a typed input range does not start at a whole element',
    'a typed input stride is not its element size',
    'a typed input token is not a typed buffer view with 32-bit channels',
    'a typed output DST_SEL is not the identity',
    'a typed output FORMAT has another width than the stored components',
    'a typed output FORMAT is not 32 bits per channel',
    'a typed output descriptor is swizzled or not bounds-checked by record',
    'a typed output stride is not its element size',
    'a typed output token is not a typed buffer UAV of the stored width',
    'a whole copied output UAV requires X2W_COPIED_OBJECT_UAV',
    'an MTBUF byte window requires a buffer SRV',
    'an MTBUF byte window requires identity DST_SEL',
    'an MTBUF byte window requires identity component mapping',
    'an entry value names a descriptor that is not a buffer input or output',
    'an entry value source is unknown',
    'an entry value that is not a root constant or a buffer descriptor word',
    'an entry value was not set since the compute root',
    'an exact-width image store requires a matching output texture channel count',
    'an exact-width image store requires typed UAV store support',
    'an image atomic requires an R32_UINT UAV',
    'an image field entry value names a view that is not a texture input',
    'an image field source has a format whose descriptor extent is not its width',
    'an image field source is not an input texture',
    'an indexed atomic output needs a slot-19 token view',
    'an indexed atomic output view has an unsupported stride or range',
    'an input 1D texture has no recorded view description',
    'an input 2D array texture has no recorded view description',
    'an input 3D texture has no recorded view description',
    'an input buffer descriptor has a null address',
    'an input buffer descriptor has zero records',
    'an input buffer range exceeds the D3D12 raw SRV limit or is not whole dwords',
    'an input buffer range is not 16-byte aligned in its resource',
    'an input buffer range is over 16 MiB or not whole dwords',
    'an input buffer view has no element size or overflows',
    'an input buffer view token names a committed buffer',
    "an input buffer view token names the list's upload memory",
    "an input buffer view token's buffer is placed on another device",
    "an input buffer view token's placed buffer is not indexed at its range",
    "an input buffer view token's resource does not hold its range",
    "an input buffer view token's resource is not on a default or upload heap",
    "an input buffer's resource is on another device",
    "an input buffer's resource is released",
    "an input buffer's resource was not created in the common state",
    'an input cube texture has no recorded view description',
    'an input is in a placed buffer that does not alias title memory',
    'an input is in title memory outside any placed buffer',
    'an input range could not be copied from title memory',
    'an input range crosses the end of a placed buffer',
    'an input range crosses the end of its upload allocation',
    'an input range in title memory is not readable',
    'an input range is outside its desktop buffer',
    'an input texture could not be uploaded',
    'an input texture entry is not the token of a shader resource view',
    'an input texture has no desktop texture to sample',
    'an input texture view does not fit its texture',
    'an input texture view has a packed format',
    'an input texture view is not 1D',
    'an input texture view is not 2D',
    'an input texture view is not 2D array',
    'an input texture view is not 3D',
    'an input texture view is not cube',
    'an input view token has a truncated constant buffer view',
    'an input view token has a truncated shader resource view',
    'an input view token has an unrecognized slot',
    'an input view token has no desktop resource',
    'an input view token is a render or depth view',
    'an input view token is a sampler',
    'an input view token is an unordered access view',
    'an input view token is not a buffer view of a desktop resource',
    'an input view token is unknown',
    'an input view token names an object that is not a resource',
    "an input view token's placed or copied resource has no desktop backing",
    "an input view token's resource is not a wrapper",
    'an output 1D texture mip is outside the resource',
    'an output 3D texture W range is outside the mip',
    'an output 3D texture mip is outside the resource',
    'an output UAV belongs to a different device',
    'an output UAV covers only part of a copied placement',
    'an output UAV has no supported byte interval',
    'an output UAV interval crosses the end of its buffer',
    'an output UAV interval exceeds the D3D12 buffer view element limit',
    'an output UAV interval is empty',
    'an output UAV interval is not 16-byte aligned in its buffer',
    'an output UAV interval is not whole dwords',
    'an output UAV interval is over 16 MiB',
    'an output UAV interval starts past its buffer',
    'an output UAV placement address overflows',
    'an output UAV range no longer resolves to its token owner',
    'an output UAV range overlaps or crosses active placements',
    'an output UAV without guest shadow is not on the default heap',
    'an output buffer descriptor has zero records',
    'an output buffer descriptor is a view token',
    'an output buffer has no unordered access',
    'an output buffer is also an input',
    'an output buffer range is not 16-byte aligned in its resource',
    'an output buffer range is over 16 MiB or not whole dwords',
    "an output buffer's resource was not created in the common state",
    'an output half buffer format does not support typed UAV stores',
    'an output half buffer is not element-aligned in its resource',
    'an output half buffer range is over 16 MiB',
    'an output is in a placed buffer that does not alias title memory',
    'an output is in title memory outside any placed buffer',
    'an output packed D16 buffer format does not support typed UAV stores',
    'an output packed D16 buffer is not element-aligned in its resource',
    'an output packed D16 buffer range is over 16 MiB',
    'an output range crosses the end of a placed buffer',
    'an output texture array view is outside the resource',
    'an output texture entry is not the token of an unordered access view',
    'an output texture format is not a float or normalized one',
    'an output texture is also an input of the dispatch',
    'an output texture view has a packed format',
    'an output texture view is not 2D',
    'an output texture view is not a 2D array',
    'an output texture view or resource is not 1D',
    'an output texture view or resource is not 3D',
    'an output texture view was not created on the desktop',
    'an output token does not identify a slot-19 UAV',
    'an output token has no desktop resource',
    'an output token has no original ISA descriptor words for entry constants',
    'an output token lacks a materialized explicit counterless UAV',
    "an output token's backing could not be retained with the recording",
    "an output token's backing does not uniquely alias its guest byte interval",
    "an output token's backing lacks tracked UAV access",
    'an output typed buffer format does not support typed UAV stores',
    'an output typed buffer is not element-aligned in its resource',
    'an output typed buffer range is over 16 MiB',
    'an unknown manifest line',
    'an unsupported compute output view',
    'entry value, input or output count',
    'formatted D16 write has an incompatible typed buffer UAV',
    'formatted D16 write needs the original typed buffer view',
    'heap token textures are not bound yet',
    'manifest version',
    'native translation from another compiler revision; rebuild it',
    'native translation without a revision; rebuild it',
    'no compiled program',
    'more than 32 entry values',
    'no descriptor heap on this device',
    'no sampler heap is set on the list',
    'no translation',
    'not a compute manifest',
    'pipeline creation failed',
    'pipeline creation failed (adapter has no 32-lane waves)',
    'pipeline creation failed (adapter shader model below 6.6)',
    'pipeline creation failed (adapter wave capability query failed)',
    'root buffer UAV shape is not bound for a natively translated program',
    'root signature creation failed',
    'root signature exceeds 64 DWORDs',
    'the adapter has no 32-lane waves',
    'the adapter reports shader model below 6.6',
    'the compute root set is not the one the pipeline was created with',
    'the device does not take a directly indexed sampler heap',
    'the indirect argument buffer is also a bound shader resource',
    'the list type has no Dispatch',
    'the sampler heap could not be created',
    'the sampler heap has no readable entries',
    'the sampler heap is smaller than the program reads',
    'translated indirect Dispatch requires fixed-table raw buffers',
})
RE_COMPUTE_DISPATCH_REFUSED = re.compile(
    r"x2w-draw compute [0-9a-fA-F]{16} Dispatch\([^)]*\) refused: (.+)$"
)
COMPUTE_TOTAL_NAMES = ("translated", "refused", "no translation", "not modelled", "builder gate refused")
RE_COMPUTE_TOTALS = re.compile(
    r"x2w-render compute dispatches: translated (\d{1,19}), refused (\d{1,19}), "
    r"no translation (\d{1,19}), not modelled (\d{1,19}), builder gate refused (\d{1,19})"
    # The runtime appends placed-input counters after the fifth number. Older logs omit them.
    r"(?:; placed inputs from a GPU copy \d{1,19}, from a title snapshot \d{1,19} \(\d{1,19} KiB\))?"
)
DSTORAGE_FAIL_OUTCOMES = {
    "bcpack failed",
    "destination capacity exceeded",
    "insufficient page grants",
    "missing page grant token",
    "missing page tokens",
    "page destination write failed",
    "read failed",
    "zlib failed",
}
TRAP_TAGS = {"x2w-trap", "x2w-noop", "x2w-continue", "x2w-fail"}
INDIRECT_PREFIX = "x2w-render indirect: "
# Ordered fields emitted by the slot-61 census in d3d12_xs_device.cpp.
INDIRECT_OUTCOMES = (
    "forwarded", "refused graphics-pipeline", "compute-pipeline", "placeholder-signature", "other",
)
INDIRECT_KINDS = ("other", "dispatch", "draw", "drawindexed", "dispatchmesh")
RE_INDIRECT_COUNT = re.compile(r"[0-9]{1,19}\Z")
# Fixed codes passed to note_draw_refusal() in src/startup_stubs/d3d12_draw.inl. Only an exact
# match is copied; a malformed or future code is grouped as "other (text omitted)".
DIRECT_DRAW_REASONS = frozenset({
    "d16_view_not_ready",
    "fixed_vertex_stream_refused",
    "formatted_buffer_not_ready",
    "manifest_absent",
    "manifest_refused",
    "native_graphics_refused",
    "no_pipeline_bound",
    "no_recording_list",
    "no_target_translation",
    "physical_table_root_refused",
    "physical_table_view_refused",
    "pipeline_not_decoded",
    "pipeline_state_unavailable",
    "raw_uav_shape_unsupported",
    "render_targets_not_bound",
    "resource_binding_refused",
    "sampler_heap_unavailable",
    "topology_not_translated",
})
RE_DIRECT_DRAW_SUMMARY = re.compile(
    r"x2w-d3d12 direct-draw refusals: total ([0-9]{1,20}); distinct keys ([0-9]{1,10}), "
    r"distinct pairs ([0-9]{1,10}) \(overflow calls ([0-9]{1,20})\)\Z"
)
RE_DIRECT_DRAW_PAIR = re.compile(
    r"x2w-d3d12 direct-draw refusal [0-9]{1,4}: key=([0-9a-fA-F]{16}) "
    r"reason=([a-z0-9_]{1,63}) calls=([0-9]{1,20})(?: first_seen_frame=(-?[0-9]{1,19}))?\Z"
)
RE_DIRECT_DRAW_KEY = re.compile(
    r"x2w-d3d12 direct-draw key-total [0-9]{1,4}: key=([0-9a-fA-F]{16}) calls=([0-9]{1,20})\Z"
)
RE_DIRECT_DRAW_OVERFLOW = re.compile(
    r"x2w-d3d12 direct-draw key-overflow: keys ([0-9]{1,10}) calls ([0-9]{1,20}) "
    r"unstored-calls ([0-9]{1,20})\Z"
)
RE_DIRECT_DRAW_UNKEYED = re.compile(
    r"x2w-d3d12 direct-draw no-pipeline-key: calls ([0-9]{1,20})\Z"
)
# The cumulative render heartbeat. Additional fields may follow this prefix, so only the two
# draw fields used by the paired report are matched.
RE_RENDER_TOTALS = re.compile(
    r"x2w-render totals: .*?\btranslated draws (?P<translated>[0-9]{1,19}) "
    r"\(not drawn (?P<not_drawn>[0-9]{1,19})\)"
)
# Per-pipeline ExecuteIndirect refusals (indirect_pipeline_refusal_census in d3d12_xs_device.cpp).
RE_PIPELINE_REFUSAL = re.compile(
    r"x2w-d3d12 indirect-pipeline refusal [0-9]{1,4}: key=([0-9a-fA-F]{16}) "
    r"reason=(graphics|compute|placeholder)/([a-z0-9_]{1,63}) calls=([0-9]{1,20})\Z"
)
RE_PIPELINE_KEY = re.compile(
    r"x2w-d3d12 indirect-pipeline key-total [0-9]{1,4}: key=([0-9a-fA-F]{16}) calls=([0-9]{1,20})\Z"
)
RE_PIPELINE_OVERFLOW = re.compile(
    r"x2w-d3d12 indirect-pipeline key-overflow: keys ([0-9]{1,10}) calls ([0-9]{1,20}) "
    r"unstored-calls ([0-9]{1,20})\Z"
)
RE_PIPELINE_UNKEYED = re.compile(
    r"x2w-d3d12 indirect-pipeline no-pipeline-key: calls ([0-9]{1,20})\Z"
)
RE_PIPELINE_COUNT = re.compile(
    r"x2w-d3d12 indirect-pipeline count "
    r"(other|dispatch|draw|drawindexed|dispatchmesh) "
    r"(graphics|compute|placeholder)/([a-z0-9_]{1,63}) ([0-9]{1,20})\Z"
)
# The budget heartbeat is produced by report_budget() in d3d12_xs_device.cpp.
BUDGET_DECIMAL = r"[0-9]{1,20}"
BUDGET_SEGMENT = rf"(?:{BUDGET_DECIMAL}/{BUDGET_DECIMAL}|n/a)"
BUDGET_CATEGORY = rf"{BUDGET_DECIMAL}/{BUDGET_DECIMAL}\+{BUDGET_DECIMAL}/{BUDGET_DECIMAL}"
# Printed after upload= and before readback=. Older lines omit the whole group.
UPLOAD_CREATORS = (
    "upload_ring",
    "upload_slot27",
    "upload_slot70",
    "upload_slot148",
    "upload_linear",
    "upload_mesh86",
    "upload_other",
)
_UPLOAD_CREATOR_FIELDS = "".join(rf" {name}={BUDGET_CATEGORY}" for name in UPLOAD_CREATORS)
RE_GPU_BUDGET = re.compile(
    rf"x2w-budget local=(?:(?P<usage>{BUDGET_DECIMAL})/(?P<budget>{BUDGET_DECIMAL})|n/a)"
    rf" nonlocal={BUDGET_SEGMENT} placed={BUDGET_CATEGORY}"
    rf" texture=(?P<live>{BUDGET_DECIMAL})/{BUDGET_DECIMAL}"
    rf"\+(?P<retained>{BUDGET_DECIMAL})/(?P<objects>{BUDGET_DECIMAL})"
    + "".join(rf" {name}={BUDGET_CATEGORY}" for name in ("buffer", "upload"))
    + rf"(?:{_UPLOAD_CREATOR_FIELDS})?"
    + "".join(rf" {name}={BUDGET_CATEGORY}" for name in ("readback", "heap"))
    + rf" unmeasured={BUDGET_DECIMAL}"
    # Added with the system commit and pool counters (absent in older logs): commit=<used>/<limit> avail=<free> in MiB.
    + rf"(?: commit=(?:{BUDGET_DECIMAL}/{BUDGET_DECIMAL}|n/a) avail=(?:{BUDGET_DECIMAL}|n/a)"
    + rf" sections=(?:{BUDGET_DECIMAL}|n/a) slabs=(?:{BUDGET_DECIMAL}|n/a) slots=(?:{BUDGET_DECIMAL}/{BUDGET_DECIMAL}|n/a)"
    + rf" job_peak=(?:{BUDGET_DECIMAL}|n/a) job_limit=(?:{BUDGET_DECIMAL}|none|n/a))?"
)


def upload_columns_balanced(line: str) -> bool | None:
    """None when `line` is a budget heartbeat with no creator columns.

    True when every creator column is present and each of its four counts adds up to `upload`.
    False when the line is not a complete heartbeat, a creator column is missing, or the sums differ.
    """
    if not RE_GPU_BUDGET.fullmatch(line):
        return False
    if " upload_ring=" not in line:
        return None

    def component(name: str) -> tuple[int, int, int, int] | None:
        found = re.search(rf"(?:^| ){name}=([0-9]+)/([0-9]+)\+([0-9]+)/([0-9]+)(?: |$)", line)
        if not found:
            return None
        return tuple(int(part) for part in found.groups())

    total = component("upload")
    if total is None:
        return False
    sums = [0, 0, 0, 0]
    for name in UPLOAD_CREATORS:
        part = component(name)
        if part is None:
            return False
        for index, value in enumerate(part):
            sums[index] += value
    return tuple(sums) == total


OTHER = "other (text omitted)"
RE_DEC = re.compile(r"[0-9]{1,10}\Z")
RE_HEX = re.compile(r"0x[0-9a-fA-F]{1,8}\Z")
RE_SIGN_EXTENDED_HRESULT = re.compile(r"0xffffffff([89a-f][0-9a-f]{7})\Z", re.IGNORECASE)
RE_SLOT = re.compile(r"(?:[A-Za-z0-9_]+!)?(?:([A-Za-z0-9_]+)::)?slot(\d{1,4})\b")
RE_OPENFILE_FAIL = re.compile(r"fail(?: \(err (\d{1,10})\))?\Z")
MNEMONIC_FAMILY = r"(v|s|ds|buffer|tbuffer|image|flat|global|scratch|exp|lds)_[a-z0-9_]{1,40}"
SHADER_REASONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"native compute \+0x[0-9a-fA-F]+: unsupported instruction " + MNEMONIC_FAMILY + r"\b"),
     r"\1_* instruction"),
    (re.compile(r"(?:native compute \+0x[0-9a-fA-F]+: unsupported opcode\b|"
                r"unknown gfx1013 opcode [0-9]+ at byte [0-9]+\Z)"), "unsupported opcode"),
    (re.compile(r"internal: "), "internal translator error"),
    (re.compile(r"native compute \+0x[0-9a-fA-F]+: unsupported pixel entry VGPR\b"), "unsupported pixel entry VGPR"),
    (re.compile(r"native compute \+0x[0-9a-fA-F]+: unproven resource descriptor\b"), "unproven resource descriptor"),
    (re.compile(r"native compute \+0x[0-9a-fA-F]+: unbound numeric SGPR\b"), "unbound numeric SGPR"),
    (re.compile(r"(?:unknown gfx1013 instruction format|truncated or misaligned gfx1013 instruction|"
                r"reserved FLAT segment) at byte \d+\Z"), "undecodable word"),
    # The fixed reasons of format_compute_runtime_manifest (src/direct_compute_cache.cpp); kind names are enum names.
    (re.compile(r"unsupported startup runtime manifest bindings: ("
                r"(?:SRV|UAV) kind [a-z0-9_]{1,32}(?: [a-z0-9-]{1,20})?(?: array)?|"
                r"(?:SRV|UAV) registers not contiguous|group size has a zero dimension|"
                r"root constants above root parameter 15|view above root parameter 15|"
                r"more than (?:8 root constants in one root parameter|32 user data words|32 SRVs|(?:8|16) UAVs)|"
                r"resource heap view|sampler heap|comparison sampler|"
                r"stride words from a view that is not one raw vector SRV)\Z"), r"runtime manifest: \1"),
    (re.compile(r"graphics request key mismatch\b"), "graphics request key mismatch"),
    (re.compile(r"compute request key mismatch\b"), "compute request key mismatch"),
    (re.compile(r"stale pixel input description\b"), "stale pixel input description"),
    (re.compile(r"pixel input description names another pipeline\Z"), "pixel input description names another pipeline"),
    (re.compile(r"contradictory pixel input enable/address masks\Z"), "contradictory pixel input enable/address masks"),
    (re.compile(r"pixel input (?:enable|address) mask missing\b"), "invalid pixel input description"),
    (re.compile(r"invalid pixel input description\Z"), "invalid pixel input description"),
    (re.compile(r"(image_load_mip) (tfe|a16)\Z"), r"\1 \2"),
    (re.compile(r"buffer_load_format_(?:x|xy|xyz|xyzw) requires descriptor FORMAT and DST_SEL\Z"),
     "buffer_* instruction"),
    (re.compile(r"SDWA UNUSED_SEXT\Z"), "SDWA UNUSED_SEXT"),
    (re.compile(r"SDWA dst_unused\b"), "SDWA dst_unused"),
    (re.compile(r"undecodable word\b"), "undecodable word"),
    (re.compile(r"numeric use of s\d+ holding\b"), "numeric use of scalar register"),
    (re.compile(r"operand\b"), "unsupported operand"),
    (re.compile(r"modifier\b"), "unsupported modifier"),
    (re.compile(r"descriptor operand\b"), "descriptor operand"),
    (re.compile(r"sampler operand\b"), "sampler operand"),
    (re.compile(r"mask from descriptor data\Z"), "mask from descriptor data"),
    (re.compile(r"s_load\b"), "s_load form"),
    # Mnemonics are free text, so only the instruction family prefix is reported.
    (re.compile(MNEMONIC_FAMILY + r" SDWA\b"), r"\1_* SDWA form"),
    (re.compile(MNEMONIC_FAMILY + r" with\b"), r"\1_* with modifier"),
    (re.compile(MNEMONIC_FAMILY + r"\Z"), r"\1_* instruction"),
]


# Run end-point: how far a run got and how it ended. Only decimal counts, the fixed failure-cause names of the
# DirectStorage heartbeat and the 32-bit exception code with its chance are copied; the rest of those lines (module
# names, paths, addresses, exception parameters) is dropped.
FAILURE_CAUSES = (
    "read-at-or-past-eof",
    "read-crossing-eof",
    "read-other",
    "destination-capacity",
    "destination-not-writable",
    "zlib",
    "bcpack",
    "other",
)
# Omit common debugger events from the observed exception list unless they are second-chance.
FILTERED_FIRST_CHANCE = {"0x80000003", "0x80000004", "0x406d1388", "0x40010006"}
RE_HEARTBEAT_SECOND = re.compile(r"x2w-dstorage heartbeat (\d{1,10}) s:")
RE_COMMIT_PEAK = re.compile(r"x2w-dstorage heartbeat \d{1,10} s: .*?\bcommit peak=(\d{1,10}) MiB\b")
RE_FAILURE_CAUSES = re.compile(r"x2w-dstorage heartbeat (\d{1,10}) s: failed requests by cause ((?:[a-z-]+=\d{1,10}(?:\s+|$))+)")
RE_CAUSE_COUNT = re.compile(r"([a-z-]+)=(\d{1,10})")
# debug_launch.py events.txt: "<seconds> exception <code> <name> at <where> first|second-chance params=[...]".
RE_EXCEPTION = re.compile(r"^\s*\d+\.\d+\s+exception\s+(0x[0-9a-fA-F]{8})\b.*?\b(first|second)-chance\b")
RE_DEBUGGER_STOP = re.compile(r"^debugger stop (0x[0-9a-fA-F]{8}) (first|second)-chance$")
RE_STOP_SUMMARY = re.compile(
    r"^stopped at [^(]+\((0x[0-9a-fA-F]{8})\) at .+ after \d+\.\d+ s \((first|second) chance\) params=\["
)


def _keep_peak(old: int | None, new: int) -> int:
    return new if old is None else max(old, new)


def _is_later_sample(old_second: int | None, new_second: int) -> bool:
    return old_second is None or new_second >= old_second


@dataclass
class RunEndpoint:
    """Where a run got to, built only from allowlisted values."""

    peak_commit_mib: int | None = None
    last_heartbeat_s: int | None = None
    failure_second: int | None = None
    failure_counts: dict[str, int] = field(default_factory=dict)
    first_exception: tuple[str, str] | None = None
    last_exception: tuple[str, str] | None = None
    exception_events: int = 0
    confirmed_stop: tuple[str, str] | None = None

    def observe(self, line: str) -> None:
        m = RE_HEARTBEAT_SECOND.search(line)
        if m:
            second = int(m.group(1))
            if self.last_heartbeat_s is None or second > self.last_heartbeat_s:
                self.last_heartbeat_s = second
            peak = RE_COMMIT_PEAK.search(line)
            if peak:
                self.peak_commit_mib = _keep_peak(self.peak_commit_mib, int(peak.group(1)))
            causes = RE_FAILURE_CAUSES.search(line)
            if causes and _is_later_sample(self.failure_second, int(causes.group(1))):
                self.failure_second = int(causes.group(1))
                self.failure_counts = {
                    name: int(count) for name, count in RE_CAUSE_COUNT.findall(causes.group(2)) if name in FAILURE_CAUSES
                }
            return
        m = RE_DEBUGGER_STOP.match(line) or RE_STOP_SUMMARY.match(line)
        if m:
            self.confirmed_stop = (m.group(1).lower(), m.group(2))
            return
        m = RE_EXCEPTION.match(line)
        if m and (m.group(2) == "second" or m.group(1).lower() not in FILTERED_FIRST_CHANCE):
            exception = (m.group(1).lower(), m.group(2))
            self.exception_events += 1
            if self.first_exception is None:
                self.first_exception = exception
            self.last_exception = exception


def _dec(text: str | None) -> str:
    return text if text is not None and RE_DEC.match(text) else "?"


def _hexcode(text: str | None) -> str:
    return text.lower() if text is not None and RE_HEX.match(text) else "?"


def classify_shader_reason(line: str) -> str:
    """Map a .fail first line to a known category token; never copies unknown text."""
    for pattern, label in SHADER_REASONS:
        m = pattern.match(line)
        if m:
            return m.expand(label)
    return OTHER


# Log line patterns matching src/startup_stubs/*.
RE_SLOT70 = re.compile(
    r'x2w-d3d12\s+Device::slot70\b.*?\breason=(\S+)\s+res\{([^}]*)\}\s+view\{([^}]*)\}'
)
RE_KV = re.compile(r'(\w+)=([^\s}]+)')

RE_TRAP_TAG = re.compile(r'^(x2w-(?:trap|noop|continue|fail))\s+(\S+)')
RE_D3D12_PIPELINE_TRAP = re.compile(
    r'x2w-d3d12\s+Device::slot([0-9]{1,4})\((Create(?:Graphics|Compute)PipelineState)\)'
)
RE_D3D12_IID_PASS = re.compile(r'x2w-d3d12\s+Device::slot([0-9]{1,4})\s+passes an IID:')
RE_D3D12_VIEW_SKIPPED = re.compile(r'x2w-d3d12\s+Device::slot(\d+)\s+view skipped:\s+(.+)$')
RE_D3D12_FORWARDED_RESULT = re.compile(r'::slot\d+\(.*\)\s*->\s*(0x[0-9a-fA-F]+)\s*$')
# Device::slot133 (console CreatePlacedResource at a title address) logs every handled call as
# "... -> 0x<hresult> aliased|not aliased [gpuva=0x...]", so the line does not end at the HRESULT.
RE_D3D12_SLOT133 = re.compile(
    r'x2w-d3d12\s+Device::slot133\(CreatePlacedResourceX\?\)\s.*?->\s*(0x[0-9a-fA-F]+)\s+(not aliased|aliased)\b'
)
RE_D3D12_SLOT133_UNCOMMITTED = re.compile(r'x2w-d3d12\s+Device::slot133\(CreatePlacedResourceX\?\)\s+address=\S+\s+not committed\b')
SLOT133_OUTCOMES = ("aliased", "not_aliased", "failed")
RE_D3D12_SLOT_CALL = re.compile(r'x2w-d3d12\s+([A-Za-z0-9_]+::slot\d+)\b')
RE_D3D12_REMOVED = re.compile(
    r'x2w-d3d12\s+DEVICE REMOVED,\s+reason\s+(0x[0-9a-fA-F]+),\s+first noticed after\s+(.+)$'
)
RE_D3D12_DEBUG = re.compile(r'x2w-d3d12-debug\s+\[([^\]]+)\]\s+sev=(\d+)\s+id=(\d+)\s+(.+)$')

RE_DSTORAGE_OUTCOME = re.compile(r'x2w-dstorage\s+options=0x[0-9a-fA-F]+.*?->\s+(.+)$')
RE_DSTORAGE_ENTRY_FAIL = re.compile(
    r'x2w-dstorage\s+entry type\s+\d+\s+failed:\s+(.+?)(?:\s+\(options=0x[0-9a-fA-F]+\))?$'
)
RE_DSTORAGE_ZLIB_FAIL = re.compile(r'x2w-dstorage\s+zlib failure:\s+(.+)$')
RE_DSTORAGE_OPENFILE_FAIL = re.compile(r'x2w-dstorage\s+Factory::OpenFile\s+.*?->\s+(fail\b.*)$')
RE_DSTORAGE_HRESULT = re.compile(
    r'x2w-dstorage\s+StatusArray::GetHResult\s+index=\d+\s+->\s+(0x[0-9a-fA-F]+)'
)
RE_DSTORAGE_SIGNAL = re.compile(
    r'x2w-dstorage\s+Queue::EnqueueSignal\s+.*?->\s+(0x[0-9a-fA-F]+)'
)

RE_RUNTIME_CALL = re.compile(
    r'x2w-(?:runtime|api)\s+[0-9a-fA-F]+::slot([0-9]{1,4})(?:\([^)]*\))?\s+->\s+(0x[0-9a-fA-F]+)'
)
RE_RUNTIME_STORAGE = re.compile(
    r'x2w-runtime\s+persistent local storage:\s+local object instead of\s+(0x[0-9a-fA-F]+)'
)
RE_RUNTIME_GAMESAVE = re.compile(
    r'x2w-runtime\s+game save:\s+update refused\s+\(status\s+(-?\d+)\)'
)


def _slot_label(m: re.Match[str] | None) -> str:
    if m is None:
        return OTHER
    return f"{'Device' if m.group(1) == 'Device' else 'other'}::slot{m.group(2)}"


def _md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _parse_kv_block(block: str) -> dict[str, str]:
    if block.strip() == "unreadable":
        return {"_unreadable": "1"}
    return dict(RE_KV.findall(block))


def _is_failed_hresult(hex_text: str) -> tuple[bool, str]:
    extended = RE_SIGN_EXTENDED_HRESULT.fullmatch(hex_text)
    if extended:
        val = int(extended.group(1), 16)
    elif RE_HEX.fullmatch(hex_text):
        val = int(hex_text, 16)
    else:
        return False, "?"
    return (val & 0x80000000) != 0, f"0x{val:08x}"


def iter_log_files(log_target: Path) -> list[Path]:
    """Return sorted log files under log_target (or [log_target] if it is a file)."""
    if not log_target.exists():
        return []
    if log_target.is_file():
        return [log_target]
    if not log_target.is_dir():
        return []
    files = [
        p
        for p in log_target.rglob("*")
        if p.is_file() and p.suffix.lower() in LOG_EXTENSIONS
    ]
    files.sort()
    return files


def parse_indirect_snapshot(payload: str) -> dict[tuple[str, str], int] | None:
    groups = payload.split("; ")
    if len(groups) != len(INDIRECT_OUTCOMES):
        return None
    snapshot: dict[tuple[str, str], int] = {}
    for expected, group in zip(INDIRECT_OUTCOMES, groups):
        outcome, _, counts = group.partition(": ")
        if outcome != expected:
            return None
        if counts == "0":
            continue
        fields = counts.split()
        if not fields or len(fields) % 2:
            return None
        for kind, count in zip(fields[::2], fields[1::2]):
            key = (outcome, kind)
            if kind not in INDIRECT_KINDS or key in snapshot or not RE_INDIRECT_COUNT.fullmatch(count):
                return None
            snapshot[key] = int(count)
    return snapshot


@dataclass(frozen=True)
class GpuBudgetSample:
    local: tuple[int, int] | None
    live_texture_bytes: int
    retained_texture_bytes: int
    retained_textures: int


@dataclass
class GpuBudgetSummary:
    samples: int = 0
    known_local_budget: int = 0
    above_local_budget: int = 0
    local_peak: GpuBudgetSample | None = None
    texture_peak: GpuBudgetSample | None = None

    def observe(self, match: re.Match[str]) -> None:
        local = (int(match["usage"]), int(match["budget"])) if match["usage"] is not None else None
        sample = GpuBudgetSample(local, int(match["live"]), int(match["retained"]), int(match["objects"]))
        self.samples += 1
        if self.texture_peak is None or sample.retained_texture_bytes > self.texture_peak.retained_texture_bytes:
            self.texture_peak = sample
        if local is None or local[1] == 0:
            return
        usage, budget = local
        self.known_local_budget += 1
        self.above_local_budget += usage > budget
        peak = self.local_peak.local if self.local_peak else None
        if peak is None or usage * peak[1] > peak[0] * budget:
            self.local_peak = sample


def summarize_lines(lines: Iterable[str]) -> dict[str, Any]:
    """Aggregate startup telemetry counters from an iterable of log lines."""
    slot70_refusals: Counter[tuple[str, str, str, str, str, str, str]] = Counter()
    d3d12_unhandled: Counter[str] = Counter()
    slot133_outcomes: Counter[str] = Counter()
    indirect_peaks: Counter[tuple[str, str]] | None = None
    direct_draw_summary: tuple[int, int, int, int] | None = None
    direct_draw_pairs: dict[tuple[str, str], tuple[int, int | None]] = {}
    direct_draw_keys: dict[str, int] = {}
    direct_draw_overflow: tuple[int, int, int] | None = None
    direct_draw_unkeyed = 0
    render_totals: dict[str, int] | None = None
    pipeline_pairs: dict[tuple[str, str, str], int] = {}
    pipeline_keys: dict[str, int] = {}
    pipeline_overflow: tuple[int, int, int] | None = None
    pipeline_unkeyed = 0
    pipeline_counts: dict[tuple[str, str, str], int] = {}
    gpu_budget = GpuBudgetSummary()
    d3d12_debug: Counter[tuple[str, str]] = Counter()
    compute_refusals: Counter[str] = Counter()
    compute_totals: dict[str, int] | None = None
    dstorage_failures: Counter[str] = Counter()
    dstorage_hresults: Counter[str] = Counter()
    runtime_failures: Counter[tuple[str, str]] = Counter()
    endpoint = RunEndpoint()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        endpoint.observe(line)  # reads only; the line is still classified below

        budget_match = RE_GPU_BUDGET.fullmatch(line)
        if budget_match:
            gpu_budget.observe(budget_match)
            continue

        if line.startswith(INDIRECT_PREFIX):
            snapshot = parse_indirect_snapshot(line.removeprefix(INDIRECT_PREFIX))
            if snapshot is not None:
                if indirect_peaks is None:
                    indirect_peaks = Counter()
                # The runtime emits cumulative snapshots. Counter union takes each bucket's maximum.
                indirect_peaks |= Counter(snapshot)
            continue

        totals_match = RE_RENDER_TOTALS.search(line)
        if totals_match:
            snapshot = {name: int(value) for name, value in totals_match.groupdict().items()}
            if render_totals is None or snapshot["translated"] >= render_totals["translated"]:
                render_totals = snapshot
            continue

        # Compute Dispatch refusals and cumulative totals. The runtime emits cumulative snapshots;
        # keep each bucket's maximum, as for ExecuteIndirect. Keys, addresses and descriptors stay local.
        m = RE_COMPUTE_DISPATCH_REFUSED.search(line)
        if m:
            reason = m.group(1).strip()
            compute_refusals[reason if reason in COMPUTE_DISPATCH_REASONS else OTHER] += 1
            continue
        m = RE_COMPUTE_TOTALS.search(line)
        if m:
            snapshot = dict(zip(COMPUTE_TOTAL_NAMES, (int(value) for value in m.groups())))
            if compute_totals is None:
                compute_totals = snapshot
            else:
                compute_totals = {name: max(compute_totals[name], value) for name, value in snapshot.items()}
            continue

        # 1. slot70 memory SRV refusals
        m = RE_SLOT70.search(line)
        if m:
            reason, res_raw, view_raw = m.group(1), m.group(2), m.group(3)
            if reason not in SLOT70_REASONS:
                reason = OTHER
            res = _parse_kv_block(res_raw)
            view = _parse_kv_block(view_raw)
            if "_unreadable" in res:
                dim = fmt = layout = flags = "unreadable"
            else:
                dim = _dec(res.get("dim"))
                fmt = _dec(res.get("fmt"))
                layout = _hexcode(res.get("layout"))
                flags = _hexcode(res.get("flags"))
            if "_unreadable" in view:
                view_dim = view_fmt = "unreadable"
            else:
                view_dim = _dec(view.get("dim"))
                view_fmt = _dec(view.get("fmt"))
            slot70_refusals[(reason, dim, fmt, view_dim, view_fmt, layout, flags)] += 1
            continue

        # 2. x2w-trap / x2w-noop / x2w-continue / x2w-fail
        m = RE_TRAP_TAG.match(line)
        if m:
            tag = m.group(1) if m.group(1) in TRAP_TAGS else OTHER
            sm = RE_SLOT.search(m.group(2))
            d3d12_unhandled[f"{tag} {_slot_label(sm)}"] += 1
            continue

        # 3. x2w-d3d12-debug
        m = RE_D3D12_DEBUG.search(line)
        if m:
            d3d12_debug[(_dec(m.group(2)), _dec(m.group(3)))] += 1  # message text is never copied
            continue

        # 4. x2w-d3d12 unhandled/trapped/skipped slots & device removed
        if "x2w-d3d12" in line:
            direct_summary = RE_DIRECT_DRAW_SUMMARY.fullmatch(line)
            if direct_summary:
                snapshot = tuple(int(value) for value in direct_summary.groups())
                if direct_draw_summary is None or snapshot[0] >= direct_draw_summary[0]:
                    direct_draw_summary = snapshot
                continue
            direct_pair = RE_DIRECT_DRAW_PAIR.fullmatch(line)
            if direct_pair:
                key, reason = direct_pair.group(1), direct_pair.group(2)
                if reason not in DIRECT_DRAW_REASONS:
                    reason = OTHER
                calls = int(direct_pair.group(3))
                first_frame = int(direct_pair.group(4)) if direct_pair.group(4) is not None else None
                pair = (reason, key)
                previous = direct_draw_pairs.get(pair)
                if previous is None or calls > previous[0]:
                    direct_draw_pairs[pair] = (calls, first_frame)
                elif first_frame is not None and (previous[1] is None or first_frame < previous[1]):
                    direct_draw_pairs[pair] = (previous[0], first_frame)
                continue
            direct_key = RE_DIRECT_DRAW_KEY.fullmatch(line)
            if direct_key:
                key, calls = direct_key.group(1), int(direct_key.group(2))
                direct_draw_keys[key] = max(direct_draw_keys.get(key, 0), calls)
                continue
            direct_overflow = RE_DIRECT_DRAW_OVERFLOW.fullmatch(line)
            if direct_overflow:
                snapshot = tuple(int(value) for value in direct_overflow.groups())
                if direct_draw_overflow is None or snapshot[1] >= direct_draw_overflow[1]:
                    direct_draw_overflow = snapshot
                continue
            direct_unkeyed = RE_DIRECT_DRAW_UNKEYED.fullmatch(line)
            if direct_unkeyed:
                direct_draw_unkeyed = max(direct_draw_unkeyed, int(direct_unkeyed.group(1)))
                continue
            refusal = RE_PIPELINE_REFUSAL.fullmatch(line)
            if refusal:
                bucket, reason, key, calls = refusal.group(2), refusal.group(3), refusal.group(1), int(refusal.group(4))
                pair = (bucket, reason, key)
                pipeline_pairs[pair] = max(pipeline_pairs.get(pair, 0), calls)
                continue
            key_total = RE_PIPELINE_KEY.fullmatch(line)
            if key_total:
                key, calls = key_total.group(1), int(key_total.group(2))
                pipeline_keys[key] = max(pipeline_keys.get(key, 0), calls)
                continue
            overflow = RE_PIPELINE_OVERFLOW.fullmatch(line)
            if overflow:
                pipeline_overflow = (int(overflow.group(1)), int(overflow.group(2)), int(overflow.group(3)))
                continue
            unkeyed = RE_PIPELINE_UNKEYED.fullmatch(line)
            if unkeyed:
                pipeline_unkeyed = max(pipeline_unkeyed, int(unkeyed.group(1)))
                continue
            counted = RE_PIPELINE_COUNT.fullmatch(line)
            if counted:
                cell = (counted.group(1), counted.group(2), counted.group(3))
                calls = int(counted.group(4))
                pipeline_counts[cell] = max(pipeline_counts.get(cell, 0), calls)
                continue
            m = RE_D3D12_REMOVED.search(line)
            if m:
                d3d12_unhandled[f"DEVICE REMOVED {_hexcode(m.group(1))}"] += 1
                continue
            m = RE_D3D12_PIPELINE_TRAP.search(line)
            if m:
                d3d12_unhandled[f"Device::slot{m.group(1)}({m.group(2)})"] += 1
                continue
            m = RE_D3D12_IID_PASS.search(line)
            if m:
                d3d12_unhandled[f"Device::slot{m.group(1)} (passes IID)"] += 1
                continue
            m = RE_D3D12_VIEW_SKIPPED.search(line)
            if m:
                d3d12_unhandled[f"Device::slot{_dec(m.group(1))} view skipped"] += 1
                continue
            m = RE_D3D12_SLOT133.search(line)
            if m:
                _, norm_hr = _is_failed_hresult(m.group(1))
                if norm_hr == "0x00000000":
                    slot133_outcomes[m.group(2).replace(" ", "_")] += 1
                    continue  # a handled placement; only an HRESULT other than 0 is a finding
                slot133_outcomes["failed"] += 1  # and falls through to the unhandled count below
            elif RE_D3D12_SLOT133_UNCOMMITTED.search(line):
                slot133_outcomes["failed"] += 1  # E_INVALIDARG for an uncommitted address, no HRESULT text
            m = RE_D3D12_FORWARDED_RESULT.search(line)
            if m and not _is_failed_hresult(m.group(1))[0]:
                continue  # forward_slot()/create_slot() telemetry of a call the desktop device implemented
            m = RE_D3D12_SLOT_CALL.search(line)
            if m:
                d3d12_unhandled[_slot_label(RE_SLOT.search(m.group(1)))] += 1
                continue

        # 5. x2w-dstorage failures & status HRESULTs
        if "x2w-dstorage" in line:
            m = RE_DSTORAGE_OUTCOME.search(line)
            if m:
                outcome = m.group(1).strip()
                if outcome in DSTORAGE_FAIL_OUTCOMES:
                    dstorage_failures[outcome] += 1
                elif outcome not in DSTORAGE_OK_OUTCOMES:
                    dstorage_failures[OTHER] += 1
                continue
            m = RE_DSTORAGE_ENTRY_FAIL.search(line)
            if m:
                dstorage_failures["entry failed"] += 1
                continue
            m = RE_DSTORAGE_ZLIB_FAIL.search(line)
            if m:
                dstorage_failures["zlib failure"] += 1
                continue
            m = RE_DSTORAGE_OPENFILE_FAIL.search(line)
            if m:
                fm = RE_OPENFILE_FAIL.match(m.group(1).strip())
                dstorage_failures["OpenFile: fail" + (f" (err {fm.group(1)})" if fm and fm.group(1) else "" if fm else " (other)")] += 1
                continue
            m = RE_DSTORAGE_HRESULT.search(line)
            if m:
                _, norm_hr = _is_failed_hresult(m.group(1))
                dstorage_hresults[norm_hr] += 1
                continue
            m = RE_DSTORAGE_SIGNAL.search(line)
            if m:
                failed, norm_hr = _is_failed_hresult(m.group(1))
                if failed:
                    dstorage_hresults[norm_hr] += 1
                continue

        # 6. x2w-runtime / x2w-api failing methods / HRESULTs
        if "x2w-runtime" in line or "x2w-api" in line:
            m = RE_RUNTIME_CALL.search(line)
            if m:
                failed, norm_hr = _is_failed_hresult(m.group(2))
                if failed:
                    runtime_failures[(f"slot{m.group(1)}", norm_hr)] += 1
                continue
            m = RE_RUNTIME_STORAGE.search(line)
            if m:
                _, norm_hr = _is_failed_hresult(m.group(1))
                runtime_failures[("persistent_local_storage", norm_hr)] += 1
                continue
            m = RE_RUNTIME_GAMESAVE.search(line)
            if m:
                runtime_failures[("game_save_update", f"status {_dec(m.group(1).lstrip('-')) if m.group(1).lstrip('-').isdigit() else '?'}")] += 1
                continue

    return {
        "slot70_refusals": slot70_refusals,
        "d3d12_unhandled": d3d12_unhandled,
        "slot133_outcomes": slot133_outcomes,
        "indirect_peaks": indirect_peaks,
        "direct_draw_summary": direct_draw_summary,
        "direct_draw_pairs": direct_draw_pairs,
        "direct_draw_keys": direct_draw_keys,
        "direct_draw_overflow": direct_draw_overflow,
        "direct_draw_unkeyed": direct_draw_unkeyed,
        "render_totals": render_totals,
        "pipeline_pairs": pipeline_pairs,
        "pipeline_keys": pipeline_keys,
        "pipeline_overflow": pipeline_overflow,
        "pipeline_unkeyed": pipeline_unkeyed,
        "pipeline_counts": pipeline_counts,
        "gpu_budget": gpu_budget,
        "d3d12_debug": d3d12_debug,
        "compute_refusals": compute_refusals,
        "compute_totals": compute_totals,
        "dstorage_failures": dstorage_failures,
        "dstorage_hresults": dstorage_hresults,
        "runtime_failures": runtime_failures,
        "endpoint": endpoint,
    }


def summarize_shader_cache(cache_dir: Path | None) -> Counter[str]:
    """Count .fail Unsupported(...) / fxc reasons in X2W_SHADER_CACHE."""
    reasons: Counter[str] = Counter()
    if cache_dir is None or not cache_dir.is_dir():
        return reasons
    for fail_path in sorted(cache_dir.glob("*.fail")):
        try:
            text = fail_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        first_line = ""
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                first_line = stripped
                break
        if not first_line:
            first_line = "(empty .fail)"
        reason = "(empty .fail)" if first_line == "(empty .fail)" else classify_shader_reason(first_line)
        # A device slot 67 compute request (req_<key>.c67) gets its own class, so graphics counts do not move.
        if (cache_dir / ("req_" + fail_path.stem + ".c67")).is_file():
            reason = "compute: " + reason
        reasons[reason] += 1
    return reasons


def _format_table(
    headers: list[str],
    rows: list[list[object]],
    total_unique: int,
    total_events: int,
    max_items: int,
) -> list[str]:
    if not rows:
        return ["_None observed._", ""]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows[:max_items]:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    if total_unique > max_items:
        lines.append(
            f"_Showing top {max_items} of {total_unique} unique entries ({total_events} total events)._"
        )
    lines.append("")
    return lines


def _stop_text(stop: tuple[str, str] | None) -> str:
    return "not reported" if stop is None else f"`{stop[0]}` ({stop[1]}-chance)"


def format_endpoint(endpoint: RunEndpoint) -> list[str]:
    """Render the run end-point section."""
    peak = "not reported" if endpoint.peak_commit_mib is None else f"`{endpoint.peak_commit_mib}` MiB"
    beat = "not reported" if endpoint.last_heartbeat_s is None else f"`{endpoint.last_heartbeat_s}` s"
    out = [
        "### Run End-Point",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Peak commit (maximum of the `commit peak=` values) | {peak} |",
        f"| Last heartbeat | {beat} |",
        f"| Confirmed debugger stop | {_stop_text(endpoint.confirmed_stop)} |",
        f"| First observed exception | {_stop_text(endpoint.first_exception)} |",
        f"| Last observed exception | {_stop_text(endpoint.last_exception)} |",
        f"| Observed exceptions | `{endpoint.exception_events}` |",
        "",
    ]
    if endpoint.failure_second is None:
        out.extend(["_No failed-requests-by-cause heartbeat line._", ""])
        return out
    out.extend([f"Failed requests by cause at heartbeat second `{endpoint.failure_second}`:", ""])
    out.extend(["| Cause | Count |", "| --- | --- |"])
    for cause in FAILURE_CAUSES:
        count = endpoint.failure_counts.get(cause)
        out.append(f"| {cause} | {'?' if count is None else count} |")
    out.append("")
    return out


def _direct_draw_refusal_section(summary: dict[str, Any], max_items: int, shareable: bool) -> list[str]:
    """Counts from direct DrawInstanced and DrawIndexedInstanced calls that drew nothing."""
    census = summary["direct_draw_summary"]
    pairs: dict[tuple[str, str], tuple[int, int | None]] = summary["direct_draw_pairs"]
    keys: dict[str, int] = summary["direct_draw_keys"]
    overflow: tuple[int, int, int] | None = summary["direct_draw_overflow"]
    unkeyed = int(summary["direct_draw_unkeyed"])
    if not pairs and not keys and overflow is None and not unkeyed and (census is None or census[0] == 0):
        return []

    out = [
        "### Direct Draw Refusals",
        "",
        "Latest cumulative count per pipeline key and fixed cause. A repeated report does not add.",
        "",
    ]
    if census is not None:
        out.append(
            f"Census total `{census[0]}`; distinct keys `{census[1]}`, distinct pairs `{census[2]}`, "
            f"overflow calls `{census[3]}`."
        )
        out.append("")
    if shareable:
        totals: Counter[str] = Counter()
        for (reason, _key), (calls, _frame) in pairs.items():
            totals[reason] += calls
        rows = [[calls, reason] for reason, calls in totals.most_common()]
        out.extend(_format_table(["Calls", "Reason"], rows, len(rows), sum(totals.values()), max_items))
    else:
        rows = [[calls, reason, key, "n/a" if frame is None else frame]
                for (reason, key), (calls, frame) in pairs.items()]
        rows.sort(key=lambda row: (-int(row[0]), str(row[1]), str(row[2])))
        out.extend(_format_table(
            ["Calls", "Reason", "Key", "First frame"], rows, len(rows),
            sum(int(row[0]) for row in rows), max_items,
        ))
        if keys:
            out.extend([
                "#### Direct Draw Refusal Keys",
                "",
                "Top pipeline keys by refused direct calls. Keys outside that set are the overflow line.",
                "",
            ])
            key_rows = [[calls, key] for key, calls in keys.items()]
            key_rows.sort(key=lambda row: (-int(row[0]), str(row[1])))
            out.extend(_format_table(["Calls", "Key"], key_rows, len(key_rows), sum(keys.values()), max_items))
    if overflow is not None:
        out.extend([
            f"Key overflow: `{overflow[0]}` keys, `{overflow[1]}` calls, `{overflow[2]}` unstored calls.",
            "",
        ])
    if unkeyed:
        out.extend([f"No pipeline key: `{unkeyed}` calls.", ""])
    return out


def _reason_totals(pairs: dict[tuple[str, str], tuple[int, int | None]]) -> Counter[str]:
    totals: Counter[str] = Counter()
    for (reason, _key), (calls, _frame) in pairs.items():
        totals[reason] += calls
    return totals


def _path_metric_values(summary: dict[str, Any]) -> dict[str, int | None]:
    direct = summary["direct_draw_summary"]
    indirect: Counter[tuple[str, str]] | None = summary["indirect_peaks"]
    compute: dict[str, int] | None = summary["compute_totals"]
    render: dict[str, int] | None = summary["render_totals"]

    def indirect_calls(outcome: str, *kinds: str) -> int | None:
        if indirect is None:
            return None
        selected_kinds = kinds or INDIRECT_KINDS
        return sum(indirect[outcome, kind] for kind in selected_kinds)

    return {
        "Direct draws not drawn": None if direct is None else direct[0],
        "Translated draw calls (direct + indirect)": None if render is None else render["translated"],
        "Draw calls not drawn (direct + indirect)": None if render is None else render["not_drawn"],
        "ExecuteIndirect forwarded draw": indirect_calls("forwarded", "draw"),
        "ExecuteIndirect forwarded drawindexed": indirect_calls("forwarded", "drawindexed"),
        "ExecuteIndirect placeholder-signature": indirect_calls("placeholder-signature"),
        "ExecuteIndirect compute-pipeline refusal": indirect_calls("compute-pipeline"),
        "Compute dispatches translated": None if compute is None else compute["translated"],
        "Compute dispatches refused": None if compute is None else compute["refused"],
    }


def format_path_comparison(run_a: dict[str, Any], run_b: dict[str, Any], max_items: int) -> str:
    """Render behavior-neutral A/B counters for draw and compute path attribution."""
    metrics_a = _path_metric_values(run_a)
    metrics_b = _path_metric_values(run_b)
    out = [
        "## Paired Path Comparison",
        "",
        "Cumulative maxima from each run. Delta is B minus A; `n/a` means the run did not report the counter.",
        "",
        "| Measure | Run A | Run B | Delta (B-A) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for measure in metrics_a:
        a, b = metrics_a[measure], metrics_b[measure]
        delta = b - a if a is not None and b is not None else None
        out.append(f"| {measure} | {'n/a' if a is None else a} | {'n/a' if b is None else b} | "
                   f"{'n/a' if delta is None else delta} |")
    out.append("")

    direct_a = _reason_totals(run_a["direct_draw_pairs"])
    direct_b = _reason_totals(run_b["direct_draw_pairs"])
    if direct_a or direct_b:
        out.extend([
            "### Direct Draw Causes",
            "",
            "Calls are summed across pipeline keys and keep every fixed reason.",
            "",
            "| Reason | Run A | Run B | Delta (B-A) |",
            "| --- | ---: | ---: | ---: |",
        ])
        rows = [(reason, direct_a[reason], direct_b[reason]) for reason in set(direct_a) | set(direct_b)]
        rows.sort(key=lambda row: (-(row[1] + row[2]), row[0]))
        for reason, a, b in rows[:max_items]:
            out.append(f"| {reason} | {a} | {b} | {b - a} |")
        if len(rows) > max_items:
            out.extend(["", f"_{len(rows) - max_items} more reasons omitted by `--max-items`._"])
        out.append("")

    indirect_a: Counter[tuple[str, str]] | None = run_a["indirect_peaks"]
    indirect_b: Counter[tuple[str, str]] | None = run_b["indirect_peaks"]
    if indirect_a is not None or indirect_b is not None:
        out.extend([
            "### ExecuteIndirect Causes",
            "",
            "Calls by outcome and signature kind. Forwarded rows are recorded desktop work.",
            "",
            "| Outcome | Kind | Run A | Run B | Delta (B-A) |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        keys = set(indirect_a or ()) | set(indirect_b or ())
        def indirect_value(snapshot: Counter[tuple[str, str]] | None, outcome: str, kind: str) -> int | None:
            if snapshot is None:
                return None
            return snapshot[outcome, kind]

        rows = [(outcome, kind, indirect_value(indirect_a, outcome, kind), indirect_value(indirect_b, outcome, kind))
                for outcome, kind in keys]
        rows.sort(key=lambda row: (-((row[2] or 0) + (row[3] or 0)), row[0], row[1]))
        for outcome, kind, a, b in rows[:max_items]:
            delta = b - a if a is not None and b is not None else None
            out.append(f"| {outcome} | {kind} | {'n/a' if a is None else a} | {'n/a' if b is None else b} | "
                       f"{'n/a' if delta is None else delta} |")
        if len(rows) > max_items:
            out.extend(["", f"_{len(rows) - max_items} more outcome/kind rows omitted by `--max-items`._"])
        out.append("")

    out.extend([
        "The table reports path attribution, not a frame-time comparison. Both runs must start from "
        "the same pre-translated cache so neither side is filling it while the other is sampled.",
        "",
    ])
    return "\n".join(out)


def _pipeline_refusal_section(summary: dict[str, Any], max_items: int, shareable: bool) -> list[str]:
    """Per-pipeline ExecuteIndirect refusals. Shareable output keeps counts and drops keys."""
    pairs: dict[tuple[str, str, str], int] = summary["pipeline_pairs"]
    keys: dict[str, int] = summary["pipeline_keys"]
    overflow: tuple[int, int, int] | None = summary["pipeline_overflow"]
    unkeyed = int(summary["pipeline_unkeyed"])
    counts: dict[tuple[str, str, str], int] = summary["pipeline_counts"]
    if not pairs and not keys and overflow is None and not unkeyed and not counts:
        return []
    out = [
        "### `ExecuteIndirect` Refusal Causes",
        "",
        "Latest cumulative count per pipeline key and cause. A repeated report does not add.",
        "",
    ]
    if shareable:
        totals: Counter[tuple[str, str]] = Counter()
        for (bucket, reason, _key), calls in pairs.items():
            totals[(bucket, reason)] += calls
        rows = [[calls, bucket, reason] for (bucket, reason), calls in totals.most_common()]
        out.extend(_format_table(["Calls", "Bucket", "Reason"], rows, len(rows), sum(totals.values()), max_items))
    else:
        rows = [[calls, bucket, reason, key] for (bucket, reason, key), calls in pairs.items()]
        rows.sort(key=lambda row: (-int(row[0]), str(row[1]), str(row[2]), str(row[3])))
        out.extend(_format_table(
            ["Calls", "Bucket", "Reason", "Key"], rows, len(rows), sum(int(row[0]) for row in rows), max_items,
        ))
        if keys:
            out.extend(["### `ExecuteIndirect` Refusal Keys", "",
                        "Top pipeline keys by refusal calls. Keys outside that set are the overflow line.", ""])
            key_rows = [[calls, key] for key, calls in keys.items()]
            key_rows.sort(key=lambda row: (-int(row[0]), str(row[1])))
            out.extend(_format_table(["Calls", "Key"], key_rows, len(key_rows), sum(keys.values()), max_items))
    if overflow is not None:
        out.append(
            f"Key overflow: `{overflow[0]}` keys, `{overflow[1]}` calls, `{overflow[2]}` unstored calls."
        )
        out.append("")
    if unkeyed:
        out.append(f"No pipeline key: `{unkeyed}` calls.")
        out.append("")
    if counts:
        out.extend(["### `ExecuteIndirect` Refusal Counts", "",
                    "Every refused call, by signature kind. A repeated report does not add.", ""])
        count_rows = [[calls, kind, bucket, reason] for (kind, bucket, reason), calls in counts.items()]
        count_rows.sort(key=lambda row: (-int(row[0]), str(row[1]), str(row[2]), str(row[3])))
        out.extend(_format_table(
            ["Calls", "Kind", "Bucket", "Reason"], count_rows, len(count_rows),
            sum(int(row[0]) for row in count_rows), max_items,
        ))
    return out


def format_markdown(
    summary: dict[str, Any],
    shader_failures: Counter[str],
    files_scanned: int,
    shader_cache_provided: bool,
    max_items: int,
    shareable: bool = False,
) -> str:
    """Render aggregated counters as allowlisted Markdown."""
    out: list[str] = [
        "## Startup Run Triage Summary",
        "",
        f"- Log files scanned: `{files_scanned}`",
        f"- `slot70` memory SRV refusals: `{sum(summary['slot70_refusals'].values())}` "
        f"({len(summary['slot70_refusals'])} unique)",
        f"- `x2w-d3d12` / trap slot events: `{sum(summary['d3d12_unhandled'].values())}` "
        f"({len(summary['d3d12_unhandled'])} unique)",
        f"- `x2w-d3d12-debug` messages: `{sum(summary['d3d12_debug'].values())}` "
        f"({len(summary['d3d12_debug'])} unique)",
        f"- `x2w-dstorage` failures: `{sum(summary['dstorage_failures'].values())}` "
        f"({len(summary['dstorage_failures'])} unique)",
        f"- `x2w-runtime` failing calls: `{sum(summary['runtime_failures'].values())}` "
        f"({len(summary['runtime_failures'])} unique)",
    ]
    if shader_cache_provided:
        out.append(
            f"- `X2W_SHADER_CACHE` `.fail` shaders: `{sum(shader_failures.values())}` "
            f"({len(shader_failures)} unique reasons)"
        )
    direct_census = summary["direct_draw_summary"]
    if direct_census is not None and direct_census[0]:
        out.append(
            f"- Direct draws not drawn: `{direct_census[0]}` "
            f"({direct_census[1]} keys, {direct_census[2]} pairs)"
        )
    out.append("")

    # 1. slot70 refusals
    out.extend(["### `Device::slot70` Memory SRV Refusals", ""])
    s70 = summary["slot70_refusals"]
    s70_rows = [
        [count, reason, dim, fmt, vdim, vfmt, layout, flags]
        for (reason, dim, fmt, vdim, vfmt, layout, flags), count in s70.most_common()
    ]
    out.extend(
        _format_table(
            ["Count", "Reason", "Res Dim", "Res Fmt", "View Dim", "View Fmt", "Layout", "Flags"],
            s70_rows,
            len(s70),
            sum(s70.values()),
            max_items,
        )
    )

    # 2. x2w-d3d12 unhandled/stubbed calls & traps
    out.extend(["### Unhandled / Stubbed `x2w-d3d12` & Trap Calls", ""])
    d3d = summary["d3d12_unhandled"]
    d3d_rows = [[count, f"`{call}`"] for call, count in d3d.most_common()]
    out.extend(
        _format_table(
            ["Count", "Call / Slot"],
            d3d_rows,
            len(d3d),
            sum(d3d.values()),
            max_items,
        )
    )

    # 2b. Device::slot133 placed resources, by outcome
    s133 = summary["slot133_outcomes"]
    if s133:
        out.extend(["### `Device::slot133` Placed Resources", ""])
        s133_rows = [[s133[name], name] for name in SLOT133_OUTCOMES if s133[name]]
        out.extend(_format_table(["Count", "Outcome"], s133_rows, len(s133_rows), sum(s133.values()), max_items))

    indirect = summary["indirect_peaks"]
    if indirect is not None:
        out.extend([
            "### `ExecuteIndirect` Outcomes",
            "",
            "Peak sampled cumulative count per cell. Rows and columns can peak in different samples.",
            "",
        ])
        rows = [[outcome, *(indirect[outcome, kind] for kind in INDIRECT_KINDS)] for outcome in INDIRECT_OUTCOMES]
        out.extend(_format_table(["Outcome", *INDIRECT_KINDS], rows, len(rows), 0, len(rows)))

    out.extend(_direct_draw_refusal_section(summary, max_items, shareable))
    out.extend(_pipeline_refusal_section(summary, max_items, shareable))

    # 2c. Compute Dispatch refusals by allowlisted reason, plus cumulative totals.
    compute = summary["compute_refusals"]
    totals = summary["compute_totals"]
    if compute or totals is not None:
        # The C++ logs the first 16 bind refusals and the first 16 untranslated or unmodelled
        # dispatches per process, and does not log indirect dispatches. These rows count log lines,
        # not dispatch counts; the cumulative row below is the dispatch count.
        out.extend(["### Compute Dispatch Refusals (logged lines, capped per process)", ""])
        compute_rows = [[count, f"`{reason}`"] for reason, count in compute.most_common()]
        out.extend(
            _format_table(
                ["Count", "First Refusal Reason"],
                compute_rows,
                len(compute),
                sum(compute.values()),
                max_items,
            )
        )
        if totals is not None:
            out.extend(["| " + " | ".join(COMPUTE_TOTAL_NAMES) + " |", "| " + " | ".join(["---"] * len(COMPUTE_TOTAL_NAMES)) + " |"])
            out.append("| " + " | ".join(str(totals[name]) for name in COMPUTE_TOTAL_NAMES) + " |")
            out.append("")

    gpu_budget = summary["gpu_budget"]
    if gpu_budget.samples:
        out.extend([
            "### GPU Memory Budget",
            "",
            f"- Complete samples: `{gpu_budget.samples}`",
            f"- Samples above local budget: `{gpu_budget.above_local_budget}` of `{gpu_budget.known_local_budget}` "
            "with a positive reported local budget",
            "",
        ])
        rows = []
        for label, sample in (
            ("Highest local usage-to-budget ratio", gpu_budget.local_peak),
            ("Most retained texture bytes", gpu_budget.texture_peak),
        ):
            if sample is not None:
                rows.append([
                    label, *(sample.local if sample.local is not None else ("n/a", "n/a")),
                    sample.live_texture_bytes, sample.retained_texture_bytes, sample.retained_textures,
                ])
        headers = ["Sample", "Local usage bytes", "Local budget bytes", "Live texture bytes",
                   "Retained texture bytes", "Retained textures"]
        out.extend(_format_table(headers, rows, len(rows), 0, len(rows)))

    # 3. x2w-d3d12-debug
    dbg = summary["d3d12_debug"]
    if dbg:
        out.extend(["### `x2w-d3d12-debug` Messages", ""])
        dbg_rows = [[count, sev, msg_id] for (sev, msg_id), count in dbg.most_common()]
        out.extend(
            _format_table(
                ["Count", "Sev", "ID"],
                dbg_rows,
                len(dbg),
                sum(dbg.values()),
                max_items,
            )
        )

    # 4. x2w-dstorage failures & HRESULTs
    out.extend(["### `x2w-dstorage` Failures & Status HRESULTs", ""])
    ds_fail = summary["dstorage_failures"]
    ds_rows = [[count, reason] for reason, count in ds_fail.most_common()]
    out.extend(
        _format_table(
            ["Count", "Failure Reason"],
            ds_rows,
            len(ds_fail),
            sum(ds_fail.values()),
            max_items,
        )
    )
    ds_hr = summary["dstorage_hresults"]
    if ds_hr:
        hr_rows = [[count, f"`{hr}`"] for hr, count in ds_hr.most_common()]
        out.extend(
            _format_table(
                ["Count", "Status HRESULT"],
                hr_rows,
                len(ds_hr),
                sum(ds_hr.values()),
                max_items,
            )
        )

    # 5. x2w-runtime failing methods / HRESULTs
    out.extend(["### `x2w-runtime` Failing Methods", ""])
    rt = summary["runtime_failures"]
    rt_rows = [[count, f"`{method}`", f"`{hr}`"] for (method, hr), count in rt.most_common()]
    out.extend(
        _format_table(
            ["Count", "Method", "HRESULT / Status"],
            rt_rows,
            len(rt),
            sum(rt.values()),
            max_items,
        )
    )

    # 6. Run end-point
    out.extend(format_endpoint(summary["endpoint"]))

    # 7. X2W_SHADER_CACHE .fail reasons
    if shader_cache_provided:
        out.extend(["### `X2W_SHADER_CACHE` `.fail` Reasons", ""])
        sh_rows = [[count, f"`{reason}`"] for reason, count in shader_failures.most_common()]
        out.extend(
            _format_table(
                ["Count", "Reason"],
                sh_rows,
                len(shader_failures),
                sum(shader_failures.values()),
                max_items,
            )
        )

    return "\n".join(out)


def _scan_run(logdir: Path) -> tuple[dict[str, Any], int]:
    """Read one run's allowlisted counters without rendering or copying raw paths."""
    log_files = iter_log_files(logdir)

    # run.ps1 / debug_launch.py capture stderr.txt while X2W_TRAP_LOG appends the same lines to trap.log:
    # each trap.log line already present in the sibling stderr.txt is skipped once, so repeats still count.
    mirrored: dict[Path, Counter[str]] = {}
    for path in log_files:
        if path.name.lower() == "trap.log" and (path.parent / "stderr.txt") in log_files:
            seen: Counter[str] = Counter()
            try:
                with (path.parent / "stderr.txt").open("r", encoding="utf-8", errors="replace") as handle:
                    seen.update(line.rstrip("\r\n") for line in handle)
            except OSError:
                pass
            mirrored[path] = seen

    def _line_stream() -> Iterable[str]:
        for path in log_files:
            budget = mirrored.get(path)
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        if budget is not None and budget[line.rstrip("\r\n")] > 0:
                            budget[line.rstrip("\r\n")] -= 1
                            continue
                        yield line
            except OSError:
                continue

    return summarize_lines(_line_stream()), len(log_files)


def triage_run(
    logdir: Path,
    shader_cache: Path | None = None,
    max_items: int = 16,
    shareable: bool = False,
) -> str:
    """Scan logdir (and optional shader_cache) and return an allowlisted Markdown summary."""
    summary, files_scanned = _scan_run(logdir)
    shader_failures = summarize_shader_cache(shader_cache)
    return format_markdown(
        summary=summary,
        shader_failures=shader_failures,
        files_scanned=files_scanned,
        shader_cache_provided=shader_cache is not None,
        max_items=max(1, max_items),
        shareable=shareable,
    )


def triage_run_pair(
    logdir_a: Path,
    logdir_b: Path,
    shader_cache: Path | None = None,
    max_items: int = 16,
    shareable: bool = False,
) -> str:
    """Render two startup runs and a behavior-neutral path comparison."""
    summary_a, files_a = _scan_run(logdir_a)
    summary_b, files_b = _scan_run(logdir_b)
    shader_failures = summarize_shader_cache(shader_cache)
    report_a = format_markdown(
        summary=summary_a,
        shader_failures=shader_failures,
        files_scanned=files_a,
        shader_cache_provided=shader_cache is not None,
        max_items=max(1, max_items),
        shareable=shareable,
    )
    report_b = format_markdown(
        summary=summary_b,
        shader_failures=shader_failures,
        files_scanned=files_b,
        shader_cache_provided=shader_cache is not None,
        max_items=max(1, max_items),
        shareable=shareable,
    )
    return "\n".join((
        "## Run A",
        "",
        report_a,
        "",
        "## Run B",
        "",
        report_b,
        "",
        format_path_comparison(summary_a, summary_b, max(1, max_items)),
    ))


def _validate_log_target(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} path not found: {path}")
    if not (path.is_file() or path.is_dir()):
        raise ValueError(f"{label} path must be a regular file or directory: {path}")


def _validate_args(args: argparse.Namespace) -> None:
    _validate_log_target(args.logdir, "log")
    if args.compare is not None:
        _validate_log_target(args.compare, "comparison log")
    if args.shader_cache is not None:
        if not args.shader_cache.exists():
            raise FileNotFoundError(f"shader cache directory not found: {args.shader_cache}")
        if not args.shader_cache.is_dir():
            raise NotADirectoryError(f"shader cache path is not a directory: {args.shader_cache}")
    if args.max_items < 1:
        raise ValueError(f"--max-items must be at least 1, got {args.max_items}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize startup logs and optional shader cache into allowlisted Markdown."
    )
    parser.add_argument("logdir", type=Path, help="Startup log directory or single log file")
    parser.add_argument(
        "--shader-cache",
        type=Path,
        default=None,
        help="Optional X2W_SHADER_CACHE directory containing *.fail files",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        metavar="RUN_B",
        help="Second run log path; prints both reports and a paired draw/compute path comparison",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=16,
        help="Maximum rows per summary table (default: 16)",
    )
    parser.add_argument(
        "--shareable",
        action="store_true",
        help="Drop pipeline keys from the direct and indirect refusal tables and keep counts",
    )
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
        if args.compare is None:
            report = triage_run(
                args.logdir, shader_cache=args.shader_cache, max_items=args.max_items, shareable=args.shareable,
            )
        else:
            report = triage_run_pair(
                args.logdir, args.compare, shader_cache=args.shader_cache, max_items=args.max_items,
                shareable=args.shareable,
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
