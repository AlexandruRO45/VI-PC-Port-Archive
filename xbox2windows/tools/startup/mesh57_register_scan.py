"""Rank where slot 57 mesh-layout creation blocks keep the registers a reviewed profile still lacks.

State blocks A and B of a slot 57 pipeline are copied from guest memory at creation; the guest builds
them, so no repository code can produce one with a single field changed. The positions in use today
(`DB_*` at A+0x10C, `CB_BLENDn_CONTROL` at A+0x124, the 0x54 mesh shift) were read off captured blocks
against the gfx10 field layouts. This tool does the same over a capture corpus, without assuming a
location: for each register it applies a predicate tying the register's fields to evidence the capture
holds independently of the blocks (the pixel program's exports and interpolation, the `.t57` attachment
tuple), at every aligned offset of both blocks, and keeps the offsets no informative variant
contradicts.

Registers and their evidence (field layouts: Mesa src/amd/registers/gfx10.json):

- `CB_SHADER_MASK`: its non-zero nibbles are exactly the `mrtN` the pixel program exports.
- `CB_COLOR_CONTROL`: reserved bits clear, `ROP3` one of the 16 logic-op codes (equal nibbles), `MODE`
  `CB_NORMAL` when the pixel program exports a colour, `CB_DISABLE` or `CB_NORMAL` otherwise.
- `CB_TARGET_MASK`: no nibble at or past the `.t57` target count, non-zero when a target is bound.
- `SPI_PS_INPUT_ADDR`: the register layout satisfies the pixel program's live-in contract
  (`ps_input_scan.consistent`).
- `SPI_PS_INPUT_ENA`: a non-zero subset of the `SPI_PS_INPUT_ADDR` word, once that word is located.
- `SPI_PS_IN_CONTROL`: bits 16..31 clear, `NUM_INTERP` covers the highest interpolated attribute, at most 32.
- `PA_SC_AA_MASK_X0Y0_X1Y0` / `_X0Y1_X1Y1`: two adjacent words whose four 16-bit sample masks are equal and
  non-zero.
- `PA_SU_SC_MODE_CNTL`: reserved bits clear, not both faces culled, `POLY_MODE` 0 or 1, primitive types at
  most triangles.
- `DB_ALPHA_TO_MASK`: reserved bits clear.

The last three tie to no independent evidence; they rely on reserved bits and on value variation, so a
real corpus can leave them ambiguous. Registers are resolved in the order above. An offset located for
one register is not offered to the next, so a mask word a weaker predicate also accepts is not counted
twice. An offset whose value is the same in every informative variant cannot be told apart from any
other constant word and is never reported as located.

Mesh dimensions (threads, vertex and primitive limits, group stride, wave size) are not covered: the
capture holds no independent evidence for them yet.

Usage:
    python -B tools/startup/mesh57_register_scan.py <request_dir> [--json <file>] [--min-informative N]
        [--top N]

Output names offsets and counts only, never captured values or archive names.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh57_profile as P  # noqa: E402
import ps_input_scan as S  # noqa: E402
from gfx2hlsl import Unsupported  # noqa: E402

# Offsets already read by the runtime: the layout tag and the mesh-layout DB and CB_BLEND words.
TAKEN = frozenset({("A", 0x004)} | {("A", 0x10C + 4 * i) for i in range(4)} |
                  {("A", 0x124 + 4 * i) for i in range(8)})


class Variant:
    __slots__ = ("blocks", "exports", "rtvs", "contract", "max_attr")

    def __init__(self, a, b, exports, rtvs, contract, max_attr):
        self.blocks = {"A": a, "B": b}
        self.exports = exports      # list of exported mrt indices, [] for none, None if undecodable
        self.rtvs = rtvs            # .t57 target formats, None without a single tuple
        self.contract = contract    # ps_input_scan.Contract, None for an empty or undecodable program
        self.max_attr = max_attr    # highest interpolated attribute, None if none is read


def pixel_facts(ps):
    """-> (contract, highest interpolated attribute) of a raw pixel program, (None, None) if unusable."""
    if not ps:
        return None, None
    try:
        decoded = S.G.decode(S.G.strip_header(ps))
        contract = S.contract_of_decoded(decoded)
    except (Unsupported, ValueError, IndexError, KeyError, struct.error):
        return None, None
    attrs = [int(n) for _, _, _, asm in decoded if asm.startswith("v_interp")
             for n in re.findall(r"\battr(\d+)", asm)]
    return contract, max(attrs, default=None)


def load(folder):
    """-> (variants, skipped counts) for every mesh-layout req_<variant>.s57 in a request directory."""
    variants, skipped = [], {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    for archive in sorted(Path(folder).glob("req_*.s57")):
        try:
            _, (_, a, b, _, _, ps) = P.read_creation(archive)
        except (OSError, ValueError, struct.error):
            skip("archive or companions refused")
            continue
        if not P.has_mesh_layout(a):
            skip("not the mesh layout")
            continue
        try:
            targets = P.read_targets(archive.with_suffix(".t57"))
        except (OSError, ValueError):
            targets = None
        try:
            exports = P.classify_pixel(ps)["color_targets"]
        except ValueError:
            exports = None
        contract, max_attr = pixel_facts(ps)
        variants.append(Variant(a, b, exports, None if targets is None else targets[0], contract, max_attr))
    return variants, skipped


def nibbles(word):
    return {i for i in range(8) if word >> (4 * i) & 0xF}


# Each predicate returns None (this variant says nothing) or (consistent, tight).
def shader_mask(words, v, anchor):
    if not v.exports:
        return None
    return nibbles(words[0]) == set(v.exports), False


def color_control(words, v, anchor):
    if v.exports is None:
        return None
    w = words[0]
    rop3, mode = w >> 16 & 0xFF, w >> 4 & 7
    if w & ~0x00FF0079 or rop3 >> 4 != rop3 & 0xF:
        return False, False
    return (mode == 1 if v.exports else mode in (0, 1)), False


def target_mask(words, v, anchor):
    if v.rtvs is None:
        return None
    w, count = words[0], len(v.rtvs)
    return w >> (4 * count) == 0 and (w != 0) == (count != 0), False


def informative_contract(v):
    return v.contract is not None and S.informative(v.contract)


def input_addr(words, v, anchor):
    if not informative_contract(v):
        return None
    ok, _ = S.consistent(v.contract, words[0])
    return ok, ok and S.layout(words[0])[0] == max(v.contract.live_in) + 1


def input_ena(words, v, anchor):
    if not informative_contract(v):
        return None
    w, addr = words[0], word_at(v, anchor)
    return 0 < w <= 0xFFFF and not w & ~addr, w == addr


def in_control(words, v, anchor):
    if v.max_attr is None:
        return None
    w = words[0]
    count = w & 0x3F
    return not w >> 16 and v.max_attr < count <= 32, count == v.max_attr + 1


def aa_mask(words, v, anchor):
    halves = {h for w in words for h in (w & 0xFFFF, w >> 16)}
    return len(halves) == 1 and 0 not in halves, False


def mode_cntl(words, v, anchor):
    w = words[0]
    poly = w >> 3 & 3
    ok = (not w & ~0x01F93FFF and w & 3 != 3 and poly <= 1 and
          (poly == 0 or (w >> 5 & 7) <= 2 and (w >> 8 & 7) <= 2))
    return ok, False


def alpha_to_mask(words, v, anchor):
    return not words[0] & ~0x0001FF01, False


# (register, words, predicate, register whose location the predicate reads)
HYPOTHESES = (
    ("CB_SHADER_MASK", 1, shader_mask, None),
    ("CB_COLOR_CONTROL", 1, color_control, None),
    ("CB_TARGET_MASK", 1, target_mask, None),
    ("SPI_PS_INPUT_ADDR", 1, input_addr, None),
    ("SPI_PS_INPUT_ENA", 1, input_ena, "SPI_PS_INPUT_ADDR"),
    ("SPI_PS_IN_CONTROL", 1, in_control, None),
    ("PA_SC_AA_MASK", 2, aa_mask, None),
    ("PA_SU_SC_MODE_CNTL", 1, mode_cntl, None),
    ("DB_ALPHA_TO_MASK", 1, alpha_to_mask, None),
)


def word_at(v, spot):
    return struct.unpack_from("<I", v.blocks[spot[0]], spot[1])[0]


def name(spot):
    return "%s+0x%03X" % spot


def scan_one(variants, width, predicate, anchor, claimed, min_informative):
    """-> (candidates, constant survivors) for one register over both blocks."""
    rows, constant = [], 0
    for block in ("A", "B"):
        size = min(len(v.blocks[block]) for v in variants)
        for offset in range(0, size - 4 * width + 1, 4):
            spots = [(block, offset + 4 * i) for i in range(width)]
            if any(spot in claimed for spot in spots):
                continue
            informative = tight = 0
            values = set()
            for v in variants:
                words = struct.unpack_from("<%dI" % width, v.blocks[block], offset)
                result = predicate(words, v, anchor)
                if result is None:
                    continue
                informative += 1
                if not result[0]:
                    break
                tight += bool(result[1])
                values.add(words)
            else:
                if informative < min_informative:
                    continue
                if len(values) < 2:
                    constant += 1
                    continue
                rows.append(dict(at=name(spots[0]), spots=spots, informative=informative, tight=tight,
                                 distinct=len(values)))
    rows.sort(key=lambda r: (-r["tight"], -r["distinct"], -r["informative"], r["at"]))
    return rows, constant


def scan(variants, *, min_informative=3, top=8, hypotheses=HYPOTHESES):
    located, claimed, report = {}, set(TAKEN), {}
    for register, width, predicate, anchor_name in hypotheses:
        anchor = located.get(anchor_name) if anchor_name else None
        if anchor_name and anchor is None:
            report[register] = dict(verdict="needs " + anchor_name, location=None, candidates=[],
                                    candidate_count=0, constant_survivors=0)
            continue
        if not variants:
            rows, constant = [], 0
        else:
            rows, constant = scan_one(variants, width, predicate, anchor, claimed, min_informative)
        verdict = "located" if len(rows) == 1 else "ambiguous" if rows else "unresolved"
        location = None
        if verdict == "located":
            location = rows[0]["at"]
            located[register] = rows[0]["spots"][0]
            claimed.update(rows[0]["spots"])
        report[register] = dict(verdict=verdict, location=location,
                                candidates=[{k: r[k] for k in ("at", "informative", "tight", "distinct")}
                                            for r in rows[:top]],
                                candidate_count=len(rows), constant_survivors=constant)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("request_dir", type=Path, help="X2W_SHADER_CACHE directory with req_*.s57 captures")
    parser.add_argument("--json", type=Path, help="also write the report here")
    parser.add_argument("--min-informative", type=int, default=3,
                        help="informative variants an offset needs before it counts (default 3)")
    parser.add_argument("--top", type=int, default=8, help="candidates listed per register (default 8)")
    args = parser.parse_args()
    variants, skipped = load(args.request_dir)
    result = dict(variants=len(variants), skipped=skipped,
                  registers=scan(variants, min_informative=args.min_informative, top=args.top))
    print("mesh-layout variants: %d; skipped: %s" % (len(variants), skipped or "none"))
    for register, row in result["registers"].items():
        print("%-20s %-22s candidates %d, constant survivors %d%s" % (
            register, row["verdict"] + (" " + row["location"] if row["location"] else ""),
            row["candidate_count"], row["constant_survivors"],
            "".join("\n    %(at)s informative %(informative)d tight %(tight)d distinct %(distinct)d" % c
                    for c in row["candidates"])))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
