"""X2W_PIPELINE_COLOUR: the debug colour of a pipeline key (src/startup_stubs/pipeline_colour.h).

Builds tests/pipeline_colour_probe.cpp against the header with the host C++ compiler ($CXX, else c++, g++ or
clang++) in a temporary directory, and checks:

  1. match:    the header gives this file's colour and vertex-id code for every key, and all six vertex ids of
               each tile decode back to its colour and slot;
  2. stable:   two separate probe processes print the same colour for every key, and a key repeated in one
               process keeps its colour;
  3. distinct: 64 consecutive keys, 64 keys one bit apart and 64 hash-like keys each get 64 different colours,
               and of 6000 hash-like keys (about one scene's shaders) at most 8% share a colour with another key.
               The share is printed: the colours are about 91,000 bright 6-bit-per-channel values, where uniform
               random colours would give about 6.4% for 6000 keys, so some sharing is expected and the log line's
               key tells two keys apart;
  4. bright:   every colour has a channel of at least 192.

Negative controls run the same checks on broken colour functions, and each must fail its check: a constant
colour (3), a colour that ignores the key's high 32 bits (3), a colour salted per process (2), and the header
with one mixing constant changed (1).

Keys are synthetic (FNV-1a of "key<N>", as the runtime's keys are FNV hashes). Without a host C++ compiler the
check exits 77; that is a skip, not a pass.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "pipeline_colour.h"
PROBE = ROOT / "tests" / "pipeline_colour_probe.cpp"
M64 = (1 << 64) - 1
TILE_SLOTS = 1024
SCENE_KEYS = 6000
SHARE_LIMIT = 0.08


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def widen6(c):
    return (c << 2) | (c >> 4)


def colour(key):
    h = mix(key)
    hue, s, v = h % 1536, 160 + (h >> 16) % 96, 192 + (h >> 32) % 64
    f = hue % 256
    p = v * (255 - s) // 255
    q = v * (255 - s * f // 255) // 255
    t = v * (255 - s * (255 - f) // 255) // 255
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][hue // 256]
    return widen6(r >> 2) << 16 | widen6(g >> 2) << 8 | widen6(b >> 2)


def first_vertex(rgb, slot):
    code = (slot % TILE_SLOTS) << 18 | ((rgb >> 18) & 63) << 12 | ((rgb >> 10) & 63) << 6 | ((rgb >> 2) & 63)
    return code * 6


def fnv(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & M64
    return h


BASE = fnv(b"key-base")
CONSECUTIVE = [BASE + i for i in range(64)]
ONE_BIT = [BASE ^ (1 << i) for i in range(64)]
HASHED = [fnv(b"key%d" % i) for i in range(64)]
DISTINCT_SETS = {"consecutive": CONSECUTIVE, "one bit apart": ONE_BIT, "hash-like": HASHED}
SCENE = [fnv(b"key%d" % i) for i in range(SCENE_KEYS)]
ALL_KEYS = CONSECUTIVE + ONE_BIT + HASHED + SCENE + CONSECUTIVE[:8]  # the tail repeats keys in one process


def check_match(rows, keys):
    """Problems where probe rows disagree with the reference, or a tile does not decode."""
    problems = []
    if len(rows) != len(keys):
        return ["%d rows for %d keys" % (len(rows), len(keys))]
    for slot, (key, row) in enumerate(zip(keys, rows)):
        want = (key, colour(key), first_vertex(colour(key), slot), 1)
        if row != want:
            problems.append("key %016x slot %d: got %s, want %s" % (key, slot, row, want))
        elif row[2] + 5 >= 1 << 31:
            problems.append("key %016x: first vertex %d overflows" % (key, row[2]))
    return problems


def check_stable(run_a, run_b):
    """Keys whose colour differs between two runs, or between two lines of one run."""
    problems = [k for k in run_a if run_a[k] != run_b.get(k)]
    return ["key %016x: %06x then %06x" % (k, run_a[k], run_b.get(k, -1)) for k in problems]


def check_distinct(paint):
    """Problems where different keys share a colour beyond the limits; also returns the measured share."""
    problems = []
    for name, keys in DISTINCT_SETS.items():
        colours = [paint(k) for k in keys]
        if len(set(colours)) != len(keys):
            problems.append("%s: %d colours for %d keys" % (name, len(set(colours)), len(keys)))
    seen = {}
    for k in SCENE:
        seen.setdefault(paint(k), []).append(k)
    shared = sum(len(ks) for ks in seen.values() if len(ks) > 1) / len(SCENE)
    if shared > SHARE_LIMIT:
        problems.append("%d hash-like keys: %.2f%% share a colour (limit %.0f%%)" % (len(SCENE), 100 * shared, 100 * SHARE_LIMIT))
    return problems, shared


def check_bright(paint, keys):
    dim = [k for k in keys if max(paint(k) >> 16, (paint(k) >> 8) & 255, paint(k) & 255) < 192]
    return ["key %016x: %06x is dim" % (k, paint(k)) for k in dim[:5]]


def compiler():
    for name in [os.environ.get("CXX"), "c++", "g++", "clang++"]:
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def build(cxx, include_dir, out):
    cmd = [cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", str(include_dir), str(PROBE), "-o", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("probe build failed (%d): %s\n%s" % (done.returncode, " ".join(cmd), done.stderr[-2000:]))


def run(probe, keys):
    text = "".join("%016x\n" % k for k in keys)
    done = subprocess.run([str(probe)], input=text, capture_output=True, text=True, check=True)
    rows = []
    for line in done.stdout.split():
        rows.append(line)
    out = []
    for i in range(0, len(rows), 4):
        k, c, first, decoded = rows[i:i + 4]
        out.append((int(k, 16), int(c, 16), int(first), int(decoded)))
    return out


def colours_of(rows):
    """key -> colour; a key printed twice with two colours is kept as a mismatch marker (-1)."""
    out = {}
    for key, c, _, _ in rows:
        out[key] = c if out.get(key, c) == c else -1
    return out


def main():
    cxx = compiler()
    if not cxx:
        print("skip: no host C++ compiler (CXX, c++, g++, clang++)")
        return 77
    failures = []

    def expect(name, problems, should_fail=False):
        ok = bool(problems) == should_fail
        state = ("rejected" if problems else "NOT rejected") if should_fail else ("ok" if not problems else "FAILED")
        print("%-58s %s%s" % (name, state, "" if ok or not problems else ": " + "; ".join(problems[:3])))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        probe = tmp / "probe"
        build(cxx, ROOT / "src", probe)
        rows_a, rows_b = run(probe, ALL_KEYS), run(probe, ALL_KEYS)
        expect("1 match: header == reference, tiles decode (%d keys)" % len(ALL_KEYS), check_match(rows_a, ALL_KEYS))
        expect("2 stable: two probe processes and repeated keys", check_stable(colours_of(rows_a), colours_of(rows_b)) +
               ["key %016x printed with two colours" % k for k, c in colours_of(rows_a).items() if c == -1])
        header_colour = colours_of(rows_a)
        distinct, shared = check_distinct(lambda k: header_colour[k])
        expect("3 distinct: 3 x 64 structured keys, %d hash-like keys share %.2f%%" % (SCENE_KEYS, 100 * shared), distinct)
        expect("4 bright: a channel >= 192 for every key", check_bright(lambda k: header_colour[k], ALL_KEYS))

        # Negative controls: each broken colour must be rejected by the check named.
        expect("control: constant colour fails 3", check_distinct(lambda k: 0xFF00FF)[0], should_fail=True)
        expect("control: high 32 key bits ignored fails 3", check_distinct(lambda k: colour(k & 0xFFFFFFFF))[0], should_fail=True)
        salt_a, salt_b = int.from_bytes(os.urandom(8), "little"), int.from_bytes(os.urandom(8), "little")
        salted = lambda salt: {k: colour(k ^ salt) for k in ALL_KEYS}
        expect("control: colour salted per process fails 2", check_stable(salted(salt_a), salted(salt_b)), should_fail=True)
        mutated = tmp / "mutated" / "startup_stubs"
        mutated.mkdir(parents=True)
        text = HEADER.read_text()
        constant = "0x94d049bb133111ebull"
        if text.count(constant) != 1:
            failures.append("control: mutation anchor %s not found once in the header" % constant)
        else:
            (mutated / "pipeline_colour.h").write_text(text.replace(constant, "0x94d049bb133111edull"))
            build(cxx, tmp / "mutated", tmp / "probe_mutated")
            expect("control: header with one mixing constant changed fails 1",
                   check_match(run(tmp / "probe_mutated", ALL_KEYS), ALL_KEYS), should_fail=True)

    print("pipeline colour: %d failure(s)" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
