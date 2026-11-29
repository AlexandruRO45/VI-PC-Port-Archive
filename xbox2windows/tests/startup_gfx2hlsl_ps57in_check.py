"""Slot 57 pixel entries (.ps57in) in the startup shader translator (#3385).

With -NativeShaders (X2W_NATIVE_SHADERS set), the runtime appends a PSI1 suffix plus 8 bytes to the
key of every slot 57 graphics request and writes a .ps57in sidecar (src/startup_stubs/d3d12_draw.inl
cached_translation). The entry bytes are already hashed into the key on main (#3448: read_slot57_entry
and pipeline_key(..., slot57_entry=...)); what main still lacks, and this change adds, is three pieces,
all covered here with source-built fixtures (pure Python, no Windows, no GPU):
- tools/startup/gfx2hlsl.py takes the pixel input masks from the entry: request_ps_inputs() reads the
  entry through main's read_slot57_entry, refuses a request with both .psin and .ps57in, validates the
  entry's layout (address 2 or 0x8002 with 1 to 7 interpolants, as the native fixed entry builds them in
  src/direct_compute_cache.cpp prepare_direct_graphics), and returns the address as both masks. No
  .psdep is written for an entry (its bytes are part of the key, so a changed entry is a different
  request). Anything wider is refused by name. tools/startup/shader_cache_rekey.py copies the entry
  unchanged under its suffixed key.
- src/startup_stubs/d3d12_draw.inl reuses a translation already cached under the plain key: when
  <base>.txt is published, the entry leaves the key, so a warmed cache hits at once instead of waiting for
  a retranslation under the suffixed key. Only a cold pipeline keeps the entry in its key. In
  native-shaders-only mode (X2W_NATIVE_SHADERS_ONLY=1) the reuse is skipped, because .txt manifests are
  ignored there and a leftover Python manifest would otherwise strip the entry from the request the native
  path receives. The runtime behaviour is Windows-only, so the guard is pinned by source text here, with
  mutants that must fail it.
- tools/startup/run.ps1 is untouched by this change: #3449 already made the launcher set
  X2W_NATIVE_SHADERS_ONLY=1 unless -Translate is given, so on the default launcher path the reuse above
  is skipped and load_translation never reads a .txt manifest; the masks and the reuse only change
  -Translate runs. The live launcher path is covered by tests/startup_run_ps1_check.py.

A slot 57 mesh request (.m57, translate_mesh57) is untouched by the fix and still translates: the
negative control for the mesh path.
"""
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'startup'))
sys.path.insert(0, str(ROOT / 'tests'))
os.environ['X2W_FXC'] = ''  # manifest only: no FXC/DXC on this host
import gfx2hlsl as G  # noqa: E402
import shader_cache_rekey as R  # noqa: E402
from startup_flat_param_check import VS_WORDS, PS_WORDS, root_blob  # noqa: E402
from startup_mesh57_skeleton_check import MESH, PIXEL, code as mesh_code, root as mesh_root  # noqa: E402

VS, PS, ROOT_BLOB = VS_WORDS, PS_WORDS, root_blob()
ENTRY = b'PSI1' + struct.pack('<II', 0x8002, 1)  # SPI_PS_INPUT_ADDR, NUM_INTERP
BASE_KEY = G.pipeline_key(VS, PS, ROOT_BLOB)
KEY = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=ENTRY)
PACKED_LINE = 'v2 = (uint(i.pos.x) & 0xffffu) | ((uint(i.pos.y) & 0xffffu) << 16);'

failures = []


def expect(label, got, want):
    if got != want:
        failures.append('%s: got %r, want %r' % (label, got, want))


def put_request(directory, key, entry=None, psin=None, override_key=None):
    """The request files for one graphics request: .a and .b last are not needed here, .a is the marker."""
    stem = Path(directory) / ('req_%016x' % key)
    stem.with_suffix('.b').write_bytes(PS)
    stem.with_suffix('.root').write_bytes(ROOT_BLOB)
    if entry is not None:
        stem.with_suffix('.ps57in').write_bytes(entry)
    if psin is not None:
        stem.with_suffix('.psin').write_bytes(psin.encode('ascii'))
    stem.with_suffix('.a').write_bytes(VS)
    return key if override_key is None else override_key


def translate(directory, key):
    return G.translate_request(str(directory), key)


def fail_text(directory, key):
    path = Path(directory) / ('%016x.fail' % key)
    return path.read_text(encoding='utf-8').strip() if path.is_file() else None


def hlsl_bytes(directory, key, stage):
    """The published <key>.<stage>.hlsl, or None when the translation never published it."""
    path = Path(directory) / ('%016x.%s.hlsl' % (key, stage))
    return path.read_bytes() if path.is_file() else None


# The suffixed key is the plain key hashed with the entry bytes, in runtime order, and nothing else.
key_parts = G.fnv(b'x2w-startup-shader-29')
for part in (VS, PS, ROOT_BLOB, ENTRY):
    key_parts = G.fnv(part, key_parts)
expect('suffixed key hashes the entry after the plain key', KEY, key_parts)
expect('suffixed key differs from the plain key', KEY != BASE_KEY, True)
expect('plain key is unchanged by the fix', BASE_KEY, G.pipeline_key(VS, PS, ROOT_BLOB))

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    # A suffixed request translates, applies the entry's masks, and is then complete: the watcher must
    # not re-queue it. No .psdep is written for it: there is no .psin to lose.
    put_request(d, KEY, entry=ENTRY)
    expect('suffixed request translates', translate(d, KEY), 'ok')
    expect('suffixed request publishes a manifest', (d / ('%016x.txt' % KEY)).is_file(), True)
    expect('suffixed request writes no .fail', fail_text(d, KEY), None)
    expect('suffixed request writes no .psdep', (d / ('%016x.psdep' % KEY)).is_file(), False)
    expect('suffixed request masks are the entry address twice',
           G.request_ps_inputs(str(d), KEY), (0x8002, 0x8002))
    expect('suffixed translation applies the entry masks',
           PACKED_LINE in (hlsl_bytes(d, KEY, 'ps') or b'').decode('utf-8'), True)
    expect('translated suffixed request is complete', G.pending_keys(str(d), False), [])

    # The plain request still translates, and without the entry its pixel stage has no packed position:
    # the masks above really come from the .ps57in, and the two keys are two translations.
    put_request(d, BASE_KEY)
    expect('plain request still translates', translate(d, BASE_KEY), 'ok')
    expect('plain translation has no packed position',
           PACKED_LINE in (hlsl_bytes(d, BASE_KEY, 'ps') or b'').decode('utf-8'), False)
    expect('plain and suffixed pixel stages differ',
           hlsl_bytes(d, BASE_KEY, 'ps') != hlsl_bytes(d, KEY, 'ps'), True)

    # The native fixed entry accepts address 2 as well as 0x8002, with 1 to 7 interpolants: both ends of
    # that range translate here.
    addr2_entry = b'PSI1' + struct.pack('<II', 2, 1)
    addr2_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=addr2_entry)
    put_request(d, addr2_key, entry=addr2_entry)
    expect('address 2 entry translates', translate(d, addr2_key), 'ok')
    expect('address 2 masks are the entry address twice',
           G.request_ps_inputs(str(d), addr2_key), (2, 2))
    seven_entry = b'PSI1' + struct.pack('<II', 0x8002, 7)
    seven_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=seven_entry)
    put_request(d, seven_key, entry=seven_entry)
    expect('seven-interpolant entry translates', translate(d, seven_key), 'ok')
    expect('seven-interpolant entry publishes a manifest',
           (d / ('%016x.txt' % seven_key)).is_file(), True)

    # An RTV variant of the suffixed request translates from the same blobs and entry.
    variant_text = 'rtv1 %d 28' % KEY
    variant_key = G.fnv(variant_text.encode('ascii'))
    (d / ('req_%016x.rtv' % variant_key)).write_text(variant_text, encoding='ascii')
    expect('RTV variant of a suffixed request translates', translate(d, variant_key), 'ok')
    expect('RTV variant publishes a manifest', (d / ('%016x.txt' % variant_key)).is_file(), True)
    expect('RTV variant of a suffixed request writes no .psdep',
           (d / ('%016x.psdep' % variant_key)).is_file(), False)

    # The rekey tool copies the entry unchanged under the current key, and the copy still translates.
    src, dst = d / 'rekey_src', d / 'rekey_dst'
    src.mkdir()
    put_request(src, KEY, entry=ENTRY)
    expect('rekey of a suffixed request succeeds', R.rekey(str(src), str(dst)), 0)
    rekeyed_entry = dst / ('req_%016x.ps57in' % KEY)
    expect('rekey copies the entry unchanged',
           rekeyed_entry.read_bytes() if rekeyed_entry.is_file() else None, ENTRY)
    expect('rekeyed suffixed request translates', translate(dst, KEY), 'ok')

    # A request with both descriptions is refused by request_ps_inputs itself, before any key check:
    # main's pipeline_key hashes both, so the mutual exclusion lives here and in load_request.
    both_dir = d / 'both'
    both_dir.mkdir()
    put_request(both_dir, KEY, entry=ENTRY, psin='psin1 %016x ena=0x8002 addr=0x8002\n' % KEY)
    try:
        G.request_ps_inputs(str(both_dir), KEY)
        failures.append('request_ps_inputs accepted both a .psin and a .ps57in entry')
    except G.Unsupported as error:
        expect('request_ps_inputs refuses both pixel entries', str(error),
               'conflicting stream and slot-57 pixel entry records')

    # request_ps_inputs keeps its own key check for direct callers: an entry that names another
    # pipeline is refused with the entry-specific message (translate_request reaches the same
    # refusal earlier, through load_request's generic source-key message).
    other_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=b'PSI1' + struct.pack('<II', 0x8002, 2))
    other_dir = d / 'other'
    other_dir.mkdir()
    put_request(other_dir, other_key, entry=ENTRY)
    try:
        G.request_ps_inputs(str(other_dir), other_key)
        failures.append('request_ps_inputs accepted an entry naming another pipeline')
    except G.Unsupported as error:
        expect('request_ps_inputs refuses a foreign entry', str(error),
               'slot-57 pixel entry names another pipeline')

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    # Negative controls: each must fail by name, with no manifest.
    # An address outside the native fixed entry's accepted set is refused by layout: 0x8003 is neither
    # 2 nor 0x8002. The key is computed over the entry itself, so the layout check is what refuses it.
    other_entry = b'PSI1' + struct.pack('<II', 0x8003, 1)
    other_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=other_entry)
    put_request(d, other_key, entry=other_entry)
    expect('entry with another address is refused',
           translate(d, other_key), 'unsupported: invalid slot-57 pixel entry layout')
    expect('refused entry writes its .fail', fail_text(d, other_key),
           'invalid slot-57 pixel entry layout')
    expect('refused entry publishes no manifest', (d / ('%016x.txt' % other_key)).is_file(), False)

    # A valid layout with another interpolation count still names another pipeline: the key check
    # in load_request still runs for entries the layout check accepts (main reports the mismatch
    # with the generic source-key message; request_ps_inputs keeps the entry-specific one).
    other_count_entry = b'PSI1' + struct.pack('<II', 0x8002, 2)
    put_request(d, KEY, entry=other_count_entry)
    expect('entry with another interpolation count is refused',
           translate(d, KEY), 'unsupported: shader request source key mismatch')
    expect('count-mismatched entry publishes no manifest',
           (d / ('%016x.txt' % KEY)).is_file(), False)

    # Entries the native fixed entry refuses: an interpolation count outside 1..7, or an address
    # below the accepted pair.
    for label, bad in (('zero interpolants', b'PSI1' + struct.pack('<II', 0x8002, 0)),
                       ('eight interpolants', b'PSI1' + struct.pack('<II', 0x8002, 8)),
                       ('address 1', b'PSI1' + struct.pack('<II', 1, 1))):
        bad_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=bad)
        put_request(d, bad_key, entry=bad)
        expect('%s entry is refused' % label, translate(d, bad_key),
               'unsupported: invalid slot-57 pixel entry layout')
        expect('%s entry publishes no manifest' % label,
               (d / ('%016x.txt' % bad_key)).is_file(), False)

    bad_entry = b'XXXX' + struct.pack('<II', 0x8002, 1)
    bad_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=bad_entry)
    put_request(d, bad_key, entry=bad_entry)
    expect('entry with another prefix is refused',
           translate(d, bad_key), 'unsupported: invalid slot-57 pixel entry record')
    expect('bad entry publishes no manifest', (d / ('%016x.txt' % bad_key)).is_file(), False)

    short_entry = ENTRY[:11]
    short_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=short_entry)
    put_request(d, short_key, entry=short_entry)
    expect('short entry is refused',
           translate(d, short_key), 'unsupported: invalid slot-57 pixel entry record')

    # A 13-byte entry is refused by length, not read past its 12 bytes: with `len(entry) != 12`
    # weakened to `< 12` the 13 bytes would reach the layout unpack and raise struct.error out of
    # translate_request instead of refusing by name.
    long_entry = ENTRY + b'\x00'
    long_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=long_entry)
    put_request(d, long_key, entry=long_entry)
    expect('13-byte entry is refused',
           translate(d, long_key), 'unsupported: invalid slot-57 pixel entry record')
    expect('13-byte entry publishes no manifest', (d / ('%016x.txt' % long_key)).is_file(), False)

    # Both descriptions at once: the stream description and the slot 57 entry conflict.
    put_request(d, KEY, entry=ENTRY,
               psin='psin1 %016x ena=0x8002 addr=0x8002\n' % KEY)
    expect('both descriptions are refused',
           translate(d, KEY), 'unsupported: conflicting stream and slot-57 pixel entry records')

    # The entry under the plain key: the sidecar names a pipeline the key does not describe.
    put_request(d, BASE_KEY, entry=ENTRY)
    expect('entry under the plain key is refused',
           translate(d, BASE_KEY), 'unsupported: shader request source key mismatch')
    expect('entry under the plain key publishes no manifest',
           (d / ('%016x.txt' % BASE_KEY)).is_file(), False)

    # An address outside the 16-bit masks is refused by layout, never truncated to fit.
    wide_entry = b'PSI1' + struct.pack('<II', 0x10002, 1)
    wide_key = G.pipeline_key(VS, PS, ROOT_BLOB, slot57_entry=wide_entry)
    put_request(d, wide_key, entry=wide_entry)
    expect('wide address is refused',
           translate(d, wide_key),
           'unsupported: invalid slot-57 pixel entry layout')
    expect('wide address publishes no manifest', (d / ('%016x.txt' % wide_key)).is_file(), False)

    # A rekey that cannot read the entry writes nothing.
    src, dst = d / 'bad_rekey_src', d / 'bad_rekey_dst'
    src.mkdir()
    put_request(src, bad_key, entry=bad_entry)
    expect('rekey of a bad entry fails', R.rekey(str(src), str(dst)), 1)
    expect('failed rekey writes nothing', dst.is_dir(), False)

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    # Mesh57 is untouched: a slot 57 mesh request still translates through its own path.
    ms, ps = mesh_code(MESH), mesh_code(PIXEL)
    mesh_key = G.mesh57_key(ms, ps, mesh_root())
    stem = d / ('req_%016x' % mesh_key)
    stem.with_suffix('.ps57').write_bytes(ps)
    stem.with_suffix('.root').write_bytes(mesh_root())
    stem.with_suffix('.m57').write_bytes(ms)
    expect('mesh57 request still translates', translate(d, mesh_key), 'ok')
    expect('mesh57 request publishes its manifest', (d / ('%016x.ms57.txt' % mesh_key)).is_file(), True)


def cached_translation_body(text):
    start = text.find('Translation* cached_translation(')
    if start < 0:
        return None
    end = text.find('\n}\n', start)
    return text[start:end] if end >= 0 else None


def guard_problems(text):
    """The plain-key reuse guard in cached_translation, and the mutants that must fail it."""
    body = cached_translation_body(text)
    if body is None:
        return ['cached_translation is missing from d3d12_draw.inl']
    found = []
    if 'std::string pixel_entry = slot57_entry;' not in body:
        found.append('cached_translation does not keep the slot 57 entry in a local')
    if not re.search(r'const bool base_cached = (!native_shaders_only\(\) && )?cache_path\(base_path, L"", key, L"\.txt"\) &&\s*'
                    r'GetFileAttributesW\(base_path\) != INVALID_FILE_ATTRIBUTES;', body):
        found.append('cached_translation does not check for a published plain-key manifest')
    if not re.search(r'const bool base_cached = !native_shaders_only\(\) &&', body):
        found.append('cached_translation does not skip the plain-key reuse in native-shaders-only mode')
    if 'if (base_cached) pixel_entry.clear();' not in body:
        found.append('cached_translation does not drop the entry when the plain key is cached')
    if 'else key = fnv_bytes(pixel_entry.data(), pixel_entry.size(), key);' not in body:
        found.append('cached_translation does not suffix the key only for a cold pipeline')
    if 'publish_shader_request(key, L".ps57in", pixel_entry.data(), pixel_entry.size())' not in body:
        found.append('cached_translation does not publish .ps57in under the suffixed key')
    if '(pixel_entry.empty() || publish_shader_request(key, L".ps57in"' not in body:
        found.append('cached_translation does not gate the .ps57in publish on the kept entry')
    return found


DRAW = (ROOT / 'src' / 'startup_stubs' / 'd3d12_draw.inl').read_text(encoding='utf-8')
expect('plain-key reuse guard is present', guard_problems(DRAW), [])
for label, mutant in {
        'guard removed': DRAW.replace('if (base_cached) pixel_entry.clear();\n', ''),
        'guard inverted': DRAW.replace('GetFileAttributesW(base_path) != INVALID_FILE_ATTRIBUTES',
                                       'GetFileAttributesW(base_path) == INVALID_FILE_ATTRIBUTES'),
        'guard checks bytecode, not the manifest': DRAW.replace(
            'cache_path(base_path, L"", key, L".txt")', 'cache_path(base_path, L"", key, L".vs.cso")'),
        'entry never dropped': DRAW.replace('if (base_cached) pixel_entry.clear();',
                                            'if (base_cached) pixel_entry.size();'),
        'native-shaders-only guard removed': DRAW.replace(
            'const bool base_cached = !native_shaders_only() && cache_path',
            'const bool base_cached = cache_path'),
        'publish gated on the wrong entry': DRAW.replace(
            '(pixel_entry.empty() || publish_shader_request(key, L".ps57in"',
            '(slot57_entry.empty() || publish_shader_request(key, L".ps57in"'),
}.items():
    expect("mutant '%s' fails the guard" % label, guard_problems(mutant) != [], True)


def main():
    for item in failures:
        print('FAIL', item)
    print('startup gfx2hlsl ps57in: %d failed' % len(failures))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
