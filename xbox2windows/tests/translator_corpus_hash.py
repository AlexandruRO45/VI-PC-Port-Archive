"""Fingerprint native shader output and refusals for a source-built request corpus."""

import argparse
from difflib import unified_diff
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile

import native_compile_dxil_refusals_check as refusals
import native_compile_dxil_rekey_check as rekey
import native_compile_dxil_watch_check as watch
import native_direct_mesh_check as mesh
import native_rtv_variant_check as rtv
import native_startup_request_cache_check as native
import startup_compute_translate_check as startup


def put_raw_mesh_fixture(requests, words, root):
    key = refusals.put_mesh_request(requests, words, b'', root)
    (requests / f'req_{key}.mslayout').write_text(mesh.TRIANGLE_LAYOUT + '\n', encoding='ascii')
    return key


def build_corpus(requests, sdk):
    requests.mkdir()
    graphics_root = native.compile_graphics_table_root(sdk, requests.parent)
    compute_root = native.compile_compute_root(sdk, requests.parent)
    compiled, vgpr, undecodable = refusals.put_batch_graphics_requests(requests, graphics_root)
    accepted, refused = [compiled], [vgpr, undecodable]

    _, uint, floating, bad_format = watch.put_watch_rtv_requests(requests, graphics_root)
    accepted.extend((uint[0], floating[0]))
    refused.append(bad_format[0])

    base = native.put_graphics_request(requests, native.stream_vertex_container(), rtv.pixel_stage(), graphics_root)
    accepted.append(base)
    for _, formats, *_ in rtv.VARIANTS:
        accepted.append(rtv.put_variant(requests, base, formats)[0])
    accepted.append(rtv.put_variant(requests, base, (rtv.UINT16_RG, rtv.UNORM8))[0])

    # The rekey fixture uses synthetic parts that satisfy the key format and are refused as shaders.
    parts = rekey.graphics(1)
    key = rekey.gkey(rekey.G, parts)
    rekey.write_request(requests, key, parts)
    refused.append(key)

    state = startup.state_a(native.COMPUTE_GROUP, native.COMPUTE_RSRC2)
    compiled, undecodable = refusals.put_batch_compute_requests(requests, native.compute_program_words(), compute_root, state)
    accepted.append(compiled)
    refused.append(undecodable)
    _, code, rsrc2, group, _ = startup.C.CASES['A']
    startup.write_request(requests, code, startup.state_a(group, rsrc2))

    expected = {f'{key:016x}': ('compiled', '') for key in accepted}
    expected.update((f'{key:016x}', ('refused', '')) for key in refused)
    program = mesh.triangle()
    for words in (program, *(words for _, words, _ in mesh.cmpx_ne_cases(program))):
        expected[put_raw_mesh_fixture(requests, words, graphics_root)] = ('compiled', '')
    signed_le, reason = mesh.signed_le_refusal(program)
    expected[put_raw_mesh_fixture(requests, signed_le, graphics_root)] = ('refused', reason)
    return expected


def run_compiler(command):
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith('X2W_')}
    return subprocess.run(command, env=env, capture_output=True, encoding='utf-8', errors='replace', timeout=60)


def shader_hash(paths, ir):
    stages = []
    for path in paths:
        if ir:
            path = path.with_suffix(path.suffix + '.ir')
        data = path.read_bytes()
        if not data or (not ir and not data.startswith(b'DXBC')):
            raise ValueError(f'{path.name}: invalid shader output')
        stages.append((path.name.split('.', 1)[1], sha256(data)))
    if len(stages) == 1:
        return stages[0][1].hexdigest()
    # Include stage names so swapping stages changes the request fingerprint.
    return sha256(b''.join(name.encode('ascii') + b'\0' + digest.digest() for name, digest in stages)).hexdigest()


def refused_row(reason):
    reason = reason.rstrip('\r\n')
    if not reason.strip():
        raise ValueError('missing refusal reason')
    reason = reason.replace('\\', '\\\\').replace('\t', '\\t').replace('\r', '\\r').replace('\n', '\\n')
    return [], reason


def batch_rows(command, requests, out, keys, profile, required):
    result = run_compiler([*command, profile, '--requests', requests, out])
    stage_paths = {key: [] for key in keys}
    for path in sorted(out.glob('*.cso')):
        key = path.name.split('.', 1)[0]
        if key in stage_paths:
            stage_paths[key].append(path)
    rows = {}
    for key, stages in stage_paths.items():
        failure = out / f'{key}.fail'
        if failure.is_file() and not stages:
            rows[key] = refused_row(failure.read_text(encoding='utf-8', errors='backslashreplace'))
        elif not failure.exists() and all((out / f'{key}.{stage}.cso').is_file() for stage in required):
            rows[key] = stages, ''
        else:
            raise ValueError(f'{profile}: incomplete or conflicting outputs for {key}\n{result.stderr}')
    rejected = sum(not stages for stages, _ in rows.values())
    summary = f'requests={len(keys)} compiled={len(keys) - rejected} refused={rejected}'
    if result.returncode != int(rejected != 0) or summary not in result.stdout.splitlines():
        raise ValueError(f'{profile}: expected {summary}\n{result.stdout}\n{result.stderr}')
    return rows


def mesh_row(command, source, out):
    key = source.stem.removeprefix('req_')
    stage = out / f'{key}.ms.cso'
    # The raw mesh profile takes a single input and its .mslayout sidecar.
    result = run_compiler([*command, 'gfx1013-raw-ms', source, stage])
    if result.returncode == 0 and stage.is_file():
        return [stage], ''
    if result.returncode == 1 and not stage.exists() and result.stdout.startswith('compiler_init_ms='):
        return refused_row(result.stderr)
    raise ValueError(f'{key}: incomplete mesh result\n{result.stdout}\n{result.stderr}')


def status(stages):
    return 'compiled' if stages else 'refused'


def render(rows, ir=False):
    lines = ['key\tstatus\tsha256\treason\n']
    for key, (stages, reason) in sorted(rows.items()):
        digest = shader_hash(stages, ir) if stages else ''
        lines.append(f'{key}\t{status(stages)}\t{digest}\t{reason}\n')
    return ''.join(lines).encode('utf-8')


def snapshot(args, dump_ir):
    with tempfile.TemporaryDirectory(prefix='x2w-translator-corpus-') as tmp:
        work = Path(tmp)
        requests = args.corpus_dir or work / 'requests'
        expected = {} if args.corpus_dir else build_corpus(requests, args.sdk)
        if not requests.is_dir():
            raise ValueError(f'{requests}: expected a request directory')
        markers = {ext: {} for ext in ('.a', '.rtv', '.c67', '.m57')}
        for path in requests.iterdir():
            if path.is_file() and path.suffix in markers and re.fullmatch(r'req_[0-9a-f]{16}', path.stem):
                markers[path.suffix][path.stem[4:]] = path
        graphics = markers['.a'].keys() | markers['.rtv'].keys()
        compute, meshes = markers['.c67'], markers['.m57']
        keys = graphics | compute.keys() | meshes.keys()
        if not keys or len(keys) != len(graphics) + len(compute) + len(meshes):
            raise ValueError('expected nonempty request corpus with distinct keys across profiles')

        command = [args.compile_dxil, args.sdk, work / 'cache']
        if dump_ir:
            command.append('--dump-ir')
        command.extend(('--jobs', '2'))
        out = work / 'outputs'
        out.mkdir()
        rows = {}
        if graphics:
            rows.update(batch_rows(command, requests, out, graphics, 'gfx1013-container-pair', ('vs', 'ps')))
        if compute:
            rows.update(batch_rows(command, requests, out, compute, 'gfx1013-direct-cs@0', ('cs',)))
        for key, source in sorted(meshes.items()):
            rows[key] = mesh_row(command, source, out)

        if args.check_repeat:
            for key, (outcome, expected_reason) in expected.items():
                if key not in rows:
                    raise ValueError(f'{key}: expected {outcome}, got no row')
                stages, reason = rows[key]
                actual = status(stages)
                if actual != outcome:
                    raise ValueError(f'{key}: expected {outcome}, got {actual} {reason}'.rstrip())
                if expected_reason not in reason:
                    raise ValueError(f'{key}: expected refusal containing {expected_reason!r}, got {reason!r}')
        return render(rows), render(rows, ir=True) if dump_ir else None


def check_same(first, second, before, after):
    if first != second:
        diff = unified_diff(first.decode().splitlines(True), second.decode().splitlines(True), before, after)
        raise ValueError('translator corpus changed\n' + ''.join(diff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compile_dxil', type=Path)
    parser.add_argument('sdk', type=Path, help='directory containing the DXC executable and runtime libraries')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ir', action='store_true', help='hash shader text from compile_dxil --dump-ir')
    parser.add_argument('--corpus-dir', type=Path, help='use local req_<key>.* files in place of the synthetic corpus')
    parser.add_argument('--check-repeat', action='store_true', help='check fixture outcomes and compare two cold runs')
    args = parser.parse_args()
    args.compile_dxil = args.compile_dxil.resolve()
    args.sdk = args.sdk.resolve()
    try:
        dxil, ir = snapshot(args, dump_ir=args.ir)
        if args.check_repeat:
            repeated_dxil, repeated_ir = snapshot(args, dump_ir=args.ir)
            check_same(dxil, repeated_dxil, 'first DXIL', 'second DXIL')
            if args.ir:
                check_same(ir, repeated_ir, 'first IR', 'second IR')
                default_dxil, _ = snapshot(args, dump_ir=False)
                check_same(default_dxil, dxil, 'default DXIL', 'DXIL with --dump-ir')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(ir if args.ir else dxil)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
