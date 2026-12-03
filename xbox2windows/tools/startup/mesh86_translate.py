"""Translate a pending slot 86 mesh request and publish its desktop profile.

The runtime writes ``req_<key>.m86``, ``.ps86``, ``.root`` and ``.stream86`` when a slot 86
pipeline has no cached desktop pair.  This bridge translates those containers with the same
``compile_dxil`` profiles the native slot 86 path uses, then hands the stages to
``mesh86_cache.publish``.  The publisher keeps its existing proofs: a root with no direct heap
indexing is checked as constants-only, a resource-heap root is checked as a Texture1D slot map
or as a bounded heap-buffer window, and a malformed or unproved request leaves a named ``.fail``
instead of a marker.

The command runs under the ``gfx2hlsl.py`` watcher, which sets ``X2W_MESH86_COMPILER`` and
``X2W_MESH86_DXC`` from ``run.ps1 -Translate``.  It is also usable as a one-shot command:

    python -B tools/startup/mesh86_translate.py CACHE [--once]

``--once`` translates every pending request and exits.  Without it, the command rescans every
two seconds until stopped, like ``gfx2hlsl.py --watch``.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh86_cache


class Unsupported(Exception):
    """A request this bridge cannot translate, with the publisher's refusal text."""


RESOURCE_HEAP = 0x400
SAMPLER_HEAP = 0x800


def _tool(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise Unsupported(f'slot 86 mesh translation needs {name}')
    path = Path(value)
    if not path.is_file():
        raise Unsupported(f'{name} is not a regular file: {path}')
    return path


def _dxc() -> Path:
    value = os.environ.get('X2W_MESH86_DXC')
    if value:
        candidate = Path(value)
        if candidate.is_file():
            return candidate
        candidate = candidate / 'dxc.exe'
        if candidate.is_file():
            return candidate
    found = shutil.which('dxc.exe') or shutil.which('dxc')
    if not found:
        raise Unsupported('slot 86 mesh translation needs X2W_MESH86_DXC and dxc.exe')
    return Path(found)


def _compiler() -> Path:
    return _tool('X2W_MESH86_COMPILER')


def _sdk() -> Path:
    value = os.environ.get('X2W_MESH86_DXC')
    if value:
        path = Path(value)
        if path.is_dir():
            return path
    return _dxc().parent


def _compile(cache: Path, key: int, profile: str, source: Path, destination: Path) -> str:
    compiler_cache = cache / 'native'
    compiler_cache.mkdir(parents=True, exist_ok=True)
    command = [str(_compiler()), str(_sdk()), str(compiler_cache), profile, str(source), str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=180)
    if result.returncode or not destination.is_file() or not destination.stat().st_size:
        lines = [line.strip() for line in (result.stderr or result.stdout).splitlines() if line.strip()]
        reason = lines[-1] if lines else 'no diagnostic'
        stage = 'mesh' if profile != 'gfx1013-mesh86-ps' else 'pixel'
        raise Unsupported(f'slot 86 {stage} translation refused: {reason}')
    return result.stdout


def _dump(dxc: Path, stages: list[Path]) -> list[str]:
    dumps = []
    for stage in stages:
        result = subprocess.run([str(dxc), '-dumpbin', str(stage)], capture_output=True, text=True,
                                errors='replace', timeout=60)
        if result.returncode:
            lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
            raise Unsupported('slot 86 stage could not be dumped for its proof: ' +
                              (lines[-1] if lines else 'no diagnostic'))
        dumps.append(result.stdout)
    return dumps


def _heap_window(dumps: list[str]) -> tuple[int, int]:
    """Smallest resource-heap slot window covering every createHandleFromHeap read."""
    first = last = None
    reads = 0
    for dump in dumps:
        lines = mesh86_cache._function_lines(dump)
        defs = {}
        for line in lines:
            match = mesh86_cache._DEF.fullmatch(line)
            if match:
                defs[match[1]] = match[2]
        for value in defs.values():
            match = mesh86_cache._HEAP_HANDLE.fullmatch(value.partition(';')[0].strip())
            if not match:
                continue
            low, high = mesh86_cache._heap_index_range(match[1], defs)
            first = low if first is None else min(first, low)
            last = high if last is None else max(last, high)
            reads += 1
    if not reads:
        raise ValueError('the heap-buffer profile requires at least one resource-heap read')
    count = last - first + 1
    if not 1 <= count <= mesh86_cache.HEAP_WINDOW_MAX or first < 0 or \
            first > mesh86_cache.HEAP_SLOT_LIMIT - count:
        raise ValueError(f'heap reads span {first}..{last}, outside a publishable window')
    return first, count


def _mesh_plan(report: str) -> dict | None:
    """The binding plan reported by compile_dxil for a PS-less mesh stage."""
    constants, views = [], []
    for line in report.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'requires_root_constants':
            values = dict(field.split('=', 1) for field in fields[1:] if '=' in field)
            constants.append({'root_parameter': int(values['root']), 'count': int(values['count'])})
        elif fields[0] == 'requires_srv' and len(fields) >= 6:
            values = dict(field.split('=', 1) for field in fields[1:] if '=' in field)
            views.append({'shader_register': int(fields[1][1:]),
                          'root_parameter': int(values['root']), 'byte_offset': int(values['offset']),
                          'required_bytes': int(values['size']), 'kind': int(values['kind']),
                          'image_dimension': int(values['dim'])})
        elif fields[0] == 'requires_srv_stride':
            raise Unsupported('the PS-less mesh SRV table profile does not bind stride SRVs')
    if not views:
        return None
    views.sort(key=lambda entry: entry['shader_register'])
    if [entry['shader_register'] for entry in views] != list(range(len(views))):
        raise Unsupported('the PS-less mesh SRV table profile needs contiguous t0..tN-1 bindings')
    return {'constants': constants, 'views': views}


def _publish(cache: Path, key: int, mesh: Path, pixel: Path | None, flags: int,
             mesh_report: str | None = None) -> str:
    dxc = _dxc()
    srv_error = None
    if pixel is None and mesh_report:
        try:
            plan = _mesh_plan(mesh_report)
            if plan:
                mesh86_cache.publish(cache, key, mesh, None, mesh_srv_dxc=dxc, mesh_srv_plan=plan)
                return 'PS-less mesh SRV table profile'
        except (ValueError, Unsupported) as error:
            srv_error = error
    if flags & RESOURCE_HEAP:
        stages = [mesh] + ([pixel] if pixel else [])
        dumps = _dump(dxc, stages)
        try:
            mesh86_cache.publish(cache, key, mesh, pixel, texture_map_dxc=dxc)
            return 'Texture1D map profile'
        except ValueError as map_error:
            try:
                first, count = _heap_window(dumps)
            except ValueError as window_error:
                if srv_error is not None:
                    raise Unsupported(f'slot 86 heap proof refused: {window_error}; '
                                      f'mesh SRV table proof: {srv_error}; Texture1D map proof: {map_error}') from None
                raise Unsupported(f'slot 86 heap proof refused: {window_error}; '
                                  f'Texture1D map proof: {map_error}') from None
            try:
                mesh86_cache.publish(cache, key, mesh, pixel, heap_window=(first, count), heap_dxc=dxc)
            except ValueError as error:
                raise Unsupported(f'slot 86 heap-buffer {first}+{count} proof refused: {error}') from None
            return f'heap-buffer {first}+{count} profile'
    if flags & SAMPLER_HEAP:
        raise Unsupported('slot 86 root indexes only the sampler heap; no published profile accepts it')
    try:
        mesh86_cache.publish(cache, key, mesh, pixel, constants_dxc=dxc)
    except ValueError as error:
        if srv_error is not None:
            raise Unsupported(f'slot 86 root-constants proof refused: {error}; '
                              f'mesh SRV table proof: {srv_error}') from None
        raise Unsupported(f'slot 86 root-constants proof refused: {error}') from None
    return 'root-constants profile'


def translate_request(cache: Path, key: int) -> str:
    """Translate one complete request and publish its profile, or raise Unsupported."""
    cache = Path(cache)
    try:
        mesh, pixel, root, _ = mesh86_cache.load_request(cache, key)
    except (ValueError, OSError, struct.error) as error:
        raise Unsupported(str(error)) from None
    try:
        flags, _ = mesh86_cache.root_constant_layout(root)
    except (ValueError, struct.error) as error:
        raise Unsupported(str(error)) from None
    mesh_profile = 'gfx1013-container-ms-texture-heap' if flags & RESOURCE_HEAP else 'gfx1013-container-ms'
    with tempfile.TemporaryDirectory(prefix='.mesh86-translate-', dir=cache) as temporary:
        work = Path(temporary)
        mesh_path = work / 'ms.cso'
        mesh_report = _compile(cache, key, mesh_profile, cache / f'req_{key:016x}.m86', mesh_path)
        pixel_path = None
        if pixel:
            pixel_path = work / 'ps.cso'
            _compile(cache, key, 'gfx1013-mesh86-ps', cache / f'req_{key:016x}.ps86', pixel_path)
        profile = _publish(cache, key, mesh_path, pixel_path, flags, mesh_report)
    return f'published slot 86 mesh {profile}'


def request_complete(cache: Path, key: int) -> bool:
    """Whether a paired request has its ready manifest and every expected stage."""
    cache = Path(cache)
    try:
        ready = cache / f'{key:016x}.mesh86.txt'
        pixel_source = cache / f'req_{key:016x}.ps86'
        stages = [cache / f'{key:016x}.ms.cso']
        if pixel_source.is_file() and pixel_source.stat().st_size:
            stages.append(cache / f'{key:016x}.ps.cso')
        return ready.is_file() and all(stage.is_file() and stage.stat().st_size for stage in stages)
    except OSError:
        return False


def pending_keys(cache: Path, skip_failed: bool = False) -> list[int]:
    keys = []
    for marker in cache.glob('req_*.m86'):
        stem = marker.stem
        if len(stem) != 20 or not stem.startswith('req_'):
            continue
        try:
            key = int(stem[4:], 16)
        except ValueError:
            continue
        try:
            fail = cache / f'{key:016x}.fail'
            if request_complete(cache, key):
                continue
            if skip_failed and fail.is_file() and fail.stat().st_mtime >= marker.stat().st_mtime:
                continue
        except OSError:
            continue
        keys.append(key)
    return sorted(keys)


def translate_pending(cache: Path, skip_failed: bool = False) -> int:
    failures = 0
    for key in pending_keys(cache, skip_failed):
        try:
            result = translate_request(cache, key)
        except Unsupported as error:
            failures += 1
            result = f'unsupported: {error}'
            (cache / f'{key:016x}.fail').write_text(str(error) + '\n', encoding='utf-8')
        except Exception as error:  # noqa: BLE001 - one request must not stop the scan
            failures += 1
            message = f'translator error: {type(error).__name__}: {error}'
            result = message
            (cache / f'{key:016x}.fail').write_text(message + '\n', encoding='utf-8')
        print(f'{key:016x}: {result}', flush=True)
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--once', action='store_true', help='translate the pending requests and exit')
    parser.add_argument('--skip-failed', '-s', action='store_true',
                        help='skip a request whose .fail is newer than its .m86')
    parser.add_argument('--interval', type=float, default=2.0, help='seconds between watch scans')
    args = parser.parse_args(argv)
    if not args.cache.is_dir():
        parser.error(f'cache directory not found: {args.cache}')
    if args.once:
        translate_pending(args.cache, args.skip_failed)
        return 0
    first = True
    while True:
        translate_pending(args.cache, args.skip_failed and not first)
        first = False
        time.sleep(args.interval)


if __name__ == '__main__':
    raise SystemExit(main())
