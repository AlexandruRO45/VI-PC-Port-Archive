"""Inspect slot 86 mesh requests or publish a separately validated desktop pair."""

import argparse
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixel_aot import container_image


def fnv(blob, value=1469598103934665603):
    for byte in blob:
        value = (value ^ byte) * 1099511628211 & ((1 << 64) - 1)
    return value


def request_key(*parts):
    key = fnv(b'x2w-startup-mesh-86-1')
    for part in parts:
        key = fnv(part, fnv(struct.pack('<Q', len(part)), key))
    return key


def dxil_part(data):
    if len(data) < 32 or data[:4] != b'DXBC':
        raise ValueError('expected a DXBC container')
    size, count = struct.unpack_from('<II', data, 24)
    if size != len(data) or count > (size - 32) // 4:
        raise ValueError('invalid DXBC part table')
    header = 32 + count * 4
    program = None
    for offset, in struct.iter_unpack('<I', data[32:header]):
        if not header <= offset <= size - 8:
            raise ValueError('invalid DXBC part offset')
        kind, length = struct.unpack_from('<4sI', data, offset)
        if length > size - offset - 8:
            raise ValueError('truncated DXBC part')
        if kind == b'DXIL':
            if program is not None:
                raise ValueError('duplicate DXIL part')
            program = data[offset + 8:offset + 8 + length]
    if not program:
        raise ValueError('missing DXIL program')
    return program


def desktop_stage(blob, expected):
    program = dxil_part(blob)
    if len(program) < 24:
        raise ValueError('truncated desktop DXIL program')
    version, words, magic, _, bitcode_offset, bitcode_size = struct.unpack_from('<II4sIII', program)
    start = 8 + bitcode_offset
    if (version >> 16 != expected or (version >> 4) & 15 != 6 or
            magic != b'DXIL' or words * 4 != len(program) or
            start < 24 or bitcode_size < 4 or bitcode_size > len(program) - start or
            program[start:start + 4] != b'BC\xc0\xde'):
        raise ValueError('unexpected desktop DXIL stage or bitcode')


def load_request(cache, key):
    source = cache / f'req_{key:016x}'
    ms, ps, root, stream = (source.with_suffix(suffix).read_bytes()
                            for suffix in ('.m86', '.ps86', '.root', '.stream86'))
    if request_key(ms, ps, root, stream) != key:
        raise ValueError('request key or source identity mismatch')
    container_image(dxil_part(ms), stage=13)
    if ps:
        container_image(dxil_part(ps), stage=0)
    return ms, ps, root, stream


_MESH_SRV_HANDLE = re.compile(
    r'(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandle'
    r'\(i32 57, i8 0, i32 0, i32 0, i1 false\)')
_MESH_SRV_LOAD = re.compile(
    r'%\d+ = call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32'
    r'\(i32 139, %dx\.types\.Handle (%\d+), i32 0, i32 undef, i8 1, i32 4\)')
_MESH_OUTPUT_OPS = frozenset(('groupId.i32', 'setMeshOutputCounts', 'storeVertexOutput.f32',
                              'storeVertexOutput.i32', 'emitIndices'))
_PIXEL_IO_OPS = frozenset(('loadInput.i32', 'loadInput.f32', 'storeOutput.i32', 'storeOutput.f32'))


def _dxil_calls(dump):
    for line in dump.splitlines():
        instruction = line.partition(';')[0].strip()
        if re.search(r'\b(call|invoke|callbr)\b', instruction):
            match = re.fullmatch(r'(?:(?:%\d+ = )?call \S+ @dx\.op\.([\w.]+)\(.*\))', instruction)
            if not match:
                raise ValueError('unexpected call in the single-DWORD mesh SRV profile')
            yield match[1], instruction


def prove_mesh_root_srv(mesh_dump, pixel_dump):
    # Require a single raw SRV, range ID 0, register t0, space 0 and count 1.
    # The byte width comes from the actual constant-offset DXIL load, not the
    # root signature or a user-supplied span.
    table = re.search(r'^; Resource Bindings:\n;\n; Name[^\n]*\n; [- ]+\n((?:; [^\n]+\n)*)',
                      mesh_dump, re.MULTILINE)
    rows = [line[1:].split()[1:] for line in table[1].splitlines() if line[1:].strip()] if table else []
    if rows != [['texture', 'byte', 'r/o', 'T0', 't0', '1']]:
        raise ValueError('expected exactly one non-array raw SRV at t0 space0')
    handles, loads = [], []
    for op, instruction in _dxil_calls(mesh_dump):
        if op == 'createHandle' and (match := _MESH_SRV_HANDLE.fullmatch(instruction)):
            handles.append(match[1])
        elif op == 'rawBufferLoad.i32' and (match := _MESH_SRV_LOAD.fullmatch(instruction)):
            loads.append(match[1])
        elif op not in _MESH_OUTPUT_OPS:
            raise ValueError(f'unsupported DXIL operation for the single-DWORD mesh SRV profile: {op}')
    if len(handles) != 1 or loads != handles:
        raise ValueError('expected one DWORD load from the verified SRV handle')
    if any(op not in _PIXEL_IO_OPS for op, _ in _dxil_calls(pixel_dump)):
        raise ValueError('pixel stage must not access resources in the mesh SRV profile')
    return 4


# The runtime's limits for a published heap-buffer window (mesh86_cache.inl).
HEAP_WINDOW_MAX = 64
HEAP_SLOT_LIMIT = 1 << 16

_DEF = re.compile(r'(%\d+) = (.*)')
_HEAP_HANDLE = re.compile(
    r'call %dx\.types\.Handle @dx\.op\.createHandleFromHeap\(i32 218, i32 (%\d+|\d+), i1 (false|true), i1 (?:false|true)\)')
_HEAP_ANNOTATE = re.compile(
    r'call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, %dx\.types\.Handle (%\d+), '
    r'%dx\.types\.ResourceProperties \{ i32 (\d+), i32 (\d+) \}\)')
_UMIN = re.compile(r'call i32 @dx\.op\.binary\.i32\(i32 40, i32 (%\d+), i32 (\d+)\)')
_ADD = re.compile(r'add (?:nuw )?(?:nsw )?i32 (%\d+), (\d+)')
_BUFFER_LOAD = re.compile(r'call %dx\.types\.ResRet\.\w+ @dx\.op\.bufferLoad\.\w+\(i32 68, %dx\.types\.Handle (%\d+), ')
_TYPED_BUFFER_SRV = 10  # DXIL ResourceKind TypedBuffer, without the UAV bit.
# The low byte of a typed resource's second property word is its DXIL ComponentType. The runtime binds only views
# whose format the shader reads as this type: F32, SNormF32 and UNormF32 read float formats, U32 uint, I32 int.
_READ_TYPES = {9: 'f32', 13: 'f32', 14: 'f32', 5: 'u32', 4: 'i32'}


def _function_lines(dump):
    body = re.search(r'^define void @\w+\(\) \{\n(.*?)^\}', dump, re.MULTILINE | re.DOTALL)
    if not body:
        raise ValueError('expected one DXIL entry function')
    return [line.strip() for line in body[1].splitlines() if line.strip()]


def _uses(handle, text):
    return f'%dx.types.Handle {handle},' in text or f'%dx.types.Handle {handle})' in text


def _heap_index_range(index, defs):
    """Inclusive slot range a heap index can take: a constant, or F + umin(x, C)."""
    if index.isdigit():
        return int(index), int(index)
    add = _ADD.fullmatch(defs.get(index, '').partition(';')[0].strip())
    umin = add and _UMIN.fullmatch(defs.get(add[1], '').partition(';')[0].strip())
    if not umin:
        raise ValueError(f'heap index {index} is neither a constant nor FIRST + min(x, COUNT - 1)')
    base, bound = int(add[2]), int(umin[2])
    return base, base + bound


# D3D12_SHADER_VISIBILITY values for the two desktop stages of a slot 86 pair.
VISIBILITY_ALL, VISIBILITY_PIXEL, VISIBILITY_MESH = 0, 5, 7
STAGE_VISIBILITY = {'ms': VISIBILITY_MESH, 'ps': VISIBILITY_PIXEL}


def root_constant_layout(root):
    """Root flags and (register, space, visibility) for each constants parameter."""
    if len(root) < 32 or root[:4] != b'DXBC':
        raise ValueError('expected a DXBC root signature')
    parts = struct.unpack_from('<I', root, 28)[0]
    if parts > (len(root) - 32) // 4:
        raise ValueError('invalid root signature part table')
    for index in range(parts):
        offset = struct.unpack_from('<I', root, 32 + 4 * index)[0]
        if offset > len(root) - 8 or root[offset:offset + 4] != b'RTS0':
            continue
        size = struct.unpack_from('<I', root, offset + 4)[0]
        body = root[offset + 8:offset + 8 + size]
        if len(body) < 24:
            raise ValueError('truncated root signature')
        _, count, params, _, _, flags = struct.unpack_from('<6I', body)
        if params > len(body) or count > (len(body) - params) // 12:
            raise ValueError('invalid root parameter table')
        registers = set()
        for parameter in range(count):
            kind, visibility, payload = struct.unpack_from('<3I', body, params + 12 * parameter)
            if kind == 1:  # D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
                if payload > len(body) - 12:
                    raise ValueError('invalid root constants parameter')
                register, space, _ = struct.unpack_from('<3I', body, payload)
                registers.add((register, space, visibility))
        return flags, registers
    raise ValueError('root signature has no RTS0 part')


# The nine D3D12 root parameter types. The serialized RTS0 body uses version-2
# offsets: a descriptor table payload holds (range count, range table offset)
# and each D3D12_DESCRIPTOR_RANGE1 is six DWORDs.
ROOT_DESCRIPTOR_TABLE, ROOT_CONSTANTS, ROOT_CBV, ROOT_SRV, ROOT_UAV = 0, 1, 2, 3, 4


def root_parameters(root):
    """Flags and every root parameter, with descriptor-table ranges resolved."""
    if len(root) < 32 or root[:4] != b'DXBC':
        raise ValueError('expected a DXBC root signature')
    parts = struct.unpack_from('<I', root, 28)[0]
    if parts > (len(root) - 32) // 4:
        raise ValueError('invalid root signature part table')
    for index in range(parts):
        offset = struct.unpack_from('<I', root, 32 + 4 * index)[0]
        if offset > len(root) - 8 or root[offset:offset + 4] != b'RTS0':
            continue
        size = struct.unpack_from('<I', root, offset + 4)[0]
        body = root[offset + 8:offset + 8 + size]
        if len(body) < 24:
            raise ValueError('truncated root signature')
        version, count, params, _, _, flags = struct.unpack_from('<6I', body)
        if version not in (1, 2) or params > len(body) or count > (len(body) - params) // 12:
            raise ValueError('invalid root parameter table')
        result = []
        for parameter in range(count):
            kind, visibility, payload = struct.unpack_from('<3I', body, params + 12 * parameter)
            entry = {'type': kind, 'visibility': visibility, 'register': 0, 'space': 0, 'count': 0, 'ranges': []}
            if kind == ROOT_DESCRIPTOR_TABLE:
                if payload > len(body) - 8:
                    raise ValueError('invalid descriptor table parameter')
                ranges, ranges_offset = struct.unpack_from('<2I', body, payload)
                stride = 24 if version == 2 else 20
                if ranges > 4096 or ranges_offset > len(body) or ranges > (len(body) - ranges_offset) // stride:
                    raise ValueError('invalid descriptor range table')
                for index in range(ranges):
                    if version == 2:
                        range_type, descriptors, register, space, range_flags, start = struct.unpack_from(
                            '<6I', body, ranges_offset + 24 * index)
                    else:
                        range_type, descriptors, register, space, start = struct.unpack_from(
                            '<5I', body, ranges_offset + 20 * index)
                        range_flags = 0
                    entry['ranges'].append({'type': range_type, 'count': descriptors, 'register': register,
                                            'space': space, 'flags': range_flags, 'start': start})
            elif kind == ROOT_CONSTANTS:
                if payload > len(body) - 12:
                    raise ValueError('invalid root constants parameter')
                entry['register'], entry['space'], entry['count'] = struct.unpack_from('<3I', body, payload)
            elif kind in (ROOT_CBV, ROOT_SRV, ROOT_UAV):
                if payload > len(body) - (12 if version == 2 else 8):
                    raise ValueError('invalid root descriptor parameter')
                if version == 2:
                    entry['register'], entry['space'], _ = struct.unpack_from('<3I', body, payload)
                else:
                    entry['register'], entry['space'] = struct.unpack_from('<2I', body, payload)
            else:
                raise ValueError(f'unsupported root parameter type {kind}')
            result.append(entry)
        return flags, result
    raise ValueError('root signature has no RTS0 part')


MESH_SRV_TABLE_LIMIT = 1 << 20  # 32 KiB of 32-byte records, the runtime's bound.


def _table_span(table, byte_offset):
    """The descriptor index and SRV range covering a table byte offset.

    Slot 86 titles also read records past the declared range ends: a root
    descriptor table is a pointer into a descriptor heap, and the guest shader
    can address a neighbouring record.  Such a record has no declared SRV
    range, so the range is None and the runtime must resolve it to a valid
    view before the draw is allowed."""
    if byte_offset % 32:
        raise ValueError('a mesh SRV table record must start on a 32-byte boundary')
    descriptor = byte_offset // 32
    if descriptor >= MESH_SRV_TABLE_LIMIT:
        raise ValueError('a mesh SRV table record is outside the runtime bound')
    if not any(entry['type'] == 0 for entry in table['ranges']):
        raise ValueError('a mesh SRV table parameter declares no SRV range')
    position = 0
    for entry in table['ranges']:
        start = entry['start'] if entry['start'] != 0xffffffff else position
        if start + entry['count'] > descriptor and start <= descriptor:
            if entry['type'] != 0:
                raise ValueError('a mesh SRV table record is not in an SRV range')
            return descriptor, entry
        position = start + entry['count']
    return descriptor, None


_RESOURCE_BINDINGS = re.compile(
    r'^; Resource Bindings:\n;\n; Name[^\n]*\n; [- ]+\n((?:; [^\n]+\n)*)', re.MULTILINE)
_HANDLE_BINDING = re.compile(
    r'call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\(i32 217,\s*'
    r'%dx\.types\.ResBind\s*(?:\{\s*i32 (\d+),\s*i32 (\d+),\s*i32 (\d+),\s*i8 (\d+)\s*\}|zeroinitializer),'
    r'\s*i32 (\d+),\s*i1 false\)', re.DOTALL)
_LEGACY_SRV_HANDLE = re.compile(
    r'call %dx\.types\.Handle @dx\.op\.createHandle\(i32 57, i8 0, i32 (\d+), i32 0, i1 false\)')


def _binding_rows(dump):
    table = _RESOURCE_BINDINGS.search(dump)
    if not table:
        raise ValueError('expected a DXIL resource bindings table')
    rows = []
    for line in table[1].splitlines():
        fields = line[1:].split()
        if not fields:
            continue
        if len(fields) < 6:
            raise ValueError('truncated DXIL resource binding row')
        rows.append(fields[-6:])  # Type, Format, Dim, ID, HLSL Bind, Count; the name is optional.
    return rows


def prove_mesh_srv_table(mesh_dump, views):
    """Prove a PS-less mesh stage whose buffer SRVs are root descriptors or
    descriptor-table records. ``plan`` maps each desktop tN to the guest root
    parameter and table byte offset that the translator read it from."""
    if any('createHandleFromHeap' in line.partition(';')[0] for line in _function_lines(mesh_dump)):
        raise ValueError('the PS-less mesh SRV table profile excludes direct heap reads')
    rows = _binding_rows(mesh_dump)
    srvs = [row for row in rows if row[4].startswith('t')]
    others = [row for row in rows if not row[4].startswith('t')]
    if others not in ([], [['cbuffer', 'NA', 'NA', 'CB0', 'cb0', '1']]):
        raise ValueError('the PS-less mesh SRV table profile binds only buffer SRVs')
    if not srvs:
        raise ValueError('the PS-less mesh SRV table profile requires at least one SRV')
    for index, row in enumerate(srvs):
        if row[:3] != ['texture', 'byte', 'r/o'] or row[4] != f't{index}' or row[5] != '1':
            raise ValueError('the PS-less mesh SRV table profile requires t0..tN-1 byte SRVs')
    if len(views) != len(srvs):
        raise ValueError('the mesh SRV plan does not cover every desktop SRV')
    seen = set()
    binds = {}
    legacy = [int(match[1]) for match in _LEGACY_SRV_HANDLE.finditer(mesh_dump)]
    for match in _HANDLE_BINDING.finditer(mesh_dump):
        groups = match.groups()
        lower, upper, space, flags, index = (int(value) if value is not None else 0 for value in groups)
        if flags == 2 and lower == 0 and upper == 0 and index == 0:
            continue  # cb0's CBuffer handle
        if lower != upper or space != 0 or flags != 0 or index != lower:
            raise ValueError('a desktop SRV handle does not name one tN in space0')
        binds.setdefault(lower, 0)
        binds[lower] += 1
    if legacy:
        # A version-1 root signature lowers one root SRV to the legacy
        # createHandle(rangeId=0) form.  Only a single root SRV is accepted
        # through this form; every table binding uses createHandleFromBinding.
        if len(srvs) != 1 or legacy != [0] or binds:
            raise ValueError('the legacy desktop SRV handle does not match the resource bindings')
    elif set(binds) != set(range(len(srvs))):
        raise ValueError('the desktop SRV handles do not match the resource bindings')
    for index, entry in enumerate(views):
        if entry['shader_register'] != index:
            raise ValueError('the mesh SRV plan registers must be t0..tN-1')
        if entry['kind'] not in (0, 4, 10, 18, 26):
            raise ValueError(f"unsupported PS-less mesh SRV kind {entry['kind']}")
        if not 1 <= entry['required_bytes'] <= 1 << 20:
            raise ValueError('a mesh SRV extent is outside the runtime bound')
        seen.add(entry['root_parameter'])
    return srvs


def mesh_srv_plan_text(views):
    """The canonical plan lines stored below a profile-6 marker."""
    lines = []
    for entry in views:
        lines.append(f"srv {entry['shader_register']} {entry['root_parameter']} {entry['byte_offset']} "
                     f"{entry['required_bytes']} {entry['kind']} {entry['image_dimension']}")
    return lines


def parse_mesh_srv_plan(path):
    """Read the constant and srv lines accepted by the profile-6 publisher."""
    constants, views = [], []
    for number, line in enumerate(Path(path).read_text(encoding='ascii').splitlines(), 1):
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if fields[0] == 'constant' and len(fields) == 3:
            constants.append({'root_parameter': int(fields[1]), 'count': int(fields[2])})
        elif fields[0] == 'srv' and len(fields) == 7:
            views.append({'shader_register': int(fields[1]), 'root_parameter': int(fields[2]),
                          'byte_offset': int(fields[3]), 'required_bytes': int(fields[4]),
                          'kind': int(fields[5]), 'image_dimension': int(fields[6])})
        else:
            raise ValueError(f'unsupported mesh SRV plan line {number}: {line}')
    return {'constants': constants, 'views': views}


def mesh_srv_plan_lines(plan):
    lines = [f"constant {entry['root_parameter']} {entry['count']}" for entry in plan['constants']]
    lines.extend(mesh_srv_plan_text(plan['views']))
    return lines


_BINDING_ROW = re.compile(r';\s*(\S+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\d+)\s*')
_CBUFFER_BIND = re.compile(r'cb(\d+)(?:,space(\d+))?')


def prove_constants_only(stage_dumps, constants, *, allow_heap_reads=True, mesh_texture_map=False):
    """Prove bindings against the root constants visible to each stage."""
    for visibility, dump in stage_dumps:
        visible = {(register, space) for register, space, shown in constants if shown in (VISIBILITY_ALL, visibility)}
        if not allow_heap_reads and any('@dx.op.createHandleFromHeap' in line.partition(';')[0]
                                        for line in _function_lines(dump)):
            raise ValueError('the root constants profile excludes resource and sampler heap reads')
        table = re.search(r'^; Resource Bindings:\n;\n; Name[^\n]*\n; [- ]+\n((?:; [^\n]+\n)*)', dump, re.MULTILINE)
        if not table:
            raise ValueError('expected a DXIL resource bindings table')
        for line in table[1].splitlines():
            if not line[1:].strip():
                continue
            row = _BINDING_ROW.fullmatch(line)
            if mesh_texture_map and visibility == VISIBILITY_MESH and line[1:].split()[1:] == [
                    'texture', 'byte', 'r/o', 'T0', 't0,space1', '1']:
                continue
            bind = row and _CBUFFER_BIND.fullmatch(row[3])
            if not row or row[2] != 'cbuffer' or not bind or row[4] != '1' or \
                    (int(bind[1]), int(bind[2] or 0)) not in visible:
                raise ValueError(f'a stage binds a resource outside the root constants: {line[1:].strip()}')


def prove_heap_buffer_window(dumps, first, count):
    """Every resource-heap handle is a typed buffer SRV of one read type, read with BufferLoad at a slot inside the
    window. Returns (first, count, read type)."""
    if not 1 <= count <= HEAP_WINDOW_MAX or not 0 <= first <= HEAP_SLOT_LIMIT - count:
        raise ValueError(f'heap window {first}+{count} is outside the runtime limits')
    handles = 0
    read_types = set()
    for dump in dumps:
        lines = _function_lines(dump)
        defs = {}
        for line in lines:
            if match := _DEF.fullmatch(line):
                defs[match[1]] = match[2]
        annotated = []
        for name, value in defs.items():
            instruction = value.partition(';')[0].strip()
            if heap := _HEAP_HANDLE.fullmatch(instruction):
                if heap[2] != 'false':
                    raise ValueError('sampler-heap indexing is outside the heap-buffer profile')
                low, high = _heap_index_range(heap[1], defs)
                if low < first or high >= first + count:
                    raise ValueError(f'heap index range {low}..{high} leaves the window {first}+{count}')
                uses = [line for line in lines if _uses(name, line)]
                note = _DEF.fullmatch(uses[0]) if len(uses) == 1 else None
                props = note and _HEAP_ANNOTATE.fullmatch(note[2].partition(';')[0].strip())
                if not props or int(props[2]) != _TYPED_BUFFER_SRV or 'resource: TypedBuffer<' not in note[2]:
                    raise ValueError('a heap handle must be annotated once as a typed buffer SRV')
                read_type = _READ_TYPES.get(int(props[3]) & 0xff)
                if not read_type:
                    raise ValueError('a heap typed buffer must be read as 32-bit float, uint or int')
                read_types.add(read_type)
                annotated.append(note[1])
                handles += 1
            elif 'createHandleFromHeap' in instruction:
                raise ValueError('unexpected createHandleFromHeap form')
        for handle in annotated:
            for line in lines:
                if _uses(handle, line):
                    load = _DEF.fullmatch(line)
                    if not load or not _BUFFER_LOAD.match(load[2]):
                        raise ValueError('a heap typed buffer may only be read with BufferLoad')
    if not handles:
        raise ValueError('the heap-buffer profile requires at least one resource-heap read')
    if len(read_types) != 1:
        raise ValueError(f'the heap reads mix read types {sorted(read_types)}; a window has one')
    return first, count, read_types.pop()


def prove_texture1d_map(mesh, pixel, constants):
    """The Texture1D-only profile consumes the index at byte zero of each
    16-byte record. The other three DWORDs are reserved by this profile."""
    prove_constants_only([(VISIBILITY_MESH, mesh), (VISIBILITY_PIXEL, pixel)], constants, mesh_texture_map=True)
    if any('createHandleFromHeap' in line for line in _function_lines(pixel)):
        raise ValueError('the pixel shader cannot index the Texture1D heap')
    lines = [line.partition(';')[0].strip() for line in _function_lines(mesh)]
    defs = dict(re.findall(r'^(%[\w.]+) = (.*)$', '\n'.join(lines), re.MULTILINE))
    binding = ('call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, '
               '%dx.types.ResBind { i32 0, i32 0, i32 1, i8 0 }, i32 0, i1 false)')
    maps = [reg for reg, value in defs.items() if value == binding]
    if len(maps) != 1:
        raise ValueError('expected one Texture1D map SRV at t0 space1')
    annotate = (r'call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, %dx\.types\.Handle '
                r'(%[\w.]+), %dx\.types\.ResourceProperties \{ i32 (\d+), i32 (\d+) \}\)')
    raw_maps = [reg for reg, value in defs.items()
                if (match := re.fullmatch(annotate, value)) and match.groups() == (maps[0], '11', '0')]
    if len(raw_maps) != 1:
        raise ValueError('the Texture1D map must be a raw buffer SRV')
    raw_map = raw_maps[0]
    slots = set()

    def aligned(index, depth=0):
        if re.fullmatch(r'-?\d+', index):
            return int(index) % 16 == 0
        if depth >= 4:
            return False
        value = defs.get(index, '')
        if re.fullmatch(r'shl (?:nuw )?(?:nsw )?i32 (?:%[\w.]+|\d+), (?:[4-9]|[12]\d|3[01])', value):
            return True
        offset = re.fullmatch(r'add (?:nuw )?(?:nsw )?i32 (%[\w.]+), (-?\d+)', value)
        if offset:
            return aligned(offset[1], depth+1) and aligned(offset[2], depth+1)
        select = re.fullmatch(r'select i1 %[\w.]+, i32 (%[\w.]+|\d+), i32 (%[\w.]+|\d+)', value)
        return bool(select and all(aligned(arm, depth+1) for arm in select.groups()))

    for name, value in defs.items():
        if _uses(raw_map, value):
            load = re.fullmatch(r'call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32\(i32 139, '
                                rf'%dx\.types\.Handle {re.escape(raw_map)}, i32 (%[\w.]+|\d+), '
                                r'i32 undef, i8 (?:1|15), i32 4\)', value)
            if not load:
                if value.startswith('call %dx.types.Dimensions @dx.op.getDimensions('):
                    continue
                raise ValueError('unexpected Texture1D map access')
            if not aligned(load[1]):
                raise ValueError('the Texture1D map index must address a 16-byte record')
            for line in lines:
                if not re.search(rf'(?<![\w.]){re.escape(name)}(?![\w.])', line.partition(' = ')[2]):
                    continue
                match = re.fullmatch(r'(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 '
                                     + re.escape(name) + r', 0', line)
                if not match:
                    raise ValueError('the Texture1D profile cannot read metadata DWORDs 1 through 3')
                slots.add(match[1])
    reads = 0
    for name, value in defs.items():
        if 'createHandleFromHeap' not in value:
            continue
        heap = re.fullmatch(r'call %dx\.types\.Handle @dx\.op\.createHandleFromHeap\(i32 218, i32 (%[\w.]+), '
                            r'i1 false, i1 (?:true|false)\)', value)
        if not heap or heap[1] not in slots:
            raise ValueError('a direct heap index must come from the Texture1D map')
        uses = [line for line in lines if _uses(name, line)]
        note = re.fullmatch(r'(%[\w.]+) = (.*)', uses[0]) if len(uses) == 1 else None
        props = note and re.fullmatch(annotate, note[2])
        if not props or props[2] != '1' or _READ_TYPES.get(int(props[3]) & 0xff) != 'f32':
            raise ValueError('expected one float Texture1D SRV annotation')
        if any(not re.match(r'%[\w.]+ = call %dx\.types\.ResRet\.f32 @dx\.op\.textureLoad\.f32\(',
                            line) for line in lines if _uses(note[1], line)):
            raise ValueError('the mapped Texture1D SRV may only be used for TextureLoad')
        reads += 1
    if not reads:
        raise ValueError('the profile requires a mapped Texture1D load')


def publish(cache, key, ms_path, ps_path, *, srv_dxc=None, mesh_srv_dxc=None, mesh_srv_plan=None,
            heap_window=None, heap_dxc=None, constants_dxc=None, texture_map_dxc=None):
    _, ps_source, root, _ = load_request(cache, key)
    if mesh_srv_dxc and ps_path:
        raise ValueError('the PS-less mesh SRV table profile has no pixel stage')
    if bool(ps_source) != bool(ps_path):
        raise ValueError('desktop pixel-stage presence must match the input stream')
    ms = ms_path.read_bytes()
    ps = ps_path.read_bytes() if ps_path else b''
    desktop_stage(ms, 13)
    if ps:
        desktop_stage(ps, 0)
    if max(len(ms), len(ps)) > 1 << 20:
        raise ValueError('desktop shader exceeds the runtime size bound')
    stem = cache / f'{key:016x}'
    ready = stem.with_suffix('.mesh86.txt')
    hashes = f'{key:016x} {fnv(ms):016x} {(fnv(ps) if ps else 0):016x}'
    manifest = f'x2w-mesh86 1 {hashes}\n'
    if sum(bool(dxc) for dxc in (srv_dxc, mesh_srv_dxc, heap_dxc, constants_dxc, texture_map_dxc)) > 1:
        raise ValueError('select one DXC proof profile')
    if (heap_window is None) != (heap_dxc is None):
        raise ValueError('the heap-buffer profile requires DXC and a slot window')
    if (srv_dxc or texture_map_dxc) and not ps:
        raise ValueError('the mesh SRV profile requires a pixel stage')
    if bool(mesh_srv_dxc) != bool(mesh_srv_plan):
        raise ValueError('the PS-less mesh SRV table profile requires DXC and a binding plan')
    with tempfile.TemporaryDirectory(prefix='.mesh86-', dir=cache) as temp:
        work = Path(temp)
        (work / 'ms').write_bytes(ms)
        if ps:
            (work / 'ps').write_bytes(ps)
        dxc = srv_dxc or mesh_srv_dxc or heap_dxc or constants_dxc or texture_map_dxc
        if dxc:
            # Dump the same bytes that will be published, even if the source paths change.
            stages = ('ms', 'ps') if ps else ('ms',)
            dumps = [subprocess.run([dxc, '-dumpbin', work / stage], check=True,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30).stdout
                     for stage in stages]
        if srv_dxc:
            extent = prove_mesh_root_srv(*dumps)
            manifest = f'x2w-mesh86 2 {hashes} srv 0 0 {extent}\n'
        elif mesh_srv_dxc:
            flags, parameters = root_parameters(root)
            for entry in mesh_srv_plan['constants']:
                if entry['root_parameter'] >= len(parameters):
                    raise ValueError('the mesh SRV plan names a missing root parameter')
                parameter = parameters[entry['root_parameter']]
                if parameter['type'] != ROOT_CONSTANTS or parameter['count'] != entry['count']:
                    raise ValueError('a mesh SRV plan constant block disagrees with the root signature')
            for entry in mesh_srv_plan['views']:
                if entry['root_parameter'] >= len(parameters):
                    raise ValueError('the mesh SRV plan names a missing root parameter')
                parameter = parameters[entry['root_parameter']]
                if parameter['type'] == ROOT_DESCRIPTOR_TABLE:
                    _table_span(parameter, entry['byte_offset'])
                elif parameter['type'] == ROOT_SRV:
                    if entry['byte_offset']:
                        raise ValueError('a root SRV plan entry has a table offset')
                else:
                    raise ValueError('the mesh SRV plan names a non-SRV root parameter')
            prove_mesh_srv_table(dumps[0], mesh_srv_plan['views'])
            lines = [f'x2w-mesh86 6 {hashes}']
            lines.extend(mesh_srv_plan_lines(mesh_srv_plan))
            manifest = '\n'.join(lines) + '\n'
        elif heap_dxc:
            first, count, read_type = prove_heap_buffer_window(dumps, *heap_window)
            _, constants = root_constant_layout(root)
            prove_constants_only(zip((STAGE_VISIBILITY[stage] for stage in stages), dumps), constants)
            manifest = f'x2w-mesh86 3 {hashes} heap-buffer {first} {count} {read_type} constants-only\n'
        elif texture_map_dxc:
            flags, constants = root_constant_layout(root)
            if not flags & 0x400:
                raise ValueError('the Texture1D profile requires direct resource heap indexing')
            prove_texture1d_map(*dumps, constants)
            manifest = f'x2w-mesh86 5 {hashes}\n'
        elif constants_dxc:
            flags, constants = root_constant_layout(root)
            if flags & 0xc00:  # D3D12 directly indexed resource and sampler heaps.
                raise ValueError('the root constants profile requires a root without direct heap indexing')
            prove_constants_only(zip((STAGE_VISIBILITY[stage] for stage in stages), dumps), constants,
                                 allow_heap_reads=False)
            manifest = f'x2w-mesh86 4 {hashes}\n'
        (work / 'marker').write_bytes(manifest.encode('ascii'))
        ready.unlink(missing_ok=True)
        (work / 'ms').replace(stem.with_suffix('.ms.cso'))
        if ps:
            (work / 'ps').replace(stem.with_suffix('.ps.cso'))
        (work / 'marker').replace(ready)


def _require_file(path: Path, option: str) -> None:
    if path.is_dir():
        raise IsADirectoryError(f'{option} must be a regular file, not a directory: {path}')
    if not path.is_file():
        raise FileNotFoundError(f'{option} file not found: {path}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('key', type=lambda text: int(text, 16))
    parser.add_argument('--mesh', type=Path, help='desktop MS DXIL verified against the captured input')
    parser.add_argument('--pixel', type=Path, help='desktop PS DXIL when the captured input has a pixel stage')
    parser.add_argument('--prove-root-srv', type=Path, metavar='DXC',
                        help='use DXC to verify the bounded single-DWORD mesh root SRV profile')
    parser.add_argument('--prove-mesh-srv-table', type=Path, metavar='DXC',
                        help='use DXC to verify a PS-less mesh whose buffer SRVs come from the root')
    parser.add_argument('--mesh-srv-plan', type=Path,
                        help='binding plan for --prove-mesh-srv-table')
    parser.add_argument('--prove-root-constants', type=Path, metavar='DXC',
                        help='use DXC to verify that both stages only use root constants')
    parser.add_argument('--prove-texture1d-map', type=Path, metavar='DXC',
                        help='verify that heap reads use only the index from the Texture1D map')
    parser.add_argument('--heap-buffer', nargs=2, type=int, metavar=('FIRST', 'COUNT'),
                        help='publish for a root that indexes the resource heap: the stages read typed buffer SRVs '
                             'only, at slots inside [FIRST, FIRST + COUNT)')
    parser.add_argument('--dxc', type=Path, help='DXC used to verify the --heap-buffer profile')
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.key < (1 << 64):
            raise ValueError(f'request key out of 64-bit range: {args.key:#x}')
        if not args.cache.is_dir():
            raise NotADirectoryError(f'cache directory not found: {args.cache}')
        if args.mesh is not None:
            _require_file(args.mesh, '--mesh')
            if args.pixel is not None:
                _require_file(args.pixel, '--pixel')
            if args.prove_root_srv is not None:
                _require_file(args.prove_root_srv, '--prove-root-srv')
            if args.prove_mesh_srv_table is not None:
                _require_file(args.prove_mesh_srv_table, '--prove-mesh-srv-table')
            if args.mesh_srv_plan is not None:
                _require_file(args.mesh_srv_plan, '--mesh-srv-plan')
            if args.prove_root_constants is not None:
                _require_file(args.prove_root_constants, '--prove-root-constants')
            if args.prove_texture1d_map is not None:
                _require_file(args.prove_texture1d_map, '--prove-texture1d-map')
            if (args.heap_buffer is None) != (args.dxc is None):
                raise ValueError('--heap-buffer and --dxc go together')
            if (args.prove_mesh_srv_table is None) != (args.mesh_srv_plan is None):
                raise ValueError('--prove-mesh-srv-table and --mesh-srv-plan go together')
            if args.dxc is not None:
                _require_file(args.dxc, '--dxc')
            publish(args.cache, args.key, args.mesh, args.pixel, srv_dxc=args.prove_root_srv,
                    mesh_srv_dxc=args.prove_mesh_srv_table,
                    mesh_srv_plan=parse_mesh_srv_plan(args.mesh_srv_plan) if args.mesh_srv_plan else None,
                    heap_window=tuple(args.heap_buffer) if args.heap_buffer else None, heap_dxc=args.dxc,
                    constants_dxc=args.prove_root_constants, texture_map_dxc=args.prove_texture1d_map)
            print(f'{args.key:016x}: published desktop stages')
        else:
            if args.pixel or args.prove_root_srv or args.prove_mesh_srv_table or args.mesh_srv_plan or \
                    args.prove_root_constants or args.prove_texture1d_map or args.heap_buffer or args.dxc:
                raise ValueError('desktop stage and proof options require --mesh')
            ms, ps, root, stream = load_request(args.cache, args.key)
            print(f'{args.key:016x}: MS {len(ms)}, PS {len(ps)}, root {len(root)}, stream {len(stream)} bytes')
    except (ValueError, OSError, struct.error, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
