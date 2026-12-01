"""Mesh interfaces retain only the representations consumed by the pixel stage."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'startup'))
import gfx2hlsl as G


def main():
    pipe = object.__new__(G.MeshPipeline)
    pipe.params = list(range(9))
    pipe.flat = [4]
    pipe.f16_plain = [5, 6, 7, 8]
    pipe.ps = SimpleNamespace(attrs={**{p: {'linear'} for p in range(4)}, 4: {'flat'},
                                     **{p: {'f16'} for p in range(5, 9)}})
    pipe.vs = SimpleNamespace(exports={'pos': True}, compr_params=set())
    vertex = pipe.interface(False)
    assert vertex == pipe.interface(True)
    assert len(vertex) == 14, vertex
    assert 16 * len(vertex) * 128 == 28672
    for p in range(9):
        line = 'if (exec) { o.param%d = value; mesh_vertex = true; }' % p
        result = pipe.mesh_param_line(line)
        assert ('o.param%d' % p in result) == (p < 4), result
        assert 'mesh_vertex = true;' in result
    assert any('fparam4' in field for field in vertex)
    assert sum('hparam' in field for field in vertex) == 8
    # An attribute read both linearly and flat needs both representations.
    pipe.ps.attrs[4].add('linear')
    assert any('float4 param4 ' in field for field in pipe.interface(False))
    assert 'o.param4' in pipe.mesh_param_line(' o.param4 = value;')
    # Compressed f16 reads use paramN, while an unused compressed export is trimmed.
    pipe.vs.compr_params = {8, 9}
    pipe.f16_plain.remove(8)
    pipe.params.append(9)
    assert any('float4 param8 ' in field for field in pipe.interface(False))
    assert not any('float4 param9 ' in field for field in pipe.interface(False))
    assert 'o.param8' in pipe.mesh_param_line(' o.param8 = value;')
    assert 'o.param9' not in pipe.mesh_param_line(' o.param9 = value;')
    pipe.ps = None
    pipe.flat = []
    pipe.f16_plain = []
    assert pipe.interface(False) == ['    float4 pos : SV_Position;']
    print('mesh57 interface checks passed')


if __name__ == '__main__':
    main()
