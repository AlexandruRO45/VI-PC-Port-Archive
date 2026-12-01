"""Check the real indirect entry guard with a compiler and a negative control."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
source = (ROOT / 'src/startup_stubs/d3d12_draw.inl').read_text()
body = source.split('bool indirect_shader_entry(', 1)[1].split('namespace indirect_refusal_code', 1)[0]
match = re.search(r'if \((ud\.kind != Translation::root_constant.*?)\)\s*return false;', body, re.S)
assert match, 'indirect entry guard not found'
condition = match.group(1)

def run(condition):
    program = '''
struct Translation { enum Kind { root_constant, rect, d16_unorm16, desc_word3, start_instance, base_vertex, uav_word3 }; };
struct Ud { Translation::Kind kind; };
bool accepted(Ud ud) { if (CONDITION) return false; return true; }
int main() {
    return !accepted({Translation::desc_word3}) ||
        !accepted({Translation::root_constant}) || accepted({Translation::start_instance}) ||
        accepted({Translation::base_vertex}) || accepted({Translation::uav_word3});
}
'''.replace('CONDITION', condition)
    with tempfile.TemporaryDirectory() as temp:
        cpp = Path(temp) / 'check.cpp'
        binary = Path(temp) / 'check'
        cpp.write_text(program)
        subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(binary)], check=True)
        return subprocess.run([str(binary)], check=False).returncode

assert run(condition) == 0
old = condition.replace(' && ud.kind != Translation::desc_word3', '')
assert old != condition and run(old) != 0, 'negative control did not detect the defect'
assert 'ud.kind == Translation::desc_word3 ? formatted_buffers[ud.a].words[3]' in source
print('indirect descriptor word 3 guard and negative control passed')
