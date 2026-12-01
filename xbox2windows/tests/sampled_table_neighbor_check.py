"""Compile and run the portable sampled-table neighbor fixture."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent.parent
compiler = next((shutil.which(name) for name in ('c++', 'g++', 'clang++', 'cl.exe', 'cl')
                 if shutil.which(name)), None)
if not compiler:
    print('SKIP: no C++ compiler found')
    sys.exit(77)
with tempfile.TemporaryDirectory() as directory:
    exe = Path(directory) / ('fixture.exe' if sys.platform == 'win32' else 'fixture')
    source = root / 'tests' / 'sampled_table_neighbor.cpp'
    if Path(compiler).name.lower() in ('cl', 'cl.exe'):
        command = [compiler, '/nologo', '/EHsc', '/std:c++17', f'/I{root}', str(source), f'/Fe:{exe}']
    else:
        command = [compiler, '-std=c++17', '-I', str(root), str(source), '-o', str(exe)]
    subprocess.run(command, cwd=directory, check=True)
    subprocess.run([str(exe)], check=True)
print('PASS: sampled table neighbors')
