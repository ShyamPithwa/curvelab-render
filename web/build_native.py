"""Build the pybind11 adapter with a C++17 compiler."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.deps'))
import pybind11

SRC = ROOT / 'no consecutive criteria'
compiler = shutil.which('g++') or shutil.which('clang++')
zig = ROOT / '.deps' / 'ziglang' / ('zig.exe' if os.name == 'nt' else 'zig')
if zig.exists():
    compiler_command = [str(zig), 'c++']
elif compiler:
    compiler_command = [compiler]
else:
    raise SystemExit('Install a C++17 compiler (g++ or clang++) first.')
output = Path(__file__).parent / ('approx_native' + sysconfig.get_config_var('EXT_SUFFIX'))
command = compiler_command + ['-O2', '-std=c++17', '-shared', '-I' + pybind11.get_include(),
           '-I' + sysconfig.get_path('include'), '-I' + str(SRC / 'Headers'),
           str(Path(__file__).with_name('native.cpp')),
           str(SRC / 'QR Algorithm' / 'factorizations.cpp'),
           str(SRC / 'Chebyshev Algorithm' / 'Chebyshev.cpp'),
           str(SRC / 'Arnoldi Algorithm' / 'Arnoldi_iteration.cpp'),
           str(SRC / 'Arnoldi Algorithm' / 'polynomial.cpp'),
           str(SRC / 'NLA' / 'MATRIX.cpp'), str(SRC / 'NLA' / 'NLA_FUNCTIONS.cpp'),
           '-o', str(output)]
if os.name == 'nt':
    command += [str(Path(sys.base_prefix) / 'libs' /
                    ('python' + str(sys.version_info.major) + str(sys.version_info.minor) + '.lib'))]
else:
    command.insert(1, '-fPIC')
subprocess.run(command, check=True)
print('Built', output)
