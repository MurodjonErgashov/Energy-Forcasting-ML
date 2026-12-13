"""macOS without Homebrew: let LightGBM use the OpenMP library that ships with scikit-learn.

Only needed if `import lightgbm` fails with "Library not loaded: @rpath/libomp.dylib".
It edits the copy of LightGBM inside this project's .venv and nothing else.
Run again if the environment is rebuilt: uv run python scripts/fix_lightgbm_mac.py
"""

import importlib.util
import subprocess
import sys
from pathlib import Path


def package_dir(name):
    return Path(importlib.util.find_spec(name).origin).parent


if sys.platform != "darwin":
    sys.exit("Only needed on macOS.")
lib = package_dir("lightgbm") / "lib" / "lib_lightgbm.dylib"
omp = package_dir("sklearn") / ".dylibs" / "libomp.dylib"
linked = subprocess.run(["otool", "-L", str(lib)], capture_output=True, text=True, check=True).stdout
if "@rpath/libomp.dylib" not in linked:
    sys.exit("Nothing to do.")
subprocess.run(["install_name_tool", "-change", "@rpath/libomp.dylib", str(omp), str(lib)], check=True)
subprocess.run(["codesign", "--force", "--sign", "-", str(lib)], check=True)
print("LightGBM now uses", omp)
