"""Optional compiled extension refina._mbk_ext (Boykov-Kolmogorov max-flow, solver="mbk").

If pybind11 or a C++ compiler is missing, or the build fails, the package is installed without the extension and
solver="dinic" (pure Python + numba) keeps working; solver="mbk" then raises an ImportError.
"""
from setuptools import setup

ext_modules = []
try:
    from pybind11.setup_helpers import Pybind11Extension
    ext_modules.append(Pybind11Extension("refina._mbk_ext", ["refina/_mbk/mbk_ext.cpp"], cxx_std=14,
                                         include_dirs=["refina/_mbk"], optional=True))
except ImportError:
    pass

setup(ext_modules=ext_modules,
      package_data={"refina": ["_mbk/mbk_r.h", "_mbk/LICENSE.txt", "_mbk/UPSTREAM.txt", "_mbk/mbk_ext.cpp"]})
