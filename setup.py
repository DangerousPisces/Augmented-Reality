from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
import os

include_dirs = [os.path.join(os.getcwd(), "include")]

# Optimized flags for ARM64/Mac
extra_compile_args = [
    '-O3', 
    '-std=c++17', 
    '-march=native', 
    '-flto',           # Link Time Optimization
    '-ffast-math',     # Critical for math-heavy loops
    '-fomit-frame-pointer',
    '-DNDEBUG'         # Disables debug assertions
]

extra_link_args = ['-flto']

ext_modules = [
    Pybind11Extension(
        "cv_utils",
        sources=["bindings.cpp"],
        include_dirs=include_dirs,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        language='c++'
    ),
]

setup(
    name="cv_utils",
    version="1.1",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)