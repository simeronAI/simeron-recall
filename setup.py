"""Build configuration for optional portable multi-threaded C99 SIMD CPU extension (`simeron_recall._fast_cpu`).

Falls back cleanly to pure-NumPy implementations if a C compiler is unavailable.
"""
from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CCompilerError, ExecError, PlatformError

_BUILD_ERRORS = (CCompilerError, ExecError, PlatformError, OSError, ValueError)


class OptionalBuildExt(build_ext):
    """Build optional C extensions with portable flags and graceful fallback."""

    def build_extensions(self) -> None:
        compiler_type = getattr(self.compiler, "compiler_type", "")
        for ext in self.extensions:
            if compiler_type == "msvc":
                ext.extra_compile_args = ["/O2", "/W3"]
                ext.extra_link_args = []
                ext.libraries = []
            elif os.name == "nt":
                # Windows GCC/MinGW uses Win32 threads under _WIN32 (no libwinpthread needed)
                ext.extra_compile_args = ["-O3", "-std=c99", "-Wall", "-Wextra", "-D_WIN32_WINNT=0x0601"]
                ext.extra_link_args = []
                ext.libraries = []
            elif sys.platform == "darwin":
                # macOS Clang links pthreads in libSystem; passing -pthread at link time warns unused
                ext.extra_compile_args = ["-O3", "-std=c99", "-Wall", "-Wextra", "-pthread"]
                ext.extra_link_args = []
                ext.libraries = ["m"]
            else:
                ext.extra_compile_args = ["-O3", "-std=c99", "-Wall", "-Wextra", "-pthread"]
                ext.extra_link_args = ["-pthread"]
                ext.libraries = ["m"]
        super().build_extensions()

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except _BUILD_ERRORS as exc:
            warnings.warn(
                f"simeron-recall: optional C SIMD extension '{ext.name}' could not be compiled ({exc}); "
                "falling back to pure-NumPy CPU kernels.",
                RuntimeWarning,
                stacklevel=2,
            )


_DISABLE_ENV = (
    os.environ.get("SIMERON_NO_C_EXT", "").strip().lower() in ("1", "true", "yes")
    or os.environ.get("SIMERON_DISABLE_NATIVE_EXT", "").strip().lower() in ("1", "true", "yes")
)

ext_modules = []
if not _DISABLE_ENV:
    ext_modules.append(
        Extension(
            "simeron_recall._fast_cpu",
            sources=["simeron_recall/_fast_cpu.c"],
            depends=[
                "simeron_recall/_fast_cpu_kernels.h",
                "simeron_recall/_fast_cpu_lexical.h",
                "simeron_recall/_fast_cpu_build.h",
            ],
            optional=True,
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
