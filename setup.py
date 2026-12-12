"""Reject private package configuration in source and wheel builds.

Project metadata remains in pyproject.toml. The same stdlib-only content check
also runs on final archives in the publishing workflow, independently of Git's
index flags. No configuration values are logged or silently replaced.
"""

import os
import runpy
import warnings
from pathlib import Path

from setuptools import setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


ROOT = Path(__file__).resolve().parent
validate_configuration = runpy.run_path(str(ROOT / ".github/scripts/release_guard.py"))[
    "validate_package_configuration"
]


def validate_tree(package: Path) -> None:
    """Check source and staged YAML, including files ignored by Git or left by a build."""
    validate_configuration([
        (path.relative_to(package).as_posix(), path.read_bytes())
        for path in sorted(package.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}
    ])


class CheckedBuildPy(build_py):
    """Validate before copying source and again before the wheel is assembled."""

    def run(self):
        validate_tree(ROOT / "src/qis")
        super().run()
        if not self.editable_mode:
            validate_tree(Path(self.build_lib) / "qis")


class CheckedSdist(sdist):
    """Validate both the source and the release tree that becomes the sdist."""

    def run(self):
        validate_tree(ROOT / "src/qis")
        super().run()

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        validate_tree(Path(base_dir) / "src/qis")


def native_extensions() -> list:
    """The optional C++ extension qis._native._qis_native (core in native/, bindings in
    src/qis/_native/_bindings.cpp). Skipped when pybind11 is missing or QIS_BUILD_NATIVE=0: qis
    then runs its pure Python implementation."""
    if os.environ.get("QIS_BUILD_NATIVE", "1").strip().lower() in ("0", "false", "no", "off"):
        return []
    try:
        from pybind11.setup_helpers import Pybind11Extension
    except ImportError:
        warnings.warn("pybind11 is not installed: building qis without its native extension")
        return []
    sources = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "native/src").glob("*.cpp"))
    return [Pybind11Extension("qis._native._qis_native",
                              sources=sources + ["src/qis/_native/_bindings.cpp"],
                              include_dirs=["native/include"],
                              cxx_std=17)]


class OptionalBuildExt(build_ext):
    """Build the native extension when a compiler is available; a failure leaves pure Python qis."""

    def run(self):
        try:
            super().run()
        except Exception as e:  # no compiler, missing headers ...
            warnings.warn(f"qis native extension not built ({e}): using pure Python qis")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:
            warnings.warn(f"qis native extension {ext.name} not built ({e}): using pure Python qis")


if __name__ == "__main__":
    setup(cmdclass={"build_py": CheckedBuildPy, "sdist": CheckedSdist,
                    "build_ext": OptionalBuildExt},
          ext_modules=native_extensions())
