"""Optional native (C++) acceleration of qis.

The C++ core lives in ``native/`` at the repository root and is exposed through the pybind11
extension ``qis._native._qis_native``, built by ``pip install`` when a C++ compiler is available.
The extension is optional: without it, or when it is disabled, every function runs its original
Python implementation, and the native path is used only for inputs it covers. The native
results equal the Python ones (``src/qis/_native/tests``).

Disable the native path with the environment variable ``QIS_NATIVE=0`` or, inside a process,
with ``set_enabled(False)``.
"""
import os
from typing import Optional

try:
    from qis._native import _qis_native as ext
    Unsupported = ext.Unsupported
    _import_error: Optional[str] = None
except ImportError as e:  # extension not built: pure Python qis
    ext = None
    _import_error = str(e)

    class Unsupported(NotImplementedError):
        """raised by the native core for inputs it does not cover"""

_enabled_override: Optional[bool] = None


def available() -> bool:
    """Whether the native extension is built and importable.

    Returns:
        True when ``qis._native._qis_native`` was imported.
    """
    return ext is not None


def import_error() -> Optional[str]:
    """Why the native extension is not available.

    Returns:
        The import error message, or None when the extension is available.
    """
    return _import_error


def enabled() -> bool:
    """Whether qis functions take their native path.

    Returns:
        True when the extension is available and not disabled by ``set_enabled(False)`` or the
        environment variable ``QIS_NATIVE=0``.
    """
    if ext is None:
        return False
    if _enabled_override is not None:
        return _enabled_override
    return os.environ.get('QIS_NATIVE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def set_enabled(flag: Optional[bool]) -> None:
    """Switch the native path on or off for this process.

    Args:
        flag: True or False to force the native path on or off, None to follow the environment
            variable ``QIS_NATIVE`` again.
    """
    global _enabled_override
    _enabled_override = flag
