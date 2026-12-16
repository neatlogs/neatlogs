"""Source locations of application code: path formatting and the caller lookup."""

import os
import site
import sys
import sysconfig
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_MAX_FRAMES = 256
_MAX_USER_PREFIXES = 64

_lock = threading.Lock()
_user_prefixes: Tuple[str, ...] = ()
_configured_packages_loaded = False


def code_file_path(filename: str) -> str:
    """Omit the home-directory prefix from user source paths."""
    try:
        return Path(filename).relative_to(Path.home()).as_posix()
    except (RuntimeError, ValueError):
        return filename


def capture_enabled() -> bool:
    value = os.getenv("NEATLOGS_CAPTURE_CODE_LOCATION", "")
    return value.strip().lower() not in ("0", "false", "no")


def _with_sep(path: str) -> str:
    path = os.path.normcase(os.path.abspath(path))
    return path if path.endswith(os.sep) else path + os.sep


def _longest_first(paths: Any) -> Tuple[str, ...]:
    return tuple(sorted({_with_sep(p) for p in paths if p}, key=len, reverse=True))


@lru_cache(maxsize=1)
def _install_prefixes() -> Tuple[str, ...]:
    """Directories that hold the standard library and installed distributions."""
    paths = [
        sysconfig.get_paths().get(key) for key in ("stdlib", "platstdlib", "purelib", "platlib")
    ]
    try:
        paths.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        paths.append(site.getusersitepackages())
    except Exception:
        pass
    return _longest_first(paths)


@lru_cache(maxsize=1)
def _sdk_prefixes() -> Tuple[str, ...]:
    """The neatlogs and OpenTelemetry packages, wherever they are installed."""
    paths = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    try:
        import opentelemetry.trace

        paths.append(
            os.path.dirname(os.path.dirname(os.path.abspath(opentelemetry.trace.__file__)))
        )
    except Exception:
        pass
    return _longest_first(paths)


@lru_cache(maxsize=8192)
def _is_library_file(filename: str) -> bool:
    if not filename or filename.startswith("<"):
        return True
    path = os.path.normcase(filename)
    return path.startswith(_sdk_prefixes()) or path.startswith(_install_prefixes())


def _add_user_prefix(prefix: str) -> None:
    global _user_prefixes
    with _lock:
        if prefix not in _user_prefixes and len(_user_prefixes) < _MAX_USER_PREFIXES:
            _user_prefixes = _user_prefixes + (prefix,)


def register_user_source(filename: str) -> None:
    """Mark the installed package holding ``filename`` as application code.

    Called with the files of ``@span``/``trace()`` call sites, which are always
    the application's, so an app installed into site-packages is still found.
    """
    try:
        if not _is_library_file(filename):
            return
        path = os.path.normcase(os.path.abspath(filename))
        if path.startswith(_sdk_prefixes()):
            return
        for prefix in _install_prefixes():
            if path.startswith(prefix):
                top = path[len(prefix) :].split(os.sep, 1)[0]
                if top:
                    full = prefix + top
                    _add_user_prefix(full if top.endswith(".py") else full + os.sep)
                return
    except Exception:
        pass


def _load_configured_packages() -> None:
    global _configured_packages_loaded
    if _configured_packages_loaded:
        return
    _configured_packages_loaded = True
    import importlib.util

    for name in (os.getenv("NEATLOGS_SOURCE_PACKAGES") or "").split(","):
        name = name.strip()
        if not name:
            continue
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if spec is None:
            continue
        for location in spec.submodule_search_locations or ():
            _add_user_prefix(_with_sep(location))
        if not spec.submodule_search_locations and spec.origin:
            _add_user_prefix(os.path.normcase(os.path.abspath(spec.origin)))


def is_application_file(filename: str) -> bool:
    if _user_prefixes and os.path.normcase(filename).startswith(_user_prefixes):
        return True
    return not _is_library_file(filename)


def _application_frame() -> Any:
    _load_configured_packages()
    frame = sys._getframe(1)
    for _ in range(_MAX_FRAMES):
        if frame is None or is_application_file(frame.f_code.co_filename):
            return frame
        frame = frame.f_back
    return None


def application_source_file() -> Optional[str]:
    """Absolute path of the nearest application file on the stack."""
    try:
        frame = _application_frame()
        return None if frame is None else os.path.abspath(frame.f_code.co_filename)
    except Exception:
        return None


def user_call_site() -> Optional[Dict[str, Any]]:
    """``code.*`` attributes of the nearest application frame on the stack."""
    try:
        frame = _application_frame()
        if frame is None:
            return None
        code = frame.f_code
        attrs: Dict[str, Any] = {
            "code.file.path": code_file_path(code.co_filename),
            "code.line.number": frame.f_lineno,
            "code.function.name": getattr(code, "co_qualname", code.co_name),
        }
        module = frame.f_globals.get("__name__")
        if isinstance(module, str):
            attrs["code.namespace"] = module
        return attrs
    except Exception:
        return None
