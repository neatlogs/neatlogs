"""Source locations of application code: path formatting and the caller lookup."""

import os
import site
import sys
import sysconfig
import threading
from functools import lru_cache
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple

from .vcs import REVISION, auto_detect_enabled, files_in_commit, read_checkout

FILE_PATH = "code.file.path"
# The commit that holds the file at that path. Absent when not known.
FILE_REVISION = "neatlogs.code.file.revision"

_PATH_KEYS = (FILE_PATH, "neatlogs.code.file.path", "code.filepath")
_NAMESPACE_KEYS = ("code.namespace", "neatlogs.code.namespace")
_PROJECT_FILES = ("pyproject.toml", "setup.py", "requirements.txt", "Pipfile")
_MAX_FRAMES = 256
_MAX_SOURCE_FILES = 8192
_MAX_USER_PREFIXES = 64

_lock = threading.Lock()
_checkouts: Dict[str, str] = {}  # commit to a folder where it is checked out
_committed: Dict[Tuple[str, str], bool] = {}  # (commit, path)
_user_prefixes: Tuple[str, ...] = ()
_configured_packages_loaded = False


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


def _inside(path: str, folder: str) -> Optional[str]:
    prefix = _with_sep(folder)
    if not os.path.normcase(path).startswith(prefix):
        return None
    return path[len(prefix) :].replace(os.sep, "/")


def _project_folder(path: str) -> Optional[str]:
    """The outermost folder with a project file, below the home and root folders."""
    home = os.path.normcase(os.path.expanduser("~"))
    found = None
    folder = os.path.dirname(path)
    while folder != os.path.dirname(folder) and os.path.normcase(folder) != home:
        if any(os.path.isfile(os.path.join(folder, name)) for name in _PROJECT_FILES):
            found = folder
        folder = os.path.dirname(folder)
    return found


def _import_root(path: str) -> Optional[str]:
    roots = [os.path.abspath(entry) for entry in sys.path if isinstance(entry, str)]
    roots = [r for r in roots if r != os.path.dirname(r) and _inside(path, r) is not None]
    return max(roots, key=len, default=None)


@lru_cache(maxsize=_MAX_SOURCE_FILES)
def source_file_attributes(filename: str) -> Mapping[str, str]:
    """Where an application file is in its repository, never its absolute path.

    Without a repository the path starts at the application's own folder, and
    nothing confirms it.
    """
    path = os.path.abspath(filename)
    for prefix in _install_prefixes():
        installed = _inside(path, prefix)
        if installed is not None:
            return {FILE_PATH: installed}
    checkout = read_checkout(path) if auto_detect_enabled(os.environ) else None
    if checkout:
        attrs = {FILE_PATH: checkout.source_path}
        if checkout.tracks_source:
            attrs[FILE_REVISION] = checkout.attributes[REVISION]
            _checkouts.setdefault(checkout.attributes[REVISION], checkout.root)
        return attrs
    folder = _project_folder(path) or _import_root(path) or os.path.dirname(path)
    return {FILE_PATH: _inside(path, folder) or os.path.basename(path)}


def _is_absolute(value: str) -> bool:
    return value.startswith(("/", "\\", "~", "file:")) or value[1:2] == ":"


def without_absolute_paths(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Span attributes whose source locations, whoever set them, are safe to export."""
    unsafe = {
        key
        for key in _PATH_KEYS + _NAMESPACE_KEYS
        if isinstance(attributes.get(key), str)
        and (_is_absolute(attributes[key]) or ".." in attributes[key].replace("\\", "/").split("/"))
    }
    if not unsafe:
        return attributes
    cleaned = {key: value for key, value in attributes.items() if key not in unsafe}
    for key in unsafe.intersection(_PATH_KEYS):
        if os.path.isabs(attributes[key]):
            cleaned[key] = source_file_attributes(attributes[key])[FILE_PATH]
    return cleaned


def confirm_source_files(spans: Iterable[Tuple[Dict[str, Any], Any]]) -> None:
    """Keep a file's revision only when it is the exported commit and holds the file.

    ``spans`` pairs the attributes of each span with the commit on its resource.
    Runs git at most once per batch with new files, on the exporting thread.
    """
    claims = []
    unknown: Dict[str, Set[str]] = {}
    for attributes, commit in spans:
        claimed = attributes.pop(FILE_REVISION, None)
        path = attributes.get("neatlogs.code.file.path", attributes.get(FILE_PATH))
        if claimed is None or claimed != commit or not isinstance(path, str):
            continue
        claims.append((attributes, commit, path))
        if (commit, path) not in _committed:
            unknown.setdefault(commit, set()).add(path)
    for commit, paths in unknown.items():
        root = _checkouts.get(commit)
        held = files_in_commit(root, commit, paths) if root else set()
        for path in paths:
            if len(_committed) < _MAX_SOURCE_FILES:
                _committed[commit, path] = path in held
    for attributes, commit, path in claims:
        if _committed.get((commit, path)):
            attributes[FILE_REVISION] = commit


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
            **source_file_attributes(code.co_filename),
            "code.line.number": frame.f_lineno,
            "code.function.name": getattr(code, "co_qualname", code.co_name),
        }
        module = frame.f_globals.get("__name__")
        if isinstance(module, str):
            attrs["code.namespace"] = module
        return attrs
    except Exception:
        return None
