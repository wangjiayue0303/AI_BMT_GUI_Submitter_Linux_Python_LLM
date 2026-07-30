"""Load the AI-BMT C++ library and pybind11 module for headless use."""

import ctypes
import os
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PACKAGE_ROOT.parent

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_qt_plugin_dir = Path(
    os.environ.get("AI_BMT_QT_PLUGIN_PATH", PACKAGE_ROOT / "plugins")
)
os.environ["QT_PLUGIN_PATH"] = _qt_plugin_dir.as_posix()

_platform_plugin_dir = _qt_plugin_dir / "platforms"
if _platform_plugin_dir.exists():
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = _platform_plugin_dir.as_posix()


def _candidate_gui_libraries():
    configured_path = os.environ.get("AI_BMT_GUI_LIBRARY_PATH")
    if configured_path:
        yield Path(configured_path)

    yield (
        WORKSPACE_ROOT
        / "SNU_BMT_GUI"
        / "Qt-Widgets"
        / "build-ninja-debug"
        / "libAI_BMT_GUI_Library.so"
    )
    yield PACKAGE_ROOT / "lib" / "libAI_BMT_GUI_Library.so"


def _preload_gui_library():
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    last_error = None
    for library_path in _candidate_gui_libraries():
        if not library_path.exists():
            continue
        try:
            ctypes.CDLL(str(library_path), mode=mode)
            return
        except OSError as error:
            last_error = error

    if last_error is not None:
        raise last_error
    raise FileNotFoundError(
        "AI-BMT GUI library was not found. Build SNU_BMT_GUI or restore the "
        "packaged lib/libAI_BMT_GUI_Library.so."
    )


def _candidate_module_directories():
    configured_path = os.environ.get("AI_BMT_PYBIND_MODULE_DIR")
    if configured_path:
        yield Path(configured_path)

    yield (
        WORKSPACE_ROOT
        / "SNU_BMT_GUI"
        / "Pybind11-Wrapper"
        / "build-linux-headless"
        / "Linux_Release"
    )
    yield PACKAGE_ROOT / "bin"


_preload_gui_library()
sys.path[:0] = [
    str(path) for path in _candidate_module_directories() if path.exists()
]

import ai_bmt_interface_python as bmt  # noqa: E402


__all__ = ["bmt"]
