import ctypes
import os
import sys
from pathlib import Path


current_dir = Path(__file__).resolve().parents[1]
repo_root = current_dir.parent
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _candidate_qt_plugin_dirs():
    env_path = os.environ.get("AI_BMT_QT_PLUGIN_PATH")
    if env_path:
        yield Path(env_path)

    yield Path("/usr/lib/x86_64-linux-gnu/qt6/plugins")
    yield current_dir / "plugins"


for plugin_dir in _candidate_qt_plugin_dirs():
    if plugin_dir.exists():
        os.environ["QT_PLUGIN_PATH"] = plugin_dir.as_posix()
        break


def _candidate_gui_libraries():
    env_path = os.environ.get("AI_BMT_GUI_LIBRARY_PATH")
    if env_path:
        yield Path(env_path)

    yield repo_root / "SNU_BMT_GUI" / "Qt-Widgets" / "build-ninja-debug" / "libAI_BMT_GUI_Library.so"
    yield current_dir / "lib" / "libAI_BMT_GUI_Library.so"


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


def _candidate_module_dirs():
    env_path = os.environ.get("AI_BMT_PYBIND_MODULE_DIR")
    if env_path:
        yield Path(env_path)

    yield repo_root / "SNU_BMT_GUI" / "Pybind11-Wrapper" / "build-linux-headless" / "Linux_Release"
    yield current_dir / "bin"


_preload_gui_library()
sys.path[:0] = [str(path) for path in _candidate_module_dirs() if path.exists()]
import ai_bmt_interface_python as bmt


def ExecuteBlockTest(interface, config_path="", output_path=""):
    if not isinstance(interface, bmt.AI_BMT_Interface):
        raise TypeError("ExecuteBlockTest: interface must be an instance of bmt.AI_BMT_Interface.")
    if not hasattr(bmt, "AI_BMT_HEADLESS_CALLER"):
        raise RuntimeError("ExecuteBlockTest: ai_bmt_interface_python does not expose AI_BMT_HEADLESS_CALLER.")

    return bmt.AI_BMT_HEADLESS_CALLER.run_image_classification_headless_test(
        interface,
        str(config_path),
        str(output_path),
    )
