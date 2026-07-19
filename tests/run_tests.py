"""Minimal test runner for environments without pytest.

Provides tmp_path fixture and pytest.raises shim, discovers test_* functions
in test modules, reports pass/fail. Use real pytest on the Mac.
"""

import contextlib
import importlib
import inspect
import sys
import tempfile
import traceback
import types
from pathlib import Path

# ---- pytest shim -----------------------------------------------------------
if "pytest" not in sys.modules:
    shim = types.ModuleType("pytest")

    @contextlib.contextmanager
    def raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"expected {exc.__name__} to be raised")

    shim.raises = raises
    sys.modules["pytest"] = shim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    failures = 0
    total = 0
    for modname in ["tests.test_dsp", "tests.test_pipeline", "tests.test_phase2", "tests.test_phase3", "tests.test_phase4", "tests.test_miccal", "tests.test_tune", "tests.test_report", "tests.test_owndog"]:
        mod = importlib.import_module(modname)
        for name, fn in sorted(vars(mod).items()):
            if not (name.startswith("test_") and callable(fn)):
                continue
            total += 1
            kwargs = {}
            if "tmp_path" in inspect.signature(fn).parameters:
                kwargs["tmp_path"] = Path(tempfile.mkdtemp())
            try:
                fn(**kwargs)
                print(f"PASS {modname}.{name}")
            except Exception:
                failures += 1
                print(f"FAIL {modname}.{name}")
                traceback.print_exc()
    print(f"\n{total - failures}/{total} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
