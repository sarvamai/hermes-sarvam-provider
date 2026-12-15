"""Run from a Hermes Agent checkout: ``python -m pytest /path/to/hermes-sarvam-provider/tests``.

The plugin is copied into a throwaway ``HERMES_HOME`` before Hermes is imported, so Hermes
discovers it the way it discovers an installed plugin and your own Hermes home is never touched.
"""

import os
import pathlib
import shutil
import tempfile

_PLUGIN_DIR = pathlib.Path(__file__).resolve().parents[1] / "model-providers" / "sarvam"
_HOME = tempfile.mkdtemp(prefix="hermes-sarvam-test-")
os.environ["HERMES_HOME"] = _HOME
shutil.copytree(_PLUGIN_DIR, pathlib.Path(_HOME, "plugins", "model-providers", "sarvam"))


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_HOME, ignore_errors=True)
