"""
conftest.py - settings pytest reads before running any test.

1. Because this file sits in the project's top folder, pytest adds that
   folder to Python's search path, so `pytest -q` can find `core` and `ml`.
2. The core tests check exact scores from the demo storm. They must not
   change when someone trains the optional history model (ml/), so we point
   the history source at an empty folder. tests/test_history.py trains its
   own small model and passes its folder explicitly.
"""
import os

os.environ["HISTORY_MODEL_DIR"] = os.path.join(os.path.dirname(__file__), "tests", "_no_history_model")
