"""Python driver for the mergebench harness (datasets, metrics, versioning)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PYDIR = os.path.join(os.path.dirname(_HERE), 'python')
if _PYDIR not in sys.path:
    sys.path.insert(0, _PYDIR)
