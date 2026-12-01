"""
Root conftest.py — ensures the workspace root is on sys.path so that
'import src.xxx' works when pytest is invoked from the workspace root.
"""
import sys
import os

# Insert workspace root at front of path (idempotent)
ROOT = os.path.dirname(__file__)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
