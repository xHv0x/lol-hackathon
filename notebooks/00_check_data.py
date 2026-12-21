import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("STL_DATA_DIR", "../stl-hackathon-2026-grid-starter"))
print(DATA_DIR, DATA_DIR.exists())   # should print the path and True