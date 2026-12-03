import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1]):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
    raise RuntimeError("run these tests with CUDA_VISIBLE_DEVICES=-1 (the export spike is CPU only)")
