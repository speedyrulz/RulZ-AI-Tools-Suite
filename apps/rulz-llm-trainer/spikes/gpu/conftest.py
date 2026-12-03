"""pytest setup for the GPU-script tests: they never use a GPU. CUDA_VISIBLE_DEVICES=-1 is forced before torch is
imported (an empty value would NOT hide the cards on Windows), whatever the caller's environment says."""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
