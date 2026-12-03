import os
import pathlib
import sys

# CPU only and offline: no GPU is touched (an empty CUDA_VISIBLE_DEVICES does not hide GPUs on Windows) and no
# kernel or model is fetched from the Hub during the tests.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

HERE = pathlib.Path(__file__).resolve().parent
APP = HERE.parents[1]  # apps/rulz-llm-trainer, for `import rulzllm`
for p in (HERE, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
