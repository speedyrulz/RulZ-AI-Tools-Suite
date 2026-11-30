"""Read credentials from the process environment or the project .env file."""
import os
from pathlib import Path

KEYS = ("VAST_API_KEY", "HF_TOKEN", "CIVITAI_TOKEN")


def load_secrets():
    values = {}
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, sep, value = line.partition("=")
            key = key.strip()
            if sep and key in KEYS:
                values[key] = value.strip().strip('"\'')
    return {key: os.environ.get(key, values.get(key, "")) for key in KEYS}
