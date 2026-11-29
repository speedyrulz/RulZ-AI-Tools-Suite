"""Start the RulZ Music Trainer WebUI: python webui.py [--host 127.0.0.1] [--port 7880] [--open]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulzmusic.webui.app import main  # noqa: E402

if __name__ in {"__main__", "__mp_main__"}:
    main()
