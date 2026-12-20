"""RulZ ComfyUI Launcher: start and manage ComfyUI instances that run inside WSL or on Windows."""

__version__ = "2.2.0"
APP_NAME = "RulZ ComfyUI Launcher"


def background_mode() -> bool:
    """RULZ_BACKGROUND=1 (also true/yes/on): an agent is testing the app, so its window opens minimized on
    the taskbar and nothing raises or activates it. Unset, or any other value: off."""
    import os
    return os.environ.get("RULZ_BACKGROUND", "").strip().lower() in ("1", "true", "yes", "on")
