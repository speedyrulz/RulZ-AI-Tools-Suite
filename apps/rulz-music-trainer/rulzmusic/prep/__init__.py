"""Dataset preparation helpers."""

# The lyrics transcriber `--lyrics auto` uses (the orchestrator sets it after measuring with tools/eval_lyrics.py).
DEFAULT_TRANSCRIBER = "acestep"
TRANSCRIBERS = ("acestep", "whisper")
