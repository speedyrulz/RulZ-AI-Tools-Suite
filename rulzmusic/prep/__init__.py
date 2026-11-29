"""Dataset preparation helpers."""

# The lyrics transcriber `--lyrics auto` uses, set by measurement with tools/eval_lyrics.py on JamendoLyrics' 20 English
# songs (2026-11-29, RTX 5090, bf16): acestep 26.3% WER / 17.7% CER (with the loop retry in omni.py), whisper 28.4% /
# 20.7%. acestep also gives section tags and the language; whisper is about four times faster.
DEFAULT_TRANSCRIBER = "acestep"
TRANSCRIBERS = ("acestep", "whisper")

# Where `--lyrics-from` reads the audio: "mix" (the whole song) or "vocals" (the HTDemucs vocal stem). Measured with
# tools/eval_lyrics.py on the same 20 songs (2026-11-29, RTX 5090): from the vocal stem acestep scored 26.1% WER / 18.2%
# CER (mix 26.3% / 17.7%) and whisper 27.5% / 25.9% (mix 28.4% / 20.7%): no clear gain, worse letters, so the mix stays
# the default.
DEFAULT_LYRICS_FROM = "mix"
