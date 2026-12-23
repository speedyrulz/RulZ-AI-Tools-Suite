"""The audio player element (see player.js) and the route that serves audio files to it."""
from __future__ import annotations

from pathlib import Path

from nicegui import app, run, ui
from starlette.responses import FileResponse, Response

from . import audio


class Player(ui.element, component="player.js"):
    """Waveform, play / pause, seek by click, time readout and download. `url` is a route URL of audio.ROOTS."""

    def __init__(self, url: str, peaks: list, duration: float, filename: str) -> None:
        super().__init__()
        self._props["url"] = url
        self._props["peaks"] = tuple(map(tuple, peaks))  # NiceGUI would wrap each inner list in an observable list
        self._props["duration"] = duration
        self._props["filename"] = filename


async def audio_player(folder: str | Path, file: str | Path) -> Player | ui.label:
    """A player for `file` (inside `folder`, which is registered with the audio route). A file that cannot be read
    gives a short message instead of a waveform. Call inside a `with` block of the parent."""
    try:
        data = await run.io_bound(audio.compute_peaks, file)
    except (ValueError, OSError) as e:  # a missing or unreadable file: say so in the player's place
        return ui.label(str(e) or "Could not read the file").classes("rz-err text-sm")
    try:
        url = audio.ROOTS.url(folder, file)
    except ValueError:  # a symbolic link: the audio route serves only what lies inside the folder
        return ui.label(f"{Path(file).name} is a link to a file outside this folder, so it cannot be played here.") \
            .classes("rz-hint")
    return Player(url, data["peaks"], data["duration"], Path(file).name)


def register_routes() -> None:
    """`GET /music-audio/<root key>/<relative path>`: audio files inside a registered root, with Range support
    (the browser needs it to seek)."""

    @app.get(f"{audio.AUDIO_ROUTE}/{{key}}/{{rel:path}}")
    def serve_audio(key: str, rel: str):
        target = audio.ROOTS.resolve(key, rel)
        if target is None:
            return Response("Not found", status_code=404, media_type="text/plain")
        return FileResponse(target, headers={"Cache-Control": "no-store"})
