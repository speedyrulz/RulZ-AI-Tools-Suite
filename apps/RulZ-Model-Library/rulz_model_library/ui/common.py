"""Shared formatting helpers, labels, and UI actions."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from nicegui import ui

try:
    from .. import APP_NAME, __version__
except ImportError:
    APP_NAME = 'RulZ Model Library'
    __version__ = '0.1.0'


KIND_LABELS: dict[str, str] = {
    'lora': 'LoRA',
    'checkpoint': 'Checkpoint',
    'diffusion_model': 'Diffusion model',
    'vae': 'VAE',
    'text_encoder': 'Text encoder',
    'clip_vision': 'CLIP vision',
    'controlnet': 'ControlNet',
    'upscaler': 'Upscaler',
    'llm': 'LLM',
    'embedding': 'Embedding',
    'other': 'Other',
}

HASH_STATE_LABELS: dict[str, str] = {
    'done': 'Hashed',
    'none': 'Not hashed',
    'queued': 'Queued',
    'hashing': 'Hashing',
    'stale': 'Stale',
    'error': 'Error',
}

FLAG_LABELS: dict[str, str] = {
    'damaged?': 'Damaged?',
    'copies differ': 'Copies differ',
    'hash mismatch': 'Hash mismatch',
    'duplicate': 'Duplicate',
}

FLAG_TONES: dict[str, str] = {
    'damaged?': 'rz-danger',
    'hash mismatch': 'rz-danger',
    'copies differ': 'rz-warn',
    'duplicate': 'rz-muted',
}


def fmt_size(n: int | float | None) -> str:
    """Format a byte count using GB/MB with one decimal."""
    if n is None:
        return ''
    val = float(n)
    if val < 0:
        return '0 B'
    if val < 1024:
        return f'{int(val)} B'
    if val < 1024 ** 2:
        return f'{val / 1024:.1f} KB'
    if val < 1024 ** 3:
        return f'{val / (1024 ** 2):.1f} MB'
    if val < 1024 ** 4:
        return f'{val / (1024 ** 3):.1f} GB'
    return f'{val / (1024 ** 4):.1f} TB'


def fmt_date(ts: float | int | None) -> str:
    """Format a POSIX timestamp in local time."""
    if not ts:
        return ''
    try:
        return datetime.fromtimestamp(float(ts)).strftime('%Y-%m-%d %H:%M')
    except (OSError, OverflowError, ValueError):
        return ''


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, kind.replace('_', ' ').capitalize() if kind else 'Other')


def hash_state_label(state: str) -> str:
    return HASH_STATE_LABELS.get(state, state.capitalize() if state else 'Not hashed')


def flag_label(flag: str) -> str:
    return FLAG_LABELS.get(flag.lower(), flag.capitalize())


def flag_tone(flag: str) -> str:
    return FLAG_TONES.get(flag.lower(), 'rz-muted')


def hash_state_tone(state: str) -> str:
    if state == 'done':
        return 'rz-ok'
    if state in ('hashing', 'queued'):
        return 'rz-accent'
    if state in ('stale', 'error'):
        return 'rz-warn'
    return 'rz-muted'


def notify_ok(message: str) -> None:
    ui.notify(message, type='positive')


def notify_error(message: str) -> None:
    ui.notify(message, type='negative', multi_line=True, close_button=True, timeout=8000)


def copy_path(library: Any, key: str) -> None:
    """Copy a file's Windows/UNC path to the browser clipboard."""
    try:
        text = library.windows_path(key)
    except Exception as exc:
        notify_error(f'Could not get path: {exc}')
        return
    if not text:
        notify_error('No path available for this file.')
        return
    ui.run_javascript(f'navigator.clipboard.writeText({json.dumps(text)})')
    notify_ok('Path copied to clipboard.')


def open_in_explorer(library: Any, key: str) -> None:
    """Open Explorer at the file via Library.open_folder."""
    try:
        library.open_folder(key)
    except Exception as exc:
        notify_error(f'Could not open folder: {exc}')
