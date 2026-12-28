"""Optimization audit of 2026-12-28: the saved dataset checks of several folders are read a few at a time.

Driven through NiceGUI's user simulation as in test_wave_d_ui.py; the reading itself is faked.
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nicegui import ui
from PIL import Image

from rulz_optimizer import bridge
from test_audit_2026_12_ui import env, wait_for, with_trainer  # noqa: F401 (env is a fixture)


def report(count):
    """A trimmed report as the trainer's helper gives it, told apart by its number of photos."""
    return {'version': 1, 'created': '2026-12-01 10:00', 'count': count, 'stale': False,
            'faces': {'available': True, 'no_face': 0, 'ambiguous': 0, 'too_small': 0, 'cut_off': 0,
                      'size_share': {}, 'pose': {}},
            'framing': {'headshot': count, 'upper': 0, 'full': 0, 'unknown': 0},
            'warnings': [], 'unavailable': [], 'unreadable': 0}


class Reports:
    """bridge.dataset_check_report stand-in: the first `together` calls wait until that many are under way (`met`)."""

    def __init__(self, together):
        self.barrier, self.lock = threading.Barrier(together), threading.Lock()
        self.calls, self.now, self.peak, self.met = [], 0, 0, True

    def __call__(self, inst, folder):
        with self.lock:
            self.calls.append(Path(folder).name)
            waits = len(self.calls) <= self.barrier.parties
            self.now += 1
            self.peak = max(self.peak, self.now)
        if waits:
            try:
                self.barrier.wait(20)
            except threading.BrokenBarrierError:
                self.met = False
        with self.lock:
            self.now -= 1
        return {'ok': True, 'report': report(10 + int(Path(folder).name[-1]))}


async def scan(h, count):
    folders = []
    for i in range(count):
        ds = h.tmp / f'photos{i}'
        ds.mkdir()
        Image.new('RGB', (32, 40), 'red').save(ds / 'one.png')
        folders.append(str(ds))
    h.field('Dataset folders', ui.textarea, 'recommend').set_value('\n'.join(folders))
    h.click(h.button('Scan folders', 'recommend'))


def test_the_saved_checks_of_several_folders_are_read_three_at_a_time(env):
    with_trainer(env, env.tmp)
    reads = Reports(3)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', reads)

    async def scenario(h):
        await scan(h, 5)
        await wait_for(lambda: all(f'{10 + i} photos checked on 2026-12-01 10:00.' in h.labels('recommend')
                                   for i in range(5)) or not reads.met, 60, 'the five reports')
        assert reads.met, 'the folders were read one after the other'
        assert sorted(reads.calls) == [f'photos{i}' for i in range(5)] and reads.peak == 3
        labels = h.labels('recommend')  # every report was drawn under its own folder's name
        assert all(labels[labels.index(f'{10 + i} photos checked on 2026-12-01 10:00.') - 1] == f'photos{i}'
                   for i in range(5))
    env(scenario)
