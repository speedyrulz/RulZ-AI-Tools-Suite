"""The per-image loss watch over a resume: a resumed run goes on with each picture's record (its throttle, its verdict,
how long it has been stuck) and the expected loss per noise level, unless the picture's caption changed."""
import dataclasses
import json
import logging
from pathlib import Path

import pytest
import torch

from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.losswatch import LossWatch, _caption_hash
from test_losswatch import _items
from test_run_safety import _go, _job, _prepare, rig  # noqa: F401


def _epoch(watch, items, step, hard=0, rounds=1):
    """Every picture once per round; picture `hard` keeps three times the loss of the others."""
    for _ in range(rounds):
        for i, it in enumerate(items):
            step += 1
            watch.observe(step, it.key, 3.0 if i == hard else 1.0, 0.5)
        watch.end_epoch(step)
    return step


def _through_a_file(state, tmp_path):
    """As train_state.pt keeps it: written by torch.save, read back by PyTorch's safe loader."""
    torch.save({"loss_watch": state}, tmp_path / "st.pt")
    return torch.load(tmp_path / "st.pt", weights_only=True)["loss_watch"]


@pytest.fixture
def stuck(tmp_path):
    """A watch four epochs in, with picture 0 at the lowest throttle: (cfg, items, watch, step)."""
    cfg = TrainConfig(loss_watch=True, per_image_lr=True)
    items = _items(tmp_path, 6)
    watch = LossWatch(cfg, items, tmp_path)
    step = _epoch(watch, items, 0, rounds=4)
    assert watch.multiplier(items[0].key) == 0.25 and watch.stats[items[0].key].verdict == "stuck"
    return cfg, items, watch, step


def test_a_restored_watch_goes_on_like_the_one_that_never_stopped(stuck, tmp_path):
    cfg, items, watch, step = stuck
    again = LossWatch(cfg, items, tmp_path)
    assert again.load_state_dict(_through_a_file(watch.state_dict(), tmp_path)) == 6
    assert again.multiplier(items[0].key) == 0.25  # (a fresh one trains it at the full rate for two epochs)
    _epoch(watch, items, step, rounds=2)
    _epoch(again, items, step, rounds=2)
    assert again.stats == watch.stats and again.summary(9) == watch.summary(9)
    assert again.bucket_sum == watch.bucket_sum and again.bucket_cnt == watch.bucket_cnt


def test_a_changed_caption_and_a_new_picture_start_as_new(stuck, tmp_path):
    cfg, items, watch, _ = stuck
    items[0].caption = "a better caption"
    more = items[:5] + [dataclasses.replace(items[5], image=tmp_path / "other.png")]
    again = LossWatch(cfg, more, tmp_path)
    assert again.load_state_dict(watch.state_dict()) == 4
    for it in (items[0], more[5]):
        assert again.stats[it.key].verdict == "new" and again.multiplier(it.key) == 1.0
    assert again.stats[items[0].key].caption_hash == _caption_hash("a better caption")
    assert items[5].key not in again.stats and again.stats[items[1].key].history


def test_another_dataset_or_another_number_of_buckets(stuck, tmp_path):
    cfg, items, watch, _ = stuck
    other = LossWatch(cfg, [dataclasses.replace(it, caption=it.caption + "!") for it in items], tmp_path)
    assert other.load_state_dict(watch.state_dict()) == 0
    assert other.epoch == 0 and other.expected_loss(20) is None  # nothing of the other pictures' losses
    fewer = LossWatch(dataclasses.replace(cfg, loss_watch_buckets=20, loss_watch_healthy_mult=0.8), items, tmp_path)
    assert fewer.load_state_dict(watch.state_dict()) == 6
    assert len(fewer.bucket_sum) == 20 and fewer.expected_loss(10) is None and fewer.epoch == 4
    healthy = [k for k, st in watch.stats.items() if st.verdict == "healthy"]
    assert fewer.multiplier(items[0].key) == 0.25
    assert healthy and {fewer.multiplier(k) for k in healthy} == {0.8}  # today's setting


def test_an_epoch_cut_short_starts_over(stuck, tmp_path):
    """The state was saved in the middle of an epoch: the resumed run draws a new order, so the pictures the old one had
    not reached are not judged again on what they did an epoch earlier."""
    cfg, items, watch, step = stuck
    for it in items[3:]:
        watch.observe(step + 1, it.key, 1.0, 0.5)
    again = LossWatch(cfg, items, tmp_path)
    again.load_state_dict(watch.state_dict())
    for it in items[3:]:
        again.observe(step + 2, it.key, 1.0, 0.5)
    assert not again.epoch_complete()
    assert again.stats[items[3].key].seen == watch.stats[items[3].key].seen + 1


def test_a_state_saved_while_an_epoch_was_one_sample_per_picture(tmp_path):
    """Before, a watch epoch at two resolutions ended halfway through the dataset's, so some of its pictures had not
    come up. Such a state's records go on: the next epoch is a whole one, and each picture is judged once it is shown."""
    cfg = TrainConfig(loss_watch=True, per_image_lr=True)
    items = _items(tmp_path, 6)
    old = LossWatch(cfg, items, tmp_path)  # (one item per picture: the old length)
    step = _epoch(old, items, 0, rounds=3)
    old.observe(step + 1, items[1].key, 1.0, 0.5)  # saved in the middle of an epoch
    both = items + [dataclasses.replace(it, width=768, height=768, side=768) for it in items]
    again = LossWatch(cfg, both, tmp_path)
    assert again.load_state_dict(_through_a_file(old.state_dict(), tmp_path)) == 6 and again.epoch == old.epoch
    st = again.stats[items[0].key]
    stuck, numbers = st.stuck_epochs, len(st.history)
    for i, it in enumerate(items[1:] + both[6:]):
        again.observe(step + i, it.key, 3.0 if it.key == items[0].key else 1.0, 0.5)
        assert not again.epoch_complete()
    again.observe(step + 99, items[0].key, 3.0, 0.5)
    assert again.epoch_complete()
    again.end_epoch(step + 99)
    assert (st.verdict, st.stuck_epochs, len(st.history)) == ("stuck", stuck + 1, numbers + 1)


def test_an_image_excluded_since_the_state_stays_excluded(stuck, tmp_path):
    cfg, items, watch, _ = stuck
    gone = tmp_path / "excluded.json"
    gone.write_text(json.dumps({items[1].key: {"caption_hash": _caption_hash(items[1].caption), "epoch": 9}}),
                    encoding="utf-8")
    again = LossWatch(cfg, items, tmp_path, gone)
    assert again.load_state_dict(watch.state_dict()) == 6
    st = again.stats[items[1].key]
    assert st.excluded and st.verdict == "excluded" and again.multiplier(items[1].key) == 0.0 and st.history
    assert again.active_count() == 5


# ---------------------------------------------------------------- the training loop


def test_a_resumed_run_keeps_the_loss_watch(rig, caplog):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch = cfg.per_image_lr = cfg.save_state = True
    first = _go(cfg)  # 6 steps over 3 pictures: two epochs
    assert first.loss_watch.epoch == 2
    seen = {k: st.seen for k, st in first.loss_watch.stats.items()}
    state = max(_job(cfg).glob("state_*"))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        again = _go(dataclasses.replace(cfg, resume_state=str(state), steps=9))
    assert again.loss_watch.epoch == 3
    assert {k: st.seen for k, st in again.loss_watch.stats.items()} == {k: n + 1 for k, n in seen.items()}
    assert any("3 of 3 images go on with their record" in r.getMessage() for r in caplog.records)
    assert again.resumed_loss_watch is None


@pytest.mark.parametrize("old", [True, False])
def test_a_state_without_the_record_and_a_run_without_the_watch(rig, old, caplog):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch = cfg.save_state = True
    if not old:
        cfg.loss_watch = False
    _go(cfg)
    state = max(_job(cfg).glob("state_*"))
    pt = torch.load(state / "train_state.pt", weights_only=False)
    assert (pt["loss_watch"] is not None) is old
    if old:  # as an earlier version saved it
        del pt["loss_watch"]
        torch.save(pt, state / "train_state.pt")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        again = _go(dataclasses.replace(cfg, resume_state=str(state), steps=9, loss_watch=True))
    assert again.loss_watch.epoch == 1 and all(st.seen == 1 for st in again.loss_watch.stats.values())
    assert any("every image starts as new" in r.getMessage() for r in caplog.records)


def test_a_run_with_repeats_ends_a_watch_epoch_with_the_datasets(rig):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch, cfg.steps = True, 12
    cfg.datasets = [{"path": cfg.dataset_dir, "repeats": 2}]
    tr = _go(cfg)
    assert tr.loss_watch.epoch == 2  # (3 pictures twice: 6 steps an epoch; before, it ended every 3)
    assert {st.seen for st in tr.loss_watch.stats.values()} == {4}


def test_an_image_excluded_earlier_sits_out_from_the_first_epoch(rig, monkeypatch):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch = True
    _prepare(cfg)
    root = Path(cfg.dataset_dir)
    out = root / "1.png"
    caption = next(it.caption for it in T.scan_dataset(cfg) if it.image == out)
    (cfg.resolved_cache_dir() / "excluded.json").write_text(
        json.dumps({str(out): {"caption_hash": _caption_hash(caption), "epoch": 5}}), encoding="utf-8")
    trained = []
    real = T.load_batch
    monkeypatch.setattr(T, "load_batch", lambda batch, *a, **k: (trained.extend(batch), real(batch, *a, **k))[1])
    _go(cfg)
    assert {it.image.name for it in trained} == {"0.png", "2.png"}
