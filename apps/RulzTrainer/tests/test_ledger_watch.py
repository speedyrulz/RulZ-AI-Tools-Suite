"""The account watch hands every good account read to the ledger; a failing ledger never breaks the watch."""
from rulztrainer import ledger as L
from rulztrainer import vastui as v

NOW = 1_800_000_000.0


class Services:
    def __init__(self, market):
        self.market = market

    def get_market(self):
        return self.market

    def has_key(self):
        return True


class Market:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def account(self):
        self.calls += 1
        if self.error:
            raise RuntimeError("down")
        return {"credit": 10.0, "hours_left": 5.0, "instances": [
            {"id": 3, "label": "x", "billing": True, "per_hour": 0.5, "gpu_name": "RTX 4090", "num_gpus": 1,
             "disk_gb": 40.0, "status": "running"}]}


def test_poll_samples_once_per_look_and_adds_no_call(tmp_path):
    market = Market()
    watch = v.AccountWatch(Services(market), now=lambda: NOW)
    watch.ledger = L.Ledger(tmp_path, None, None, now=lambda: NOW)
    watch.poll()
    watch.poll()
    assert market.calls == 2  # the ledger made no call of its own
    rows = watch.ledger.rows()
    assert len(rows) == 1 and rows[0]["instances"][0]["id"] == 3  # the second look changed nothing


def test_an_error_look_is_not_sampled_and_a_broken_ledger_does_not_break_the_watch(tmp_path):
    watch = v.AccountWatch(Services(Market(error=True)), now=lambda: NOW)
    watch.ledger = L.Ledger(tmp_path, None, None, now=lambda: NOW)
    watch.poll()
    assert watch.ledger.rows() == []

    class Boom:
        def record(self, acct):
            raise OSError("disk full")

    ok = v.AccountWatch(Services(Market()), now=lambda: NOW)
    ok.ledger = Boom()
    assert ok.poll()["account"]["credit"] == 10.0


def test_without_a_ledger_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_VAST_HOME", str(tmp_path))
    watch = v.AccountWatch(Services(Market()), now=lambda: NOW)
    assert watch.ledger is None
    watch.poll()
    assert not (tmp_path / "ledger.jsonl").exists()
