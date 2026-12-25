"""crawler_app/rulz_job.py, the shared part of the apps' job commands (docs/job-contract.md in the suite repository): the
contract's own cases (tests/fixtures/job-contract.json at the suite's root) through this app's copy. The command itself
is tested as a real program in RulZ AI Trainer's tests/test_rulz_job.py; the launcher's tests compare the copies."""
import json
from pathlib import Path

import pytest

from crawler_app import rulz_job as rj


def _fixture() -> dict:
    for parent in Path(__file__).resolve().parents:
        found = parent / "tests" / "fixtures" / "job-contract.json"
        if found.is_file():
            return json.loads(found.read_text(encoding="utf-8"))
    return {}  # a source install of this app alone has no suite repository around it


def _items(c) -> bool:
    found = rj.finished_items(c["kind"], c["work"], c["lines"])
    if found is None:
        return c["finished"] is None
    return [i["id"] for i in found] == c["finished"] and (
        "files" not in c or {i["id"]: i.get("file") for i in found} == c["files"])


FIXTURE = _fixture()
ANSWER = {
    "requests": lambda c: rj.request_ok(c["verb"], c["request"]) is c["ok"],
    "lines": lambda c: (rj.line_ok(c["line"]) is not None) is c["ok"],
    "results": lambda c: rj.result_ok(c["result"]) is c["ok"],
    "jobs": lambda c: rj.job_ok(c["job"], c.get("request")) is c["ok"],
    "items": _items,
}
CASES = [(name, case) for name in ANSWER for case in FIXTURE.get(name, [])]


def test_the_contract_fixture_is_there_when_run_inside_the_suite():
    if not CASES:
        pytest.skip("tests/fixtures/job-contract.json is in the suite repository only: the contract cases are not run here")


@pytest.mark.parametrize("name,case", CASES, ids=[f"{n}-{c['why']}" for n, c in CASES])
def test_contract_case(name, case):
    assert ANSWER[name](case), case["why"]
