"""rulz/rulz_job.py, the shared part of the apps' job commands (docs/job-contract.md in the suite repository): the
contract's own cases (tests/fixtures/job-contract.json at the suite's root) through this app's copy. The command itself
is tested as a real program in RulZ AI Trainer's tests/test_rulz_job.py; the launcher's tests compare the copies."""
import json
import unittest
from pathlib import Path

from rulz import rulz_job as rj


def _fixture() -> dict:
    for parent in Path(__file__).resolve().parents:
        found = parent / "tests" / "fixtures" / "job-contract.json"
        if found.is_file():
            return json.loads(found.read_text(encoding="utf-8"))
    return {}  # a source install of this app alone has no suite repository around it


FIXTURE = _fixture()


@unittest.skipUnless(FIXTURE, "tests/fixtures/job-contract.json is in the suite repository only")
class ContractCases(unittest.TestCase):
    def test_requests(self):
        for case in FIXTURE["requests"]:
            with self.subTest(why=case["why"]):
                self.assertIs(rj.request_ok(case["verb"], case["request"]), case["ok"])

    def test_lines(self):
        for case in FIXTURE["lines"]:
            with self.subTest(why=case["why"]):
                self.assertIs(rj.line_ok(case["line"]) is not None, case["ok"])

    def test_results(self):
        for case in FIXTURE["results"]:
            with self.subTest(why=case["why"]):
                self.assertIs(rj.result_ok(case["result"]), case["ok"])

    def test_jobs(self):
        for case in FIXTURE["jobs"]:
            with self.subTest(why=case["why"]):
                self.assertIs(rj.job_ok(case["job"], case.get("request")), case["ok"])

    def test_items(self):
        for case in FIXTURE["items"]:
            with self.subTest(why=case["why"]):
                found = rj.finished_items(case["kind"], case["work"], case["lines"])
                self.assertEqual(None if found is None else [i["id"] for i in found], case["finished"])
                if "files" in case:
                    self.assertEqual({i["id"]: i.get("file") for i in found}, case["files"])


if __name__ == "__main__":
    unittest.main()
