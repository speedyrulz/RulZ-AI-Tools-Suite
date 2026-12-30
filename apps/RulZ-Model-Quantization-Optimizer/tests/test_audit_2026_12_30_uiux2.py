"""UI/UX audit of 2026-12-30, second pass: a missing job name is reported where the name field is."""
import unittest
from pathlib import Path

from mqo.app import guide


class MissingName(unittest.TestCase):
    def test_the_warning_points_at_the_goal_step_which_holds_the_name(self):
        check = guide._Check({"name": " "}, "run", Path.cwd(), lambda: ([], None))
        check.run()
        found = [p for p in check.problems if p["text"] == "The job has no name."]
        self.assertEqual([(p["step"], p["level"]) for p in found], [("goal", "warn")])


if __name__ == "__main__":
    unittest.main()
