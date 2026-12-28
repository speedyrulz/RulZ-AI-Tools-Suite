"""Optimization audit of 2026-12-28, the page's part: the task-scores results draw again only what says something new.
The other parts are in test_audit_2026_12_28_optim.py."""
from __future__ import annotations

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from rulzllm import keep, taskstats  # noqa: E402
from rulzllm.webui import taskscores_page  # noqa: E402
from test_taskscores_variants import A, B, variant, write_variants  # noqa: E402
from test_taskstats import keep_modules  # noqa: E402,F401
from test_webui_audit2_export import Suite, make_run, wait_for  # noqa: E402
from test_webui_m4 import anyio_backend, env, simulate  # noqa: E402,F401


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_a_running_job_redraws_its_own_scores_and_no_others(env):  # noqa: F811
    run, aside = make_run(env), env["tmp"] / "aside"
    aside.mkdir()
    (run / "taskscores").mkdir()

    def write(name, updated, second="done", **over):  # (the page never sees half a file)
        path = write_variants(aside, [variant(A, [1] * 8), variant(B, [1] * 8, status=second)], id=name,
                              updated=updated, **over)
        keep.replace(path, run / "taskscores" / f"{name}.json")

    def live(updated, second="running"):
        write("live", updated, second, status="running", phase="adapter", comparable=None)

    write("old-1", 100.0)
    write("old-2", 101.0)
    live(1000.0)
    drawn, looks = [], []
    render, look = taskscores_page.render_comparison, taskscores_page.list_taskscores

    def counted(box, comp, *a):
        drawn.append(comp["id"])
        render(box, comp, *a)

    def looked(job_dir):
        looks.append(1)
        return look(job_dir)

    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    env["mp"].setattr(taskstats, "training_tasks", lambda _run: taskstats.TrainingTasks("cache", frozenset(["t000"])))
    env["mp"].setattr(taskscores_page, "render_comparison", counted)
    env["mp"].setattr(taskscores_page, "list_taskscores", looked)

    async def after_two_looks():
        """What was drawn since the last call, once the page has looked at the files twice more."""
        n = len(looks)
        assert await wait_for(lambda: len(looks) >= n + 2, 60)
        out = drawn.copy()
        drawn.clear()
        return out

    def titles(user):
        """The comparisons from top to bottom: elements that were moved are not in the order of their ids."""
        def place(e):
            out = []
            while e.parent_slot is not None:
                out.append(e.parent_slot.children.index(e))
                e = e.parent_slot.parent
            return out[::-1]

        found = [e for e in user.find(kind=ui.label, content="Comparison: ").elements if e.text.startswith("Compar")]
        return [e.text.removeprefix("Comparison: ") for e in sorted(found, key=place)]

    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("Running variant 2 of 2", retries=80)
        await user.should_see("1 of 8 tasks were in this run's training data.", retries=80)  # the training tasks came
        await after_two_looks()
        assert titles(user) == ["live", "old-2", "old-1"]
        details = user.find(marker="ts-details").elements
        assert len(details) == 6
        max(details, key=lambda e: e.id).set_value(True)

        live(1001.0)  # a look at LLM Suite with nothing new: only `updated` is another
        assert await after_two_looks() == []
        assert user.find(marker="ts-details").elements == details

        live(1002.0, second="done")
        assert await after_two_looks() == ["live"]
        assert len(user.find(marker="ts-details").elements & details) == 4  # the others stayed

        write("old-1", 2000.0)  # written again: the newest now, with nothing new in it
        assert await after_two_looks() == []
        assert titles(user) == ["old-1", "live", "old-2"]

        (run / "taskscores" / "old-2.json").unlink()
        write("new", 3000.0)
        assert await after_two_looks() == ["new"]
        assert titles(user) == ["new", "old-1", "live"]

        for p in (run / "taskscores").glob("*.json"):
            p.unlink()
        await user.should_see("No task score comparisons for this run yet.", retries=80)
        await user.should_not_see("Comparison: ")
        write("again", 4000.0)
        await user.should_see("Comparison: again", retries=80)
        await user.should_not_see("No task score comparisons for this run yet.")
