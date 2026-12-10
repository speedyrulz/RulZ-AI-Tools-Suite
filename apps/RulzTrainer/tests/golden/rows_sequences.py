"""The row editors on the real classic page against the settings draft, step by step (run by tests/test_rows_live.py, in
a process of its own).

Builds the real page in NiceGUI's user simulation (record_model_rules.Recorder) and runs the same sequences on the page
(a person's clicks and typing in the row editors, the model picked) and in a settings draft (the new page's PATCHes of
the same rows, the model picked); after every step it records both sides' value of the key and, for the race rows,
each row's check (the page's text under the row, the draft's fields.race_configs.checks), and lists any difference.

1. race rows: a row added, a value typed in it, a second row added, a setting a race shares typed in it, the first row
   removed;
2. Merge LoRAs rows on Wan 2.2 A14B: a row added with a file and the expert "high", another model picked, A14B picked
   again (the expert stays "both": the family change put it there for good);
3. race rows through a switch to Wan 2.2 A14B: readable rows, and rows a Load brings whose text cannot be read (a
   setting name holding ","); both wiped to [] with the reset notice on the page and A14B's note in the draft.

python tests/golden/rows_sequences.py <out.json>"""
import asyncio
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_model_rules as R  # noqa: E402

A14B = "Wan 2.2 T2V-A14B"
OTHER = "Krea-2-Raw"
LORA = "C:/loras/a.safetensors"
READABLE = [{"name": "a", "seed": 1}]
UNREADABLE = [{"name": "a", "a,b": 1}]  # (its row text "a,b=1" cannot be read back)


async def run(rec) -> dict:
    from nicegui.testing.user_simulation import user_simulation
    from rulztrainer.app import draft as D
    from rulztrainer.config import TrainConfig

    out: dict = {"sequences": {}, "differences": []}
    async with user_simulation(root=lambda: rec.webui.build_page(local=True)) as user:
        rec.user = user
        user.javascript_rules[re.compile(r".*localStorage\.getItem\((.*?)\).*", re.S)] = \
            lambda m: "dark" if "rulz.theme" in m.group(1) else None
        rec.app.on_exception(rec.on_exception)

        async def sequence(name: str, key: str, steps) -> None:
            """steps: (label, page action, draft action) each; an action is a function or None."""
            await rec.new_page()
            dr = D.Draft(lambda **kw: rec.webui.headless_form(**kw), None)
            seen = out["sequences"][name] = []
            for label, page_fn, draft_fn in steps:
                rec.notices.seen.clear()
                with rec.client:
                    page_fn(rec.form) if page_fn else None
                await rec.settle(set())
                status = None
                if draft_fn is not None:
                    status = draft_fn(dr)
                ctl = rec.form.w[key]
                body = dr.get()
                try:
                    ctl.value  # noqa: B018 - whether the rows can be read
                    readable = True
                except ValueError:
                    readable = False
                # the value as the form keeps it (its snapshot; rows that cannot be read: [], as the draft serves them)
                page = {"value": D.json_safe(rec.form.snapshot().get(key, [])), "readable": readable,
                        "preset": rec.form.w["model_preset"].value, "notices": [" ".join(map(str, n)) for n in rec.notices.seen]}
                drafted = {"value": body["values"][key], "readable": body["config"] is not None,
                           "preset": body["values"]["model_preset"], "status": status,
                           "note": body["fields"][key].get("note", "")}
                if key == "race_configs":
                    page["checks"] = [c.text for _r, _n, _t, c in ctl.rows]
                    drafted["checks"] = body["fields"][key]["checks"]
                seen.append({"step": label, "page": page, "draft": drafted})
                for member in ("value", "readable", "preset", "checks"):
                    if member in page and page[member] != drafted[member]:
                        out["differences"].append({"sequence": name, "step": label, "what": member,
                                                   "page": page[member], "draft": drafted[member]})

        def patch(changes: dict):
            def go(dr) -> int:
                status, answer = dr.patch({"id": dr.id, "rev": dr.rev, "set": changes})
                if status != 200:
                    out["differences"].append({"sequence": "patch", "what": "status", "draft": answer})
                return status
            return go

        def load(config: dict):
            def go(dr) -> int:
                dr.replace(config=TrainConfig(**config), source="file", name="a.yaml")
                return 200
            return go

        def preset(name: str):
            return lambda f: setattr(f.w["model_preset"], "value", name)

        def race(fn):
            return lambda f: fn(f.w["race_configs"])

        def merge(fn):
            return lambda f: fn(f.w["merge_loras"])

        def type_race(i: int, text: str):
            return race(lambda rr: setattr(rr.rows[i][2], "value", text))

        await sequence("race rows", "race_configs", [
            ("add a row", race(lambda rr: rr.add()), patch({"race_configs": [{"name": "c1"}]})),
            ("type a value", type_race(0, "learning_rate=2e-4"),
             patch({"race_configs": [{"name": "c1", "learning_rate": 0.0002}]})),
            ("add a second row", race(lambda rr: rr.add()),
             patch({"race_configs": [{"name": "c1", "learning_rate": 0.0002}, {"name": "c2"}]})),
            ("type a shared setting in the second", type_race(1, "steps=500"),
             patch({"race_configs": [{"name": "c1", "learning_rate": 0.0002}, {"name": "c2", "steps": 500}]})),
            ("remove the first", race(lambda rr: rr.remove(rr.rows[0][0])),
             patch({"race_configs": [{"name": "c2", "steps": 500}]})),
        ])

        def add_merge_high(mr) -> None:
            mr.add()
            mr.rows[0]["path"].value = LORA
            mr.rows[0]["expert"].value = "high"

        await sequence("merge rows on A14B", "merge_loras", [
            ("A14B picked", preset(A14B), patch({"model_preset": A14B})),
            ("a row with the expert high", merge(add_merge_high),
             patch({"merge_loras": [{"path": LORA, "strength": 1.0, "expert": "high"}]})),
            ("another model", preset(OTHER), patch({"model_preset": OTHER})),
            ("A14B again", preset(A14B), patch({"model_preset": A14B})),
        ])

        for name, rows in (("race rows to A14B", READABLE), ("unreadable race rows to A14B", UNREADABLE)):
            await sequence(name, "race_configs", [
                ("rows loaded", race(lambda rr, rows=rows: setattr(rr, "value", rows)), load({"race_configs": rows})),
                ("A14B picked", preset(A14B), patch({"model_preset": A14B})),
                ("a Merge LoRAs row", merge(lambda mr: mr.add()),
                 patch({"merge_loras": [{"path": "", "strength": 1.0, "expert": "both"}]})),
            ])
    out["failures"] = list(rec.failures)
    out["errors"] = sorted(set(rec.errors + rec.background))
    return out


def main(path: Path) -> None:
    tmp = R.setup_environment()
    rec = R.Recorder(tmp)
    out = asyncio.run(run(rec))
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
