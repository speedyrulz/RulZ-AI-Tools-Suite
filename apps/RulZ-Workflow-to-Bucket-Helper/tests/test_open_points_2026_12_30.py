"""Open points of the UI audit (2026-12-30): the README written to the bucket counts its models in words."""
from wf2bucket import bucket
from wf2bucket.plan import build_plan, default_selection

from .test_plan import make


class Api:
    """Keeps what a build would upload."""

    def __init__(self):
        self.added = {}

    def batch_bucket_files(self, bucket_id, add):
        self.added.update({dest: data for data, dest in add})


def plan_with(an, n):
    sel = default_selection(an)
    local = [m["id"] for m in an["models"] if sel["models"][m["id"]]["kind"] == "local"]
    for mid in local[n:]:
        sel["models"][mid]["kind"] = "skip"
    return build_plan(an, sel, "my-bucket", "alice")


def test_the_bucket_readme_says_1_model_file_and_2_model_files(comfy):
    an = make(comfy)
    for n, says in [(0, "0 model files, each in the folder its loader expects"),
                    (1, "1 model file, in the folder its loader expects"),
                    (2, "2 model files, each in the folder its loader expects")]:
        plan = plan_with(an, n)
        assert f"- `ComfyUI/models/...`: {says}\n" in plan["readme"]
        # what Build writes is the text the plan shows
        api = Api()
        item = next(i for i in plan["items"] if i["dest"] == "README.md")
        bucket._run_item(api, plan["bucket_id"], item, {}, an, plan)
        assert api.added["README.md"] == plan["readme"].encode()
        assert item["size"] == len(api.added["README.md"])
