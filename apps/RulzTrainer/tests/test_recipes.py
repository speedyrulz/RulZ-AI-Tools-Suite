"""Recipes (phase 3, release 3a, plan A8): the built-in three (the goals' set-ups) and the owner's own, one file each in
<RULZ_TRAINER_HOME>/recipes/<slug>.yaml. GET /recipes, POST /recipes {name, replace?}, POST /draft/recipe/apply,
DELETE /recipes/{id}, on a fresh FastAPI app whose files all live in the test's temporary folder (tests/
test_app_train_routes.Train). The owner's Civitai token never reaches a recipe or a draft answer."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_app_train_routes import Train  # noqa: E402

from rulztrainer import modellink  # noqa: E402
from rulztrainer.app import recipes, security  # noqa: E402

SENTINEL = "9f3c1a7e5b2d4c6a8e0f1b3d5c7a9e2f"  # (shaped as a Civitai key: 32 hex digits)


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(h))
    return h


@pytest.fixture
def train(tmp_path, monkeypatch, home):
    monkeypatch.chdir(tmp_path)
    return Train(tmp_path)


def save(train, name, replace=None, draft_rev=True):
    body = {"name": name}
    if replace is not None:
        body["replace"] = replace
    if draft_rev:
        d = train.ui.draft()
        body |= {"id": d.id, "rev": d.rev}
    return train.post("/recipes", body=body)


def delete(train, rid, token=True):
    headers = {security.TOKEN_HEADER: train.token} if token else {}
    return train.client.delete(f"/api/v1/recipes/{rid}", headers=headers)


def apply(train, rid):
    return train.post("/draft/recipe/apply", recipe=rid)


# ---------------------------------------------------------------- names and files
@pytest.mark.parametrize("name, slug", [("My Krea faces", "my-krea-faces"), ("  Ünïcode  look 2 ", "n-code-look-2"),
                                        ("a" * 80, "a" * 64), ("x--y", "x-y")])
def test_a_name_gives_its_file_name(name, slug):
    assert recipes.slug_of(name) == slug


@pytest.mark.parametrize("name, code", [("", "bad_request"), ("   ", "bad_request"), ("!!!", "bad_request"),
                                        ("x" * 121, "bad_request"), ("Character", "builtin"), ("con", "bad_request"),
                                        ("LPT1", "bad_request"), (5, "bad_request")])
def test_a_name_that_gives_no_usable_file_is_refused(name, code):
    with pytest.raises(recipes.RecipeError) as e:
        recipes.slug_of(name)
    assert e.value.code == code


@pytest.mark.parametrize("slug", ["../x", "a/b", "A", "-a", "a-", "x" * 65, "a.yaml", "character"])
def test_an_id_that_is_not_a_recipe_file_is_refused(home, slug):
    with pytest.raises(recipes.RecipeError):
        recipes.path_of(slug)


def test_the_folder_is_the_homes(home):
    assert recipes.recipes_dir() == home / "recipes"


# ---------------------------------------------------------------- the routes
def test_list_has_the_three_built_in_first(train):
    out = train.client.get("/api/v1/recipes").json()
    assert [r["id"] for r in out["recipes"]] == ["character", "style", "object"]
    assert all(r["builtin"] for r in out["recipes"]) and out["unreadable"] == []


def test_save_list_apply_delete(train, home):
    train.change({"lora_rank": 48, "learning_rate": 3e-4, "job_name": "run_a", "trigger_word": "zxq"})
    r = save(train, "Rank 48")
    assert r.status_code == 200, r.text
    assert r.json()["recipe"]["id"] == "rank-48" and r.json()["message"] == "Saved the recipe Rank 48"
    data = yaml.safe_load((home / "recipes" / "rank-48.yaml").read_text(encoding="utf-8"))
    assert data["version"] == 1 and data["name"] == "Rank 48"
    assert data["settings"]["lora_rank"] == 48 and data["settings"]["learning_rate"] == 3e-4
    assert "job_name" not in data["settings"] and "trigger_word" not in data["settings"]  # (run-bound)
    listed = train.client.get("/api/v1/recipes").json()["recipes"]
    assert listed[-1] == {"id": "rank-48", "name": "Rank 48", "created": data["created"], "builtin": False,
                          "count": len(data["settings"])}
    # a new run: the run-bound values kept, the recipe's values the owner's, the rest the app's
    train.change({"job_name": "run_b", "trigger_word": "abc", "lora_rank": 8, "seed": 99})
    r = apply(train, "rank-48")
    assert r.status_code == 200, r.text
    out = r.json()["draft"]
    v = out["values"]
    assert v["job_name"] == "run_b" and v["trigger_word"] == "abc"
    assert v["lora_rank"] == 48 and v["learning_rate"] == 3e-4 and v["seed"] != 99
    yours = {k for k, f in out["fields"].items() if f["yours"]}
    assert {"lora_rank", "learning_rate", "job_name", "trigger_word"} <= yours and "seed" not in yours
    assert out["undo"]["what"] == "Recipe: Rank 48"
    back = train.post("/draft/undo")
    assert back.status_code == 200 and back.json()["draft"]["values"]["lora_rank"] == 8
    r = delete(train, "rank-48")
    assert r.status_code == 200 and r.json() == {"deleted": "rank-48"}
    assert not (home / "recipes" / "rank-48.yaml").exists()
    assert delete(train, "rank-48").status_code == 404


def test_a_name_that_is_there_is_409_unless_replace(train, home):
    train.change({"lora_rank": 48})
    assert save(train, "Mine").status_code == 200
    train.change({"lora_rank": 24})
    r = save(train, "mine")
    assert r.status_code == 409 and r.json()["error"] == "exists"
    assert yaml.safe_load((home / "recipes" / "mine.yaml").read_text(encoding="utf-8"))["settings"]["lora_rank"] == 48
    r = save(train, "mine", replace=True)
    assert r.status_code == 200
    assert yaml.safe_load((home / "recipes" / "mine.yaml").read_text(encoding="utf-8"))["settings"]["lora_rank"] == 24


def test_save_refusals(train):
    assert save(train, "character").status_code == 400
    assert save(train, "character").json()["error"] == "builtin"
    assert save(train, "!!").status_code == 400
    r = train.post("/recipes", body={"name": "x", "extra": 1})
    assert r.status_code == 400
    d = train.ui.draft()
    r = train.post("/recipes", body={"name": "x", "id": d.id, "rev": d.rev + 1})
    assert r.status_code == 409 and r.json()["error"] == "rev"
    assert train.post("/recipes", body={"name": "x"}, token=False).status_code == 401


def test_delete_refusals(train):
    assert delete(train, "character").status_code == 400
    assert delete(train, "..%2Fx").status_code in (400, 404)
    assert delete(train, "nothing-here").status_code == 404
    assert delete(train, "x", token=False).status_code == 401


def test_a_built_in_recipe_is_the_goals_set_up(train):
    r = apply(train, "style")
    assert r.status_code == 200, r.text
    out = r.json()["draft"]
    assert out["guide"]["set_up"] is True and out["guide"]["goal"] == "style"
    assert out["undo"]["what"].startswith("Recipe:")


def test_apply_of_an_unknown_or_broken_recipe(train, home):
    assert apply(train, "nope").status_code == 404
    (home / "recipes").mkdir(parents=True)
    (home / "recipes" / "broken.yaml").write_text("just: text\n", encoding="utf-8")
    r = apply(train, "broken")
    assert r.status_code == 400
    assert train.client.get("/api/v1/recipes").json()["unreadable"] == ["broken.yaml"]
    rev = train.ui.draft().rev
    assert apply(train, "nope").status_code == 404 and train.ui.draft().rev == rev


def test_a_recipe_with_an_unknown_key_applies_the_rest_and_says_so(train, home):
    (home / "recipes").mkdir(parents=True)
    (home / "recipes" / "old.yaml").write_text(yaml.safe_dump(
        {"version": 1, "name": "Old", "created": "", "settings": {"lora_rank": 40, "a_gone_option": 1}}),
        encoding="utf-8")
    r = apply(train, "old")
    assert r.status_code == 200, r.text
    out = r.json()["draft"]
    assert out["values"]["lora_rank"] == 40
    assert any("a_gone_option" in n["message"] for n in out["notices"])


def test_settings_leave_out_run_bound_one_off_paths_and_tokens():
    fresh = {"lora_rank": 32, "model_path": "", "noise_run": False, "sample_prompts": "", "job_name": "my_lora",
             "sample_model_path": ""}
    values = {"lora_rank": 16, "model_path": "C:/models/x.safetensors", "noise_run": True,
              "sample_prompts": "hf_" + "a" * 30, "job_name": "x", "sample_model_path": "black-forest-labs/FLUX.2"}
    out = recipes.settings_of(values, fresh, recipes.run_bound())
    assert out == {"lora_rank": 16, "sample_model_path": "black-forest-labs/FLUX.2"}


def test_a_recipe_whose_name_field_looks_like_a_token_is_unreadable(train, home):
    (home / "recipes").mkdir(parents=True)
    (home / "recipes" / "x.yaml").write_text(yaml.safe_dump(
        {"version": 1, "name": SENTINEL, "created": "", "settings": {}}), encoding="utf-8")
    out = train.client.get("/api/v1/recipes")
    assert out.json()["unreadable"] == ["x.yaml"] and SENTINEL not in out.text


def test_a_file_whose_file_name_looks_like_a_token_is_never_named(train, home):
    """A hand-placed <32 hex>.yaml (a valid recipe inside): the list shows it as recipes.KEY_NAMED, never its name;
    apply and delete with that id are refused without repeating it, and the file stays."""
    (home / "recipes").mkdir(parents=True)
    f = home / "recipes" / f"{SENTINEL}.yaml"
    f.write_text(yaml.safe_dump({"version": 1, "name": "Fine", "created": "", "settings": {"lora_rank": 8}}),
                 encoding="utf-8")
    out = train.client.get("/api/v1/recipes")
    assert out.json()["unreadable"] == [recipes.KEY_NAMED] and SENTINEL not in out.text
    assert all(r["id"] != SENTINEL for r in out.json()["recipes"])
    rev = train.ui.draft().rev
    r = apply(train, SENTINEL)
    assert r.status_code == 400 and r.json()["error"] == "bad_request" and SENTINEL not in r.text
    assert train.ui.draft().rev == rev
    r = delete(train, SENTINEL)
    assert r.status_code == 400 and SENTINEL not in r.text and f.is_file()
    with pytest.raises(recipes.RecipeError) as e:
        recipes.read(SENTINEL)
    assert SENTINEL not in e.value.message


# ---------------------------------------------------------------- the owner's Civitai token
def test_the_civitai_token_never_reaches_a_recipe_or_the_draft(train, home, tmp_path, monkeypatch):
    token_file = tmp_path / "token_home" / "civitai_token.json"
    token_file.parent.mkdir()
    token_file.write_text(json.dumps({"token": SENTINEL}), encoding="utf-8")
    monkeypatch.setattr(modellink, "TOKEN_FILE", token_file)
    monkeypatch.setenv("CIVITAI_TOKEN", SENTINEL)
    train.change({"lora_rank": 48, "transformer_link": "https://civitai.com/models/101055?modelVersionId=128078"})
    answers = [train.get()]
    answers.append(train.post("/draft/guide/setup", goal="character").json())
    assert save(train, "Tok").status_code == 200
    answers.append(apply(train, "tok").json())
    answers.append(train.client.get("/api/v1/recipes").json())
    answers.append(train.client.get("/api/v1/schema").json())
    # a token pasted as the recipe's name: refused, not written, not echoed (the save, the list)
    for name in (SENTINEL, f"my {SENTINEL} run", "hf_" + "A" * 30):
        r = save(train, name)
        assert r.status_code == 400 and r.json()["error"] == "bad_request" and name not in r.text
        answers.append(r.json())
    answers.append(train.client.get("/api/v1/recipes").json())
    for a in answers:
        assert SENTINEL not in json.dumps(a)
    for p in (home / "recipes").iterdir():
        assert SENTINEL not in p.read_text(encoding="utf-8")
    assert "transformer_link" not in recipes.read("tok")["settings"]
    assert SENTINEL not in (tmp_path / ".webui_draft.json").read_text(encoding="utf-8")


SUBJECT = {"isolation_class": "woman", "isolation_kind": "person", "probe_subject": "a young woman with brown hair"}


def test_a_recipe_does_not_say_who_the_subject_is(train, home):
    """The dialog promises a recipe without what belongs to one run: a class, a kind and a description of the last
    person would train the next one as that person's class, and probe it with a prompt that describes her."""
    train.change({"isolation": True, "lora_rank": 48, **SUBJECT})
    assert save(train, "Faces").status_code == 200
    settings = yaml.safe_load((home / "recipes" / "faces.yaml").read_text(encoding="utf-8"))["settings"]
    assert settings["isolation"] is True and settings["lora_rank"] == 48 and not set(settings) & set(SUBJECT)


@pytest.mark.parametrize("old", [SUBJECT, {}])
def test_applying_a_recipe_keeps_what_is_typed_for_the_new_person(train, home, old):
    """Also a recipe file from before, which still holds the last person's."""
    (home / "recipes").mkdir(parents=True)
    (home / "recipes" / "faces.yaml").write_text(yaml.safe_dump(
        {"version": 1, "name": "Faces", "created": 1.0, "settings": {"isolation": True, "lora_rank": 48, **old}}),
        encoding="utf-8")
    typed = {"isolation_class": "man", "isolation_kind": "thing", "probe_subject": "a tall man"}
    train.change({"isolation": True, **typed})
    r = apply(train, "faces")
    assert r.status_code == 200, r.text
    values = r.json()["draft"]["values"]
    assert values["lora_rank"] == 48 and {k: values[k] for k in typed} == typed


# ---------------------------------------------------------------- the trigger word in the prompts


def row(name: str, trigger: str = "") -> list[dict]:
    return [{"path": f"data/{name}", "resolutions": [], "repeats": 1, **({"trigger": trigger} if trigger else {})}]


def subject(where: str, name: str, word: str) -> dict:
    """The trigger word on the run, or on its dataset."""
    return {"datasets": row(name), "trigger_word": word} if where == "run" else {"datasets": row(name, word)}


def saved(home, slug: str) -> dict:
    return yaml.safe_load((home / "recipes" / f"{slug}.yaml").read_text(encoding="utf-8"))["settings"]


def start_config(train):
    d = train.ui.draft()
    status, cfg = d.config_checked(d.id, d.rev)
    assert status == 200
    return cfg


MINE = {"selftrain_prompts": "photo of anna1 at the beach\nphoto of anna1's back --seed 77",
        "reward_prompts": "anna1 reading, joanna1 beside her", "crop_face_caption": "anna1 up close, {raw}"}


@pytest.mark.parametrize("where", ["run", "dataset"])
@pytest.mark.parametrize("set_up", [True, False])
def test_a_recipe_does_not_name_the_last_subject(train, home, where, set_up):
    """A prompt that names the last person probes and samples the next LoRA with a word it never learned."""
    train.change(subject(where, "anna", "anna1"))
    assert train.post("/draft/guide/setup", goal="character").status_code == 200
    train.change(MINE)
    before = start_config(train)
    assert save(train, "Faces").status_code == 200
    settings = saved(home, "faces")
    assert settings["probe_face_prompt"] == "close-up portrait photo of {trigger}, neutral background, soft light"
    assert settings["sample_prompts"].startswith("photo of {trigger} smiling in a sunny park, natural light\n")
    assert settings["selftrain_prompts"] == "photo of {trigger} at the beach\nphoto of {trigger}'s back --seed 77"
    assert settings["reward_prompts"] == "{trigger} reading, joanna1 beside her"  # (whole words only)
    assert "anna1" not in json.dumps({k: v for k, v in settings.items() if k != "reward_prompts"})

    assert train.post("/draft/reset").status_code == 200
    if set_up:
        assert train.post("/draft/guide/setup", goal="character").status_code == 200
    train.change(subject(where, "bob", "bob7"))
    assert apply(train, "faces").status_code == 200
    cfg = start_config(train)
    assert (cfg.probe_face_prompt, cfg.probe_body_prompt) == (
        before.probe_face_prompt.replace("anna1", "bob7"), before.probe_body_prompt.replace("anna1", "bob7"))
    assert cfg.selftrain_prompts == ["photo of bob7 at the beach", "photo of bob7's back --seed 77"]
    assert cfg.reward_prompts == ["bob7 reading, joanna1 beside her"]
    # (a run fills these in by itself when it starts)
    assert [p.replace("{trigger}", "bob7") for p in cfg.sample_prompts] == [
        p.replace("anna1", "bob7") for p in before.sample_prompts]
    assert cfg.crop_face_caption == "{trigger} up close, {raw}"
    # the app's own prompts are still the app's: they follow the next subject as well
    fields = train.get()["fields"]
    assert not fields["probe_face_prompt"]["yours"] and fields["selftrain_prompts"]["yours"]
    train.change(subject(where, "carol", "carol3"))
    cfg = start_config(train)
    assert "carol3" in cfg.probe_face_prompt and "carol3" in cfg.probe_body_prompt
    assert not any("bob7" in p for p in cfg.sample_prompts)


def test_a_recipe_applied_before_the_next_subject_is_named(train, home):
    train.change(subject("dataset", "anna", "anna1"))
    assert train.post("/draft/guide/setup", goal="character").status_code == 200
    train.change({"probe_body_prompt": "full body photo of anna1 in a red coat"})
    assert save(train, "Faces").status_code == 200
    assert train.post("/draft/reset").status_code == 200
    r = apply(train, "faces")
    assert r.status_code == 200, r.text
    values = r.json()["draft"]["values"]
    assert values["probe_face_prompt"] == "close-up portrait photo of the character, neutral background, soft light"
    assert values["probe_body_prompt"] == "full body photo of the character in a red coat"
    assert [n["message"] for n in r.json()["draft"]["notices"]] == [
        "No trigger word is set, so these prompts of the recipe say 'the character' in its place. Change them once you "
        "have set one: Body probe prompt."]
    train.change(subject("dataset", "bob", "bob7"))
    assert start_config(train).probe_face_prompt == "close-up portrait photo of bob7, neutral background, soft light"


FACE, BODY = ("close-up portrait photo of {}, neutral background, soft light",
              "full body photo of {} standing straight facing the camera, arms at sides, plain background, whole body "
              "visible head to feet")
SAMPLES = ("photo of {0} smiling in a sunny park, natural light\nclose-up portrait of {0}, studio lighting, plain grey "
           "background\nfull body photo of {0} walking down a city street at night, neon lights")


def older(home, **settings) -> None:
    (home / "recipes").mkdir(parents=True)
    (home / "recipes" / "old.yaml").write_text(yaml.safe_dump(
        {"version": 1, "name": "Old", "created": "", "settings": {"preset_toggle": True, "lora_rank": 48, **settings}}),
        encoding="utf-8")


def applied(train) -> tuple[dict, list[str]]:
    train.change(subject("dataset", "bob", "bob7"))
    r = apply(train, "old")
    assert r.status_code == 200, r.text
    return r.json()["draft"]["values"], [n["message"] for n in r.json()["draft"]["notices"]]


@pytest.mark.parametrize("prompts, word", [
    ({"probe_face_prompt": FACE, "probe_body_prompt": BODY, "sample_prompts": SAMPLES}, "anna1"),
    ({"probe_face_prompt": FACE, "probe_body_prompt": BODY}, "zxq woman"),
    ({"sample_prompts": SAMPLES}, "anna1"),
    ({"probe_face_prompt": FACE, "probe_body_prompt": BODY}, "the character"),  # (it had none, or one on its dataset)
])
def test_an_older_recipe_whose_own_prompts_tell_the_word(train, home, prompts, word):
    """It does not say which word it was saved with, but two or more of the app's own texts with the same one in the
    trigger word's place do: prompts of the owner's own that hold it too are read the same way."""
    mine = {} if word == "the character" else {"selftrain_prompts": f"photo of {word} at the beach"}
    older(home, **{k: v.format(word) for k, v in prompts.items()}, **mine)
    values, notices = applied(train)
    assert notices == []
    assert word not in "\n".join(values[k] for k in (*prompts, *mine))
    assert values["probe_face_prompt"] == FACE.format("bob7") and values["probe_body_prompt"] == BODY.format("bob7")
    assert values["selftrain_prompts"] == ("photo of bob7 at the beach" if mine else "")


@pytest.mark.parametrize("prompts, named", [
    # one text alone, or a description in the word's place: the owner may have written it
    ({"probe_face_prompt": FACE.format("anna1"), "probe_body_prompt": ""}, "Face probe prompt"),
    ({"probe_face_prompt": FACE.format("a blonde woman"), "probe_body_prompt": BODY.format("a blonde woman")},
     "Face probe prompt, Body probe prompt"),
    ({"probe_face_prompt": FACE.format("anna1"), "probe_body_prompt": BODY.format("mira")},
     "Face probe prompt, Body probe prompt"),
    ({"probe_face_prompt": FACE.format("the character"), "sample_prompts": "photo of anna1 at the beach"},
     "Sample prompts"),
])
def test_an_older_recipe_that_does_not_tell_keeps_its_prompts_and_says_so(train, home, prompts, named):
    older(home, **prompts)
    values, notices = applied(train)
    kept = {k: v for k, v in prompts.items() if "the character" not in v}
    assert {k: values[k] for k in kept} == kept
    assert len(notices) == 1 and "may still name the last subject" in notices[0] and notices[0].endswith(f": {named}.")
