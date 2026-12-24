"""Model card and Upload to Hugging Face for the new UI's Pick this file panel (docs/new-ui-contract.md, "Phase 4,
release 4d", slice 2). Every step goes through rulztrainer.modelcard, the classic dialog's own functions: default
options, write_card (with the run's card lock both pages hold, and replace only when confirmed), the privacy scan,
confirm_info and upload_card (bound to what was confirmed, never retried).

The hub is reached only through hooks.hf_api_factory(token or None) (the real huggingface_hub client is wired in
webui.new_ui_hooks; tests and the demo give fakes): without it the upload routes answer 503, never a default client.
hooks.hf_saved_login() answers only whether a saved login exists. A typed token travels in the body of the plan call
and of the confirmed upload call only: it is kept nowhere (no module state, no file, no job record, no answer), left
out of the upload key's fingerprint, and taken out of every error text before the text is redacted. Picture choices
are keys (paths below the run's probes/ folder) of pictures this server offered.
"""
from __future__ import annotations

import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends, Request
from starlette.responses import Response

from rulztrainer import modelcard as MC

from .answers import JSONResponse
from .runs import contained
from .security import ApiError
from .subruns import NO_SETTINGS, card_name_problem, is_subrun
from .testroutes import ANSWERS_KEPT_FOR, ANSWERS_LIMIT, START_KEY_RE, StartKeys, fingerprint, redact

TEXT_MAX = 300
DESCRIPTION_MAX = 4000
TOKEN_MAX = 400
JOBS_KEPT = 30
FIELDS = ("title", "repo_file", "trigger_word", "description", "license_id", "license_name", "license_link",
          "widget_prompt")


def hide(text, token: str | None) -> str:
    """An error text an answer may carry: the typed token taken out literally first (whatever its shape), then
    testroutes.redact (token-like values, paths, addresses)."""
    s = str(text if text is not None else "")
    if token:
        s = s.replace(token, "<token>")
    return redact(s) or ""


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-card-upload").start()


class UploadJobs:
    """The uploads this process ran: every one of the last ANSWERS_KEPT_FOR seconds (as the upload keys' answers that
    name them), older ones down to the last JOBS_KEPT. A job never holds the token: the thread's closure does, until
    the upload ends."""

    def __init__(self, spawn=_spawn, clock=time.time, keep_for: float = ANSWERS_KEPT_FOR):
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self.spawn, self.clock, self.keep_for = spawn, clock, keep_for

    def add(self, run: str, repo_id: str) -> dict:
        jid = secrets.token_hex(6)
        now = self.clock()
        job = {"id": jid, "run": run, "repo_id": repo_id, "state": "uploading", "outcome": None, "url": None,
               "message": "Uploading...", "started": now, "ended": None}
        with self._lock:
            self._jobs[jid] = job
            while len(self._jobs) > JOBS_KEPT:
                oldest = next(iter(self._jobs.values()))
                if now - oldest["started"] < self.keep_for and len(self._jobs) <= ANSWERS_LIMIT:
                    break
                self._jobs.popitem(last=False)
        return dict(job)

    def end(self, jid: str, **kw) -> None:
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(kw, ended=self.clock())

    def view(self, jid: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(jid)
            return dict(job) if job is not None else None


def register(api, ui, *, json_body, send_file, inline_types: dict, file_headers: dict, no_store: dict) -> None:
    hooks = ui.hooks
    jobs = UploadJobs()
    keys = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    ui.card_uploads = jobs  # (tests reach them through ui)
    ui.card_upload_keys = keys

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def bad(message: str, code: str = "bad_request") -> ApiError:
        return ApiError(400, code, message)

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        return body

    def only(body: dict, allowed: set) -> None:
        extra = sorted(set(body) - allowed)
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")

    def text(body: dict, key: str, limit: int = TEXT_MAX) -> str:
        v = body.get(key, "")
        if v is None:
            return ""
        if not isinstance(v, str) or len(v) > limit:
            raise bad(f"{key}: a text of at most {limit} characters.")
        return v

    def flag(body: dict, key: str) -> bool:
        v = body.get(key, False)
        if not isinstance(v, bool):
            raise bad(f"{key}: true or false.")
        return v

    def saved_login() -> bool:
        probe = hooks.hf_saved_login
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001 - no login is what the page then shows
            return False

    def token_of(body: dict) -> str | None:
        tok = body.get("token")
        if tok is None or tok == "":
            return None
        if not isinstance(tok, str) or len(tok) > TOKEN_MAX or any(c.isspace() for c in tok.strip()):
            raise bad("token: the Hugging Face token as one word.")
        return tok.strip() or None

    def run_folder(run_id: str):
        """(run, its job folder). A race configuration (release 4e) is its own card: card/_configs/<name>/ in the race's
        folder (its name checked again: subruns.card_name_problem), its own files, pictures, scores and settings."""
        run = ui.resolver.get(run_id, allow_subrun=True)
        folder = run.disk_folder()
        if folder is None or not Path(folder).is_dir():
            raise ApiError(409, "state", "This run's job folder is not on this PC, so there is nothing to make a card "
                                         "from.")
        if is_subrun(run):
            why = card_name_problem(run.name)
            if why:
                raise ApiError(409, "refused", why)
        return run, Path(folder)

    def name_of(run) -> str | None:
        """The card's configuration name (card/_configs/<name>/, its own lock), None for a run's own card."""
        return run.name if is_subrun(run) else None

    def settings_of(run) -> dict | None:
        if not is_subrun(run):
            return None
        got = run.settings_view()
        if not got:
            raise ApiError(409, "refused", NO_SETTINGS)
        return got["config"]

    def picture_keep(run):
        return (lambda p: run.own_file("probes/" + Path(p).name)) if is_subrun(run) else None

    def row_keep(run):
        return run.owns_probe if is_subrun(run) else None

    def run_loras(run, folder: Path) -> list[dict]:
        """MC.list_loras; a race configuration's: only its own files (own_file)."""
        found = MC.list_loras(folder)
        return [d for d in found if run.own_file(d["name"])] if is_subrun(run) else found

    def url_of(run, rel: str) -> str:
        return f"/api/v1/runs/{quote(run.canonical, safe=':')}/{rel}"

    def lora_of(run, folder: Path, name) -> dict:
        loras = run_loras(run, folder)
        if not loras:
            raise ApiError(409, "state", "There is no LoRA file in this run's job folder.")
        if name in (None, ""):
            return loras[0]
        for d in loras:
            if d["name"] == name:
                return d
        raise ApiError(404, "file", "That file is not one of this run's LoRA files.")

    def pictures(run, folder: Path, step) -> tuple[list[dict], bool]:
        """([{"key", "step", "url"}], at_step): the probe renders of the file's step, else of every step."""
        found = MC.sample_images(folder, step, picture_keep(run))
        groups = {step: found["step"]} if found["step"] else found["all"]
        probes = (folder / "probes").resolve()
        out = []
        for s, paths in groups.items():
            for p in paths:
                try:
                    rel = Path(p).resolve().relative_to(probes).as_posix()
                except (OSError, ValueError):
                    continue
                out.append({"key": rel, "step": s, "url": url_of(run, f"files/probes/{quote(rel)}")})
        return out, bool(found["step"])

    def card_of(run, folder: Path) -> Path:
        """The card folder: <folder>/card, or a race configuration's <folder>/card/_configs/<name>."""
        return MC.card_dir(folder, name_of(run))

    def card_state(folder: Path, run=None) -> dict:
        name = name_of(run) if run is not None else None
        card = MC.card_dir(folder, name)
        ready = False
        if card.is_dir():
            try:
                MC.read_manifest(card)
                ready = True
            except MC.CardError:
                ready = False
        return {"exists": MC.card_exists(folder, name), "ready": ready}

    # ================================================================ the card

    @api.get("/runs/{run_id}/card")
    def api_card(run_id: str, file: str = "") -> Response:
        """The card's starting values for one LoRA file of the run (modelcard.default_options), the pictures it may
        show, the scores recorded at the file's step, whether a card is there, and whether a saved Hugging Face login
        exists (no token box then)."""
        run, folder = run_folder(run_id)
        lora = lora_of(run, folder, file or None)
        try:
            opts = MC.default_options(folder, lora["name"], settings_of(run))
        except MC.CardError as e:
            raise ApiError(409, "refused", redact(str(e))) from e
        pics, at_step = pictures(run, folder, lora["scored_step"])
        scores = MC.matching_scores(folder, lora["scored_step"], row_keep(run))
        try:
            sc = MC._Scanner(folder)
            warn = any(level == "warn" for level, _ in sc.hits("\n".join([opts.title, opts.repo_file,
                                                                          opts.trigger_word])))
        except Exception:  # noqa: BLE001
            warn = False
        files = [{"name": d["name"], "step": d["step"], "final": bool(d["final"]), "size": d["size"]}
                 for d in run_loras(run, folder)]
        return reply({"file": lora["name"], "step": lora["step"], "files": files,
                      "defaults": {"title": opts.title, "repo_file": opts.repo_file, "trigger_word": opts.trigger_word,
                                   "description": "", "license_id": opts.license_id,
                                   "license_name": opts.license_name, "license_link": opts.license_link,
                                   "widget_prompt": "", "include_scores": False, "images": []},
                      "licenses": [{"id": k, "label": v} for k, v in MC.LICENSES.items()],
                      "pictures": pics, "pictures_at_step": at_step,
                      "scores": scores, "card": card_state(folder, run), "job_name_warning": warn,
                      "saved_login": saved_login(), "live": run.live()})

    def card_answer(run, folder: Path) -> dict:
        card = card_of(run, folder)
        files = [{"name": rel, "size": int(size)} for rel, size in MC.upload_list(card)]
        readme = (card / "README.md").read_text(encoding="utf-8")
        body = re.sub(r"\A---\n.*?\n---\n", "", readme, count=1, flags=re.S)
        return {"files": files, "readme": readme, "readme_body": body, "civitai": "civitai.txt",
                "manifest_hash": MC.card_fingerprint(card), "card": card_state(folder, run),
                "file_url": url_of(run, "card/files/"), "never_uploaded": ["civitai.txt", "card.json"]}

    def problems_view(problems) -> list[dict]:
        return [{"level": p.level, "where": redact(p.where) or "", "message": redact(p.message) or ""}
                for p in problems]

    @api.post("/runs/{run_id}/card")
    def api_card_write(run_id: str, body=Depends(json_body)) -> Response:
        """{"file", "title", "repo_file", "trigger_word", "description", "license_id", "license_name", "license_link",
        "widget_prompt", "images": [keys], "include_scores", "allow_job_name", "replace_existing", "confirm": true}:
        modelcard.write_card into the run's card/ folder."""
        b = as_dict(body)
        only(b, {"file", *FIELDS, "images", "include_scores", "allow_job_name", "replace_existing", "confirm"})
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to write the card.')
        run, folder = run_folder(run_id)
        if run.live():
            raise ApiError(409, "state", "This run is running now: make its card when it has ended.")
        lora = lora_of(run, folder, b.get("file"))
        cfg = settings_of(run)
        fields = {k: text(b, k, DESCRIPTION_MAX if k == "description" else TEXT_MAX) for k in FIELDS}
        if fields["license_id"] not in MC.LICENSES:
            raise bad("license_id: one of the licences GET /card lists.")
        if fields["license_id"] == "other" and not fields["license_name"].strip():
            raise bad("Give the licence a name, or pick another licence choice.")
        offered = {p["key"] for p in pictures(run, folder, lora["scored_step"])[0]} | {
            p["key"] for p in pictures(run, folder, None)[0]}
        images = b.get("images", [])
        if not isinstance(images, list) or not all(isinstance(k, str) for k in images) or len(images) > 64:
            raise bad("images: a list of picture keys from GET /card.")
        if len(set(images)) != len(images):
            raise bad("images: the same picture twice.")
        paths = []
        for k in images:
            p = contained(folder / "probes", k) if k in offered else None
            if p is None:
                raise bad("images: a picture that GET /card did not offer.")
            paths.append(p)
        opts = MC.CardOptions(source_lora=lora["name"], title=fields["title"].strip(),
                              repo_file=fields["repo_file"].strip(), trigger_word=fields["trigger_word"].strip(),
                              description=fields["description"], license_id=fields["license_id"],
                              license_name=fields["license_name"].strip(), license_link=fields["license_link"].strip(),
                              images=paths, include_scores=flag(b, "include_scores"),
                              widget_prompt=fields["widget_prompt"].strip(), allow_job_name=flag(b, "allow_job_name"))
        try:
            MC.write_card(folder, opts, replace=flag(b, "replace_existing"), name=name_of(run), cfg=cfg,
                          keep_row=row_keep(run))
        except MC.CardBusy as e:
            raise ApiError(409, "busy", str(e)) from e
        except MC.CardExists as e:
            raise ApiError(409, "exists", str(e)) from e
        except MC.CardError as e:
            if e.problems:
                found = problems_view(e.problems)
                return reply({"error": "privacy", "message": "The card was not finished: it has problems.",
                              "problems": found, "only_job_name": all(p["level"] == "warn" for p in found)}, 400)
            raise ApiError(400, "refused", redact(str(e))) from e
        except OSError as e:
            raise ApiError(500, "write", redact(f"The card could not be written: {e}")) from e
        return reply(card_answer(run, folder))

    @api.get("/runs/{run_id}/card/files/{path:path}")
    def api_card_file(run_id: str, path: str, request: Request) -> Response:
        """A file of the run's card/ folder (README.md, civitai.txt, the pictures, the LoRA copy): only inside it."""
        run, folder = run_folder(run_id)
        card = card_of(run, folder)
        f = contained(card, path)
        if f is not None and not is_subrun(run):
            # (a race configuration's card/_configs/<name>/ is served under its own id, never the race's: by the resolved path)
            try:
                parts = f.resolve().relative_to(card.resolve()).parts
            except (OSError, ValueError):
                parts = ("", "")
            if len(parts) > 1 and parts[0] != "images":
                f = None
        if f is None or not f.is_file():
            raise ApiError(404, "file", "No such file in this run's card.")
        media = {".md": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".json": "application/json"}.get(f.suffix.lower()) or inline_types.get(f.suffix.lower())
        return send_file(f, request, media or "application/octet-stream", file_headers, download=media is None)

    # ================================================================ upload

    def client():
        factory = hooks.hf_api_factory
        if factory is None:
            raise ApiError(503, "unavailable", "Uploading to Hugging Face is not available here.")
        return factory

    def upload_inputs(b: dict) -> tuple[str, bool, bool, str | None]:
        repo_id = text(b, "repo_id", 200).strip()
        try:
            MC._valid_repo_id(repo_id)
        except MC.CardError as e:
            raise bad(str(e)) from e
        private = b.get("private", True)
        if not isinstance(private, bool):
            raise bad("private: true or false.")
        token = token_of(b)
        if token is None and not saved_login():
            raise bad("There is no saved Hugging Face login on this PC: type a token.", "token_needed")
        return repo_id, private, flag(b, "allow_job_name"), token

    def ready_card(folder: Path, allow: bool, token: str | None, run=None) -> tuple[Path, dict]:
        """(the card folder, MC.card_info) of a card that may be uploaded: local checks only, 409 no_card / 400
        privacy, never 502 (no hub call here). Errors are raised outside the except blocks (no exception chain).
        A race configuration's card is card/_configs/<name>/, scanned against the race's job folder."""
        card = card_of(run, folder) if run is not None else folder / MC.CARD_DIR
        err = None
        try:
            MC.read_manifest(card)
            problems = MC.privacy_scan(card, folder, allow_job_name=allow)
            local = None if problems else MC.card_info(card)
        except (MC.CardError, OSError) as e:
            err = hide(f"Write the card first ({e}).", token)
        if err is not None:
            raise ApiError(409, "no_card", err)
        if problems:
            raise ApiError(400, "privacy", hide("The card has problems: " + "; ".join(str(p) for p in problems),
                                                token))
        return card, local

    def hub_info(card: Path, repo_id: str, token, private: bool, factory, local: dict) -> dict:
        """confirm_info's hub half (the repo's existence and visibility): 502 hub on any failure, its text without
        the token and with no exception chain."""
        err = None
        try:
            return MC.confirm_info(card, repo_id, token, private, api_factory=factory, local=local)
        except Exception as e:  # noqa: BLE001 - the hub, the connection
            err = hide(f"Could not look at the repo: {type(e).__name__}: {e}", token)
        raise ApiError(502, "hub", err)

    def plan_view(repo_id: str, info: dict) -> dict:
        public = (info["exists"] and not info["private"]) or (not info["exists"] and not info["create_private"])
        return {"repo_id": repo_id, "exists": bool(info["exists"]),
                "visibility": None if not info["exists"] else ("private" if info["private"] else "public"),
                "will_create": not info["exists"], "private": bool(info["create_private"]),
                "files": [{"name": rel, "size": int(size)} for rel, size in info["files"]],
                "readme_replaced": bool(info["exists"]), "public_warning": public,
                "manifest_hash": MC.plan_hash(repo_id, info)}

    @api.post("/runs/{run_id}/card/upload/plan")
    def api_card_plan(run_id: str, body=Depends(json_body)) -> Response:
        """{"repo_id", "private", "allow_job_name"?, "token"?}: what an upload would send and where (the repo's
        existence and visibility through the hub client), bound to manifest_hash. Nothing is created or uploaded."""
        b = as_dict(body)
        only(b, {"repo_id", "private", "allow_job_name", "token"})
        factory = client()
        repo_id, private, allow, token = upload_inputs(b)
        run, folder = run_folder(run_id)
        lock = MC.card_lock(folder, name_of(run))
        if not lock.acquire(blocking=False):
            raise ApiError(409, "busy", MC.CARD_BUSY)
        try:
            card, local = ready_card(folder, allow, token, run)
            info = hub_info(card, repo_id, token, private, factory, local)
        finally:
            lock.release()
        return reply(plan_view(repo_id, info))

    @api.post("/runs/{run_id}/card/upload")
    def api_card_upload(run_id: str, body=Depends(json_body)) -> Response:
        """{"repo_id", "private", "allow_job_name"?, "manifest_hash", "upload_key", "confirm": true, "token"?}: the
        upload, as a background job, after the card, the repo and its visibility are checked again under the card lock
        (409 `changed` when anything differs from the plan; nothing uploaded). Idempotent by upload_key."""
        b = as_dict(body)
        only(b, {"repo_id", "private", "allow_job_name", "manifest_hash", "upload_key", "confirm", "token"})
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to upload.')
        factory = client()
        key = b.get("upload_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise bad("upload_key: 8 to 80 letters, digits, - or _ (one per press).")
        want = b.get("manifest_hash")
        if not isinstance(want, str) or not re.fullmatch(r"[0-9a-f]{64}", want):
            raise bad("manifest_hash: the plan's.")
        repo_id, private, allow, token = upload_inputs(b)
        fp = fingerprint({"run": run_id, **{k: b.get(k) for k in ("repo_id", "private", "allow_job_name",
                                                                   "manifest_hash")}})
        got = keys.begin(key, fp)
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This upload is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "upload_key_reused", "This upload_key was already used for another upload; make a new "
                                                     "one for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer = None
        try:
            run, folder = run_folder(run_id)
            lock = MC.card_lock(folder, name_of(run))
            if not lock.acquire(blocking=False):
                raise ApiError(409, "busy", MC.CARD_BUSY)
            once = threading.Lock()  # (the card lock is let go exactly once: by the upload's thread, or here)

            def let_go():
                if once.acquire(blocking=False):
                    lock.release()

            handed, jid = False, None
            try:
                card, local = ready_card(folder, allow, token, run)
                info = hub_info(card, repo_id, token, private, factory, local)
                if MC.plan_hash(repo_id, info) != want:
                    raise ApiError(409, "changed", "The card, the repo or its visibility changed after the plan; "
                                                   "nothing was uploaded. Look at the plan again.")
                job = jobs.add(run.canonical, repo_id)
                jid = job["id"]

                def go(token=token):
                    try:
                        url = MC.upload_card(card, repo_id, token, private, "", allow, confirmed=info,
                                             api_factory=factory, held=True, job_dir=folder, name=name_of(run))
                        jobs.end(jid, state="done", outcome="done", url=url, message=f"Uploaded: {url}")
                    except MC.UploadFailed as e:
                        jobs.end(jid, state="failed", outcome=e.outcome, message=hide(str(e), token))
                    except Exception as e:  # noqa: BLE001 - a check before anything was sent
                        jobs.end(jid, state="failed", outcome=MC.FAILED_NOTHING,
                                 message=hide(f"Not uploaded: {e}", token))
                    except BaseException:  # (the thread is being torn down mid-upload: what it sent is not known)
                        jobs.end(jid, state="failed", outcome=MC.MAY_HAVE,
                                 message="The upload was cut off; it may have gone through. Look at the repo before "
                                         "you upload again.")
                        raise
                    finally:
                        token = None
                        let_go()

                jobs.spawn(go)
                handed = True
                answer = {"job": job, "repeat": False}
                return reply(answer, 202)
            finally:
                if not handed:
                    if jid is not None:  # (the job was made, its thread never started: nothing was sent)
                        jobs.end(jid, state="failed", outcome=MC.FAILED_NOTHING,
                                 message="Not uploaded: the upload could not be started.")
                    let_go()
        finally:
            keys.finish(key, answer, 202)

    @api.get("/runs/{run_id}/card/upload/jobs/{jid}")
    def api_card_upload_job(run_id: str, jid: str) -> Response:
        """An upload of this run (another run's job id answers 404)."""
        run = ui.resolver.resolve_any(run_id)  # (a race configuration's uploads carry its own id)
        view = jobs.view(jid)
        if view is None or run is None or view.get("run") != run.canonical:
            raise ApiError(404, "job", "No such upload of this run (the server keeps the uploads of the last day).")
        return reply({"job": view})
