"""Phase 6 fakes for scripts/demo_runs.py: every vast.ai page of the new UI over made-up services, inside the demo's
folder (DIR), with no network.

- vast.ai itself is DemoVast, the opener of a real rulz_market.Api (the only thing that talks HTTP): offers (favorites,
  an ignored machine, a dear one, one whose rent answer is lost), the account's instances (4242, 5150, 7070), its
  credit, ssh keys, templates and billed charges. Its key is a made-up text. A rent creates an instance in DemoVast; a
  stop, start or destroy changes DemoVast only.
- The Market (rentals.json, market.json, rent intents) is the real rulz_market.Market over it, its folder DIR/vast.
- The shared machine list is DIR/vast/vast-machines.json (RULZ_VAST_MACHINES_FILE, set by demo_runs.env_for).
- The account watch (DemoWatch) reads the Market as vastui.AccountWatch does, with alerts; its spend ledger is the real
  rulztrainer.ledger.Ledger over DIR/vast/ledger rows made at build (30 days).
- The instances answer the Fleet as test_vast_send's Machine does (snapshot, start, record, update, stop...), and
  4242's run folder answers the relay (status, log, pictures, LoRA) from DIR/vast/instances/4242.
- Send to vast.ai is the real rulz_send.SendManager over the demo's Fleet and Market, with test_vast_send's FakeFiles
  (no upload leaves the PC) and an inline executor; DemoWorld.tick() moves the Fleet and the sends on (serve runs it
  every few seconds in a thread; the tests call it).
- Render on this PC is DemoHelpers (no process, no GPU)."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

APP = Path(__file__).resolve().parents[1]
for _p in (APP / "scripts" / "vast", APP / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEMO_KEY = "demo-key-not-a-real-one"  # (DemoVast checks it is this text: never a real key)
DEMO_PUBKEY = "ssh-ed25519 AAAAC3NzaDemoKeyNotReal demo@pc"
LOST_OFFER = 9_000_001  # the offer whose rent answer is lost: the rent answers "pending", the instance shows up later
LIVE, OLD, SPARE = 4242, 5150, 7070
SPARE_JOB, SPARE_RUN = "spare-run", "spare-run-20261129-080000"


def offer_row(i, machine, gpu, ram_gb, price, **kw) -> dict:
    """One offer as vast.ai's bundles answer gives it."""
    row = {"id": i, "ask_contract_id": i, "machine_id": machine, "host_id": machine + 1000, "gpu_name": gpu,
           "num_gpus": 1, "gpu_ram": ram_gb * 1024, "gpu_total_ram": ram_gb * 1024, "dph_total": price,
           "dph_base": round(price * 0.85, 3), "storage_total_cost": round(price * 0.15, 3), "min_bid": round(price / 2, 3),
           "dlperf": ram_gb * 2.0, "dlperf_per_dphtotal": ram_gb * 2.0 / price, "flops_per_dphtotal": 160.0,
           "total_flops": ram_gb * 3.0, "reliability2": 0.995, "inet_up": 800, "inet_down": 2000, "inet_up_cost": 0.01,
           "inet_down_cost": 0.01, "cpu_name": "AMD EPYC (demo)", "cpu_cores": 32, "cpu_cores_effective": 16,
           "cpu_ram": 128000, "cpu_ghz": 3.1, "disk_bw": 3000, "disk_space": 800, "disk_name": "NVMe",
           "pcie_bw": 24, "pci_gen": 4, "gpu_mem_bw": 1500, "bw_nvlink": 0, "cuda_max_good": 12.9,
           "driver_version": "575.1", "os_version": "22.04", "geolocation": "Texas, US", "verification": "verified",
           "hosting_type": 1, "static_ip": True, "direct_port_count": 20, "duration": 30 * 86400, "mobo_name": "X",
           "rentable": True}
    row.update(kw)
    return row


OFFERS = [
    offer_row(9_000_101, 31001, "RTX 5090", 32, 0.62, geolocation="Oregon, US"),
    offer_row(9_000_102, 31002, "RTX 5090", 32, 0.58, geolocation="Quebec, CA"),
    offer_row(9_000_103, 31003, "RTX PRO 6000", 96, 1.15, geolocation="Frankfurt, DE"),  # a favorite (in the list)
    offer_row(9_000_104, 31004, "RTX 4090", 24, 0.36, geolocation="Warsaw, PL"),  # a favorite, cheap
    offer_row(9_000_105, 31005, "RTX 3090", 24, 0.19, geolocation="Lagos, NG"),  # an ignored machine: never shown
    offer_row(9_000_106, 31006, "H100 SXM", 80, 2.10, geolocation="Virginia, US"),
    offer_row(9_000_107, 31007, "A100 SXM4", 80, 1.05, geolocation="Tokyo, JP"),
    offer_row(9_000_108, 31008, "RTX 4060 Ti", 16, 0.12, geolocation="Lisbon, PT"),  # too small for most runs
    offer_row(LOST_OFFER, 31009, "RTX 5090", 32, 0.60, geolocation="Texas, US"),  # its rent answer gets lost
]
FAVORITES = [(31003, "RTX PRO 6000", "demo: fast downloads, 1.9 s/step on Krea 2", 1.15),
             (31004, "RTX 4090", "demo: steady, good value", 0.36)]
IGNORED = [(31005, "RTX 3090", "demo: 5 MB/s downloads, stalled twice")]


def inst_row(i, label, gpu, ram_gb, price, machine, *, status="running", start=None, **kw) -> dict:
    """One instance as vast.ai's instance list gives it."""
    row = {"id": i, "label": label, "actual_status": status, "intended_status": "running" if status == "running"
           else "stopped", "cur_state": status, "gpu_name": gpu, "num_gpus": 1, "gpu_ram": ram_gb * 1024,
           "dph_total": price, "storage_total_cost": round(price * 0.12, 3), "disk_space": 200,
           "image_uuid": "speedyrulz/rulztrainer:demo", "extra_env": [],
           "min_bid": round(price / 2, 3), "start_date": start or time.time() - 6 * 3600, "machine_id": machine,
           "host_id": machine + 1000, "geolocation": "Texas, US", "ssh_host": "ssh.demo.invalid", "ssh_port": 22,
           "public_ipaddr": "192.0.2.10"}
    row.update(kw)
    return row


def base_instances(now: float) -> dict:
    return {LIVE: inst_row(LIVE, "demo-current", "RTX 5090 (demo)", 32, 0.62, 31001, start=now - 3 * 3600),
            OLD: inst_row(OLD, "demo-old", "RTX 4090 (demo)", 24, 0.35, 31002, start=now - 26 * 3600),
            SPARE: inst_row(SPARE, "demo-spare", "A100 SXM4 (demo)", 80, 1.05, 31007, start=now - 50 * 3600)}


class DemoVast:
    """vast.ai for rulz_market.Api: opener(method, url, headers, data, timeout) -> (status, text). Its state is in
    DIR/vast/demo_vast.json, so a rent or destroy stays across a restart of the demo server."""

    def __init__(self, root: Path):
        self.path = Path(root) / "vast" / "demo_vast.json"
        self.lock = threading.Lock()
        self.calls: list[tuple] = []
        self.state = self._load()

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            data["instances"] = {int(k): v for k, v in data["instances"].items()}
            return data
        except (OSError, ValueError, KeyError):
            return {"credit": 23.47, "next_id": 9100, "instances": base_instances(time.time()),
                    "ssh": [DEMO_PUBKEY]}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def __call__(self, method, url, headers, data, timeout):
        parts = urlsplit(url)
        path, query = parts.path, parse_qs(parts.query)
        if parts.netloc != "console.vast.ai" or headers.get("Authorization") != f"Bearer {DEMO_KEY}":
            raise AssertionError(f"the demo asked something else than its fake vast.ai: {parts.netloc}")
        body = json.loads(data) if data else None
        with self.lock:
            self.calls.append((method, path))
            return self._answer(method, path, query, body)

    def _answer(self, method, path, query, body):
        st = self.state
        ok = (200, json.dumps({"success": True}))
        if path == "/api/v0/users/current/":
            return 200, json.dumps({"id": 7, "credit": st["credit"], "balance": 0, "email": "demo@example.invalid"})
        if path == "/api/v0/bundles/":
            rows = [dict(r) for r in OFFERS]
            if isinstance(body, dict) and "ask_contract_id" in body:
                rows = [r for r in rows if r["id"] == body["ask_contract_id"].get("eq")]
            return 200, json.dumps({"offers": rows})
        if path == "/api/v0/ssh/":
            if method == "POST":
                st["ssh"].append(str((body or {}).get("ssh_key") or ""))
                self.save()
                return ok
            return 200, json.dumps([{"public_key": k} for k in st["ssh"]])
        if path == "/api/v0/template/":
            return 200, json.dumps({"templates": []})
        if path == "/api/v0/users/me/invoices/":
            return 200, json.dumps({"invoices": self.charges(query)})
        if path == "/api/v1/instances/":
            return 200, json.dumps({"instances": [dict(r) for r in st["instances"].values()]})
        parts = [p for p in path.split("/") if p]
        if method == "PUT" and len(parts) == 4 and parts[2] == "asks":
            return self.rent(int(parts[3]), body or {})
        if len(parts) == 4 and parts[2] == "instances" and parts[3].isdigit():
            iid = int(parts[3])
            row = st["instances"].get(iid)
            if method == "GET":
                return (200, json.dumps({"instances": row})) if row else (404, json.dumps({"msg": "not found"}))
            if row is None:
                return 404, json.dumps({"msg": "no such instance"})
            if method == "DELETE":
                del st["instances"][iid]
                self.save()
                return ok
            if method == "PUT" and (body or {}).get("state") in ("running", "stopped"):
                running = body["state"] == "running"
                row.update(actual_status="running" if running else "exited", intended_status=body["state"],
                           cur_state=body["state"])
                self.save()
                return ok
            return ok
        if path.startswith("/api/v0/instances/bid_price/"):
            return ok
        return 404, json.dumps({"msg": f"the demo's vast.ai does not answer {method} {path}"})

    def rent(self, offer_id: int, body: dict):
        offer = next((o for o in OFFERS if o["id"] == offer_id), None)
        if offer is None:
            return 400, json.dumps({"success": False, "msg": "no such offer"})
        st = self.state
        iid = st["next_id"]
        st["next_id"] += 1
        st["instances"][iid] = inst_row(iid, str(body.get("label") or f"rented-{iid}"), offer["gpu_name"],
                                        offer["gpu_ram"] // 1024, offer["dph_total"], offer["machine_id"],
                                        status="running", start=time.time(), disk_space=body.get("disk") or 200)
        self.save()
        if offer_id == LOST_OFFER:  # the rent happened, but its answer is lost: the app checks the account
            return 504, "Gateway Time-out"
        return 200, json.dumps({"success": True, "new_contract": iid})

    def charges(self, query) -> list[dict]:
        now = time.time()
        out = []
        for d in range(1, 29):
            day = now - d * 86400
            out.append({"type": "instance", "description": f"Instance {LIVE} GPU (demo)", "amount": 0.62 * 8,
                        "timestamp": day, "instance_id": LIVE})
            if d < 6:
                out.append({"type": "instance", "description": f"Instance {OLD} GPU (demo)", "amount": 0.35 * 6,
                            "timestamp": day, "instance_id": OLD})
            out.append({"type": "storage", "description": "Disk (demo)", "amount": 0.08, "timestamp": day})
        return out


def demo_market(root: Path, opener: DemoVast):
    import rulz_market as mk

    ssh = Path(root) / "vast" / "ssh"
    ssh.mkdir(parents=True, exist_ok=True)
    pub = ssh / "id_ed25519.pub"
    if not pub.exists():
        pub.write_text(DEMO_PUBKEY + "\n", encoding="utf-8")
    api_ = mk.Api(opener=opener, key=DEMO_KEY, sleep=lambda s: None)
    return mk.Market(home=Path(root) / "vast", api=api_, sleep=lambda s: None, which=lambda n: "ssh", ssh_dir=ssh)


class DemoWatch:
    """vastui.AccountWatch over the demo's Market: poll() reads it (a fake: no network), snapshot() is the last read
    with its alerts; ledger: the real spend ledger over DIR/vast."""

    def __init__(self, root: Path, market):
        from rulztrainer import ledger

        self.market = market
        self.ledger = ledger.Ledger(home=Path(root) / "vast", settings_file=Path(root) / "vast" / ".rulz_settings.json")
        self.lock = threading.Lock()
        self.data: dict = {"account": None, "error": "", "at": 0.0, "key": True}
        self.dismissed: set[int] = set()
        self.stopping: dict = {}
        self.requests = 0

    def poll(self) -> dict:
        try:
            acct, err = self.market.account(), ""
        except Exception as e:  # noqa: BLE001
            acct, err = None, str(e)
        with self.lock:
            self.data = {"account": acct, "error": err, "at": time.time(), "key": True}
        if acct:
            self.ledger.record(acct)
        return self.snapshot()

    def snapshot(self) -> dict:
        with self.lock:
            data = dict(self.data)
        if data["account"] is None:
            return self.poll()
        alerts = [] if OLD in self.dismissed else [
            {"id": OLD, "text": f"Instance {OLD} (demo-old) has had no run for 2 hours and still bills $0.35/hr.",
             "at": time.time() - 600}]
        return {**data, "alerts": alerts, "stopping": dict(self.stopping)}

    def request(self) -> None:
        self.requests += 1
        self.poll()

    def follow_stop(self, market, iid) -> None:
        self.stopping[str(iid)] = time.time()

    def dismiss_alert(self, iid) -> None:
        self.dismissed.add(int(iid))


class DemoHelpers:
    """webui.render_helpers(): Render on this PC without a process or a GPU (two made-up GPUs)."""

    def __init__(self):
        self.on: dict[str, list] = {}
        self.gpus = [{"index": 0, "name": "RTX 5060 Ti (demo)", "total_gb": 16.0, "free_gb": 14.5},
                     {"index": 1, "name": "RTX 4060 Ti (demo)", "total_gb": 16.0, "free_gb": 15.0}]

    def cached_gpus(self):
        return [dict(g) for g in self.gpus]

    def list_gpus(self, force=False):
        return self.cached_gpus(), ""

    def running(self, iid):
        return str(iid) in self.on

    def view(self, iid):
        on = self.on.get(str(iid))
        return {"running": on is not None, "word": "Rendering (demo)" if on else "Off", "icon": "check_circle" if on
                else "", "level": "ok" if on else "", "text": "Demo: nothing renders here." if on else "",
                "gpu_name": on[0]["name"] if on else "", "gpus": [g["index"] for g in on or []]}

    def start(self, iid, gpus, model="", quant="", models_dir=""):
        self.on[str(iid)] = list(gpus)
        return []

    def stop(self, iid, wait=10.0):
        self.on.pop(str(iid), None)


class DemoHF:
    """rulz_files' Hugging Face bucket functions for the send dialog: no token, no bucket, nothing contacted."""

    def check_bucket_id(self, bucket):
        import rulz_files

        return rulz_files.check_bucket_id(bucket)

    def hf_token(self):
        return None

    def bucket_state(self, bucket):
        return {"id": bucket, "exists": False, "private": True, "error": "Demo: Hugging Face is not contacted."}

    def buckets(self):
        return []

    def hf_login(self, token):
        return {"ok": False, "error": "Demo: Hugging Face is not contacted."}

    def create_bucket(self, bucket, private=True):
        raise RuntimeError("Demo: Hugging Face is not contacted.")


def machines_for(root: Path) -> dict:
    """The demo's instances as test_vast_send's Machine (how they answer the Fleet's agent commands); a running job's
    loss and likeness series come from its seeded Fleet record (the Fleet copies them from each look)."""
    from demo_runs import DEMO_OLD_JOB, DEMO_REMOTE_JOB, DEMO_REMOTE_RUN_ID
    from test_vast_send import Machine

    series = {}
    for p in (Path(root) / "vast" / "fleet" / "runs").glob("*.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            series[rec["job"]] = {"losses": rec.get("losses") or [], "probes": rec.get("probes") or []}
        except (OSError, ValueError, KeyError, TypeError):
            continue

    class DemoMachine(Machine):
        def snapshot(self):
            snap = super().snapshot()
            if self.running in series:
                snap["series"] = series[self.running]
            return snap

    Machine = DemoMachine  # noqa: N806
    out = {}
    live = Machine(LIVE)
    live.version = "4.100.0"
    live.datasets = ["elena"]
    live.jobs[DEMO_REMOTE_JOB] = {"job": DEMO_REMOTE_JOB, "run_id": DEMO_REMOTE_RUN_ID, "step": 150, "total": 400,
                                  "elapsed": 1800.0, "avg_loss": 0.3}
    live.running = DEMO_REMOTE_JOB
    out[str(LIVE)] = live
    old = Machine(OLD)
    old.version = "3.9.2"
    old.jobs[DEMO_OLD_JOB] = {"job": DEMO_OLD_JOB, "run_id": "old-run-20261130-090000", "step": 620, "total": 1000,
                              "elapsed": 3600.0, "avg_loss": 0.23}
    old.running = DEMO_OLD_JOB
    out[str(OLD)] = old
    spare = Machine(SPARE)
    spare.version = "4.100.0"
    spare.jobs[SPARE_JOB] = {"job": SPARE_JOB, "run_id": SPARE_RUN, "step": 300, "total": 300, "elapsed": 900.0,
                             "avg_loss": 0.2, "final": "done"}
    out[str(SPARE)] = spare
    return out


def instance_remote(world: "DemoWorld", inst: dict):
    """The route to a demo instance (Fleet.remote_for): relay reads of a job folder that is on disk come from
    demo_runs.DemoFleetRemote; everything else is answered by the instance's Machine (an unknown command is refused)."""
    from demo_runs import DemoFleetRemote
    from test_vast_send import FakeRemote

    iid = str(inst["id"])
    machine = world.machine(iid)
    folder = DemoFleetRemote(world.root, iid)

    class DemoInstanceRemote(FakeRemote):
        out = folder.out

        def agent(self, *args, config=None, retry=True, timeout="auto"):
            if args and args[0] in ("job", "log", "files") and len(args) > 1 and folder.job_dir(args[1]) is not None:
                return folder.agent(*args, config=config, retry=retry, timeout=timeout)
            try:
                return super().agent(*args, config=config, retry=retry, timeout=timeout)
            except AssertionError:
                from demo_runs import DemoDone

                return DemoDone(err=f"[refused] Demo: {args[0] if args else ''} is not answered here", code=1)
            except KeyError as e:  # (a job the fake instance does not hold: refused, as rulz_agent does)
                from demo_runs import DemoDone

                return DemoDone(err=f"[refused] no job {e.args[0] if e.args else ''} on this instance", code=1)

    return DemoInstanceRemote(machine)


def demo_send(target, items, where, *, progress=None, marks=None, **kw):
    """Fleet.send for the demo (a dataset upload): nothing leaves the PC, the instance's Machine just holds it now."""
    for _, name in items:
        target.machine.datasets.append(name)
        if (marks or {}).get(name):
            target.machine.marks[name] = marks[name]
    if progress:
        progress(1000, 0)


class DemoWorld:
    """The demo's vast.ai side, made once per server: DemoVast, the Market, the account watch, the Fleet (demo_runs'
    DemoFleet over the instances' Machines), the SendManager and the render helpers."""

    def __init__(self, root: Path):
        import rulz_send
        from demo_runs import demo_fleet
        from test_vast_send import FakeFiles

        self.root = Path(root)
        self.opener = DemoVast(self.root)
        self.market = demo_market(self.root, self.opener)
        self.watch = DemoWatch(self.root, self.market)
        self._machines: dict = {}
        self._machine_lock = threading.Lock()
        self.fleet = demo_fleet(self.root, world=self)
        self.files = FakeFiles()
        self.manager = rulz_send.SendManager(home=self.root / "vast", fleet=self.fleet, market=self.market,
                                             files=self.files, sleep=lambda s: None,
                                             executor=lambda iid, mark, func: func())
        self.helpers = DemoHelpers()
        self.hf = DemoHF()
        self.tick_lock = threading.Lock()
        self.ticks = 0

    def machine(self, iid: str):
        with self._machine_lock:
            if not self._machines:
                self._machines.update(machines_for(self.root))
                for m in self._machines.values():
                    self._adopt(m)
            if str(iid) not in self._machines:
                from test_vast_send import Machine

                m = Machine(int(iid))
                m.version = "4.100.0"
                self._machines[str(iid)] = m
                self._adopt(m)
            return self._machines[str(iid)]

    def _adopt(self, m) -> None:
        """A fake instance made after a restart of the demo server takes the runs the Fleet's records say run on it
        (a queued run dispatched before the restart), so its looks and `record` answer them as that run."""
        try:
            recs = self.fleet.runs(instance=str(m.id))
        except Exception:  # noqa: BLE001  (no Fleet yet: nothing to take)
            return
        for rec in recs:
            job = rec.get("job")
            if rec.get("state") == "running" and job and job not in m.jobs:
                m.jobs[job] = {"job": job, "run_id": rec.get("run_id") or f"{job}-demo",
                               "step": int(rec.get("step") or 10), "total": int(rec.get("total") or 100),
                               "elapsed": float(rec.get("elapsed") or 10.0), "avg_loss": 0.3}
                m.running = job

    def list_instances(self) -> list[dict]:
        """vastai show instances --raw, as the Fleet's discovery reads it (from DemoVast)."""
        with self.opener.lock:
            return [dict(r) for r in self.opener.state["instances"].values()]

    def tick(self) -> None:
        """One look: the live run moves on a step, the Fleet looks at every instance, the sends move on."""
        from demo_runs import DEMO_REMOTE_JOB

        with self.tick_lock:
            self.ticks += 1
            live = self.machine(str(LIVE))
            job = live.jobs.get(DEMO_REMOTE_JOB)
            if job is not None and live.running == DEMO_REMOTE_JOB and job["step"] < job["total"] - 1:
                job["step"] += 1
                self._write_step(job["step"])
            self.fleet.tick()
            self.fleet.drain()
            self.manager._rows(fresh=True)  # (the demo's account changes at once: no minute-long listing cache)
            self.manager.tick()
            self.watch.poll()

    def _write_step(self, step: int) -> None:
        """The live job folder's status.json follows the instance's step (what the relay shows)."""
        from demo_runs import DEMO_REMOTE_JOB, demo_instance_dir

        path = demo_instance_dir(self.root, str(LIVE)) / "output" / DEMO_REMOTE_JOB / "status.json"
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            st["step"] = step
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st), encoding="utf-8")
            tmp.replace(path)
        except (OSError, ValueError):
            pass

    def start_ticker(self, every: float = 4.0) -> threading.Thread:
        def loop():
            while True:
                try:
                    self.tick()
                except Exception as e:  # noqa: BLE001  (a demo look that failed: the next one tries again)
                    print(f"[demo] tick: {e!r}", file=sys.stderr, flush=True)
                time.sleep(every)

        t = threading.Thread(target=loop, name="rulz-demo-tick", daemon=True)
        t.start()
        return t

    def vast_hooks(self):
        from rulztrainer.app import vastroutes

        return vastroutes.VastHooks(market=lambda: self.market, has_key=lambda: True, watch=self.watch,
                                    manager=lambda: self.manager, fleet=lambda: self.fleet,
                                    ledger=lambda: self.watch.ledger, rent_warnings=lambda *a: [])

    def send_hooks(self):
        from rulztrainer.app import sendroutes

        return sendroutes.SendHooks(manager=lambda: self.manager, market=lambda: self.market, has_key=lambda: True,
                                    watch=self.watch, files=lambda: self.hf, hf_signed_in=lambda: False,
                                    refresh_zips=lambda cfg: [], version="demo", warnings=lambda cfg: [],
                                    rent_warnings=lambda *a: [])


DONE_JOB, DONE_RUN = "old-done", "old-done-20261120-100000"


def seed_vast(root: Path) -> dict:
    """At build: the machine lists (DIR/vast/vast-machines.json), the Market's record of 4242 as rented by this app,
    30 days of spend ledger rows, DemoVast's state, the spare instance's ended run (not downloaded) and an ended run of
    5150 downloaded into DIR/fleet/5150/old-done (Remove with files takes it, through the demo's recycle bin)."""
    import rulz_machines
    import rulz_market as mk

    from rulztrainer import ledger

    root = Path(root)
    vast = root / "vast"
    vast.mkdir(parents=True, exist_ok=True)
    if not rulz_machines.path().resolve().is_relative_to(root.resolve()):  # (never the user's real shared list)
        raise RuntimeError("RULZ_VAST_MACHINES_FILE does not point into the demo folder (see demo_runs.env_for).")
    for mid, gpu, note, dph in FAVORITES:
        rulz_machines.favorite(mid, note, gpu, None, dph)
    for mid, gpu, note in IGNORED:
        rulz_machines.ignore(mid, note, gpu, None)
    opener = DemoVast(root)
    opener.save()
    now = time.time()
    (vast / "rentals.json").write_text(json.dumps({"rentals": [
        {"id": LIVE, "label": "demo-current", "machine_id": 31001, "price": 0.62, "real_price": 0.62,
         "rented": now - 3 * 3600, "note": "demo"}], "intents": []}, indent=1), encoding="utf-8")
    insts = [mk.parse_instance(r) for r in base_instances(now).values()]
    lines = []
    for h in range(30 * 24, 0, -1):  # (one row an hour, written at once)
        t = now - h * 3600
        here = [i for i in insts if i["id"] == LIVE or (i["id"] == OLD and h < 5 * 24) or (i["id"] == SPARE and h < 50)]
        lines.append(json.dumps(ledger.row_from_snapshot({"credit": round(23.47 + h * 0.4, 2), "instances": here}, t),
                                separators=(",", ":")))
    (vast / ledger.LEDGER_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    from demo_runs import config, write_json

    home = vast / "fleet"
    rec = {"key": f"{SPARE}-{SPARE_RUN}", "instance": SPARE, "job": SPARE_JOB, "run_id": SPARE_RUN,
           "gpu": "A100 SXM4 (demo)", "dph": 1.05, "first_seen": now - 40 * 3600, "started": now - 40 * 3600,
           "ended": now - 39 * 3600, "state": "done", "step": 300, "total": 300, "loss": 0.2, "avg_loss": 0.2,
           "cost": 1.05, "config": config(SPARE_JOB, Path("output"), 300), "fill": False}
    write_json(home / "runs" / f"{rec['key']}.json", rec)
    folder = root / "fleet" / str(OLD) / DONE_JOB
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    (folder / "train.log").write_text("[demo] an ended run, downloaded\n", encoding="utf-8")
    (folder / f"{DONE_JOB}.safetensors").write_bytes(b"demo" * 65536)
    from demo_runs import picture

    picture(folder / "samples" / "step000200_0.png", 3)
    done = {"key": f"{OLD}-{DONE_RUN}", "instance": OLD, "job": DONE_JOB, "run_id": DONE_RUN,
            "gpu": "RTX 4090 (demo)", "dph": 0.35, "first_seen": now - 9 * 86400, "started": now - 9 * 86400,
            "ended": now - 9 * 86400 + 5400, "state": "done", "step": 200, "total": 200, "loss": 0.18,
            "avg_loss": 0.19, "cost": 0.53, "config": config(DONE_JOB, Path("output"), 200), "fill": False,
            "folder": str(folder), "downloaded": now - 9 * 86400 + 6000}
    write_json(home / "runs" / f"{done['key']}.json", done)
    return {"removable": done["key"],"instances": [LIVE, OLD, SPARE], "destroyable": SPARE, "lost_offer": LOST_OFFER,
            "offers": [o["id"] for o in OFFERS]}
