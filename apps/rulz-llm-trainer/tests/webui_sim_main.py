"""Main file for NiceGUI's user simulation: the WebUI's pages and routes, as `webui.py` registers them.

With RULZLLM_SIM_SHAPE=one|two_copies|split it also sets the app up for a look in a browser without a GPU: two fake
cards, the fake trainer for every job (training, fit check, fit plan, data check) writing that shape's status.json,
fit.json, plan.json and report.json, and a fake run already going that the Monitor shows. Start it by hand:

    set RULZLLM_SIM_SHAPE=two_copies & set RULZLLM_APP_DIR=<empty folder> & python tests/webui_sim_main.py
"""
import os
import sys
from pathlib import Path

from nicegui import app, ui

from rulzllm.webui import app as webapp
from rulzllm.webui import theme

FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


def fake_setup(shape: str) -> None:
    """Two fake cards and the fake trainer behind every job, plus one fake run (`wait` mode: it trains until Stop)."""
    from rulzllm.webui import jobs, state

    os.environ["FAKE_SHAPE"] = shape  # the fake trainer processes inherit it
    st = state.get()
    root = st.output_root().parent / "sim"
    root.mkdir(parents=True, exist_ok=True)

    def train(cfg, job_dir, resume=False):
        return [sys.executable, FAKE, str(job_dir), "wait", "resume" if resume else "start"]

    def tool(mode):
        return lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), mode]

    st.gpus_loaded = True
    st.gpus = [{"index": 0, "name": "Fake RTX 5060 Ti", "gb": 15.9, "free_gb": 15.1},
               {"index": 1, "name": "Fake RTX 4060 Ti", "gb": 15.6, "free_gb": 14.9}]
    st.gpu, st.gpu_loaded = {"name": "Fake RTX 5060 Ti", "gb": 15.9}, True
    st.get_gpus = lambda refresh=False: st.gpus  # the pages must not look for real cards (nvidia-smi)
    st.jobs = jobs.JobManager(folder=root, cwd=root, command=train)
    st.fit = jobs.FitCheckJob(folder=root, cwd=root, command=tool("fit"))
    st.export = jobs.ExportJob(folder=root, cwd=root, command=tool("export"))
    st.prep = jobs.DataCheckJob(folder=root, cwd=root, command=tool("report"))
    st.plan = jobs.FitPlanJob(folder=root, cwd=root, command=tool("plan"))
    st.taskscores = jobs.TaskScoresJob(folder=root, cwd=root, command=tool("taskscores"))
    jobs.link_jobs(st.jobs, st.fit, st.export)
    run = st.output_root() / f"sim-{shape}"
    if not run.exists():
        st.jobs.start(run, "name: sim\n")
    st.monitor_job = str(run)


theme.setup()
webapp.register_pages()
if os.environ.get("RULZLLM_SIM_SHAPE"):
    fake_setup(os.environ["RULZLLM_SIM_SHAPE"])
ui.run(storage_secret="test", port=int(os.environ.get("RULZLLM_SIM_PORT") or 8080),
       **({"reload": False} if os.environ.get("RULZLLM_SIM_SHAPE") else {}))
if not hasattr(app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the user simulation
    app.config.reconnect_timeout = 3.0
