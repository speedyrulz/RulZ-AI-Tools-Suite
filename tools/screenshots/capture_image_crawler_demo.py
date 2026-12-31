r"""All five catalog screenshots of RulZ Image Crawler, without a GPU or a model.

    VENV\python.exe -B capture_image_crawler_demo.py --images R:\Pictures\Wallpapers --work "R:\Image Crawler" ^
        --out R:\out\rulz-image-crawler

VENV is any venv with the app's packages, Playwright and its Chromium, for example the launcher's install
("%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Crawler\.venv"); the app itself is imported from this checkout.

* The detection engine is replaced by a scripted stand-in: "Generate checklist" returns a fixed checklist for
  "landscapes with mountains", and each picture is judged by the name make_demo_images.py gave it (mountain
  titles match, the rest don't). The confidence figures and reasons are scripted. No llama-server is started.
* 01-matches, 02-checklist, 03-light-mode: a scan of the --images folder (matches, the checklist before a scan,
  progress and matches in light mode).
* 04-website: the website options filled in (https://example.com/gallery is only typed, never crawled).
  05-website-run: the finished crawl of a tiny two-page gallery of the demo pictures, served on 127.0.0.1 with one
  broken image link for the Problems list (Playwright's downloader can't resolve *.localhost names).
* Settings, sign-ins, queue, saved checklists and output all go to --work, which is cleared first. APPDATA,
  LOCALAPPDATA, USERPROFILE and TEMP point there too. Paths are shown relative to the parent of --work, as R:\...
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import html
import http.server
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent / "apps" / "rulz-image-crawler"
sys.path.insert(0, str(APP))  # crawler_app and image_detection from this checkout, not the install's
sys.path.insert(0, str(HERE))
from demo_guard import MARK, free_port, own_folder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, help="demo pictures from make_demo_images.py --names titles")
ap.add_argument("--work", required=True, help="a folder of this script's own (cleared): settings, site, output")
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=18791)
ap.add_argument("--site-port", type=int, default=18792)
ap.add_argument("--typed-url", default="https://example.com/gallery")
ap.add_argument("--prompt", default="landscapes with mountains")
a = ap.parse_args()

work, out, images = Path(a.work).absolute(), Path(a.out), Path(a.images).absolute()
pictures = sorted(images.glob("*.jpg"))
if not pictures:
    sys.exit(f"no .jpg pictures in {images}: run make_demo_images.py --names titles first")
free_port(a.port)
free_port(a.site_port)
own_folder(work)
for child in work.iterdir():
    if child.name != MARK:
        shutil.rmtree(child) if child.is_dir() else child.unlink()
out.mkdir(parents=True, exist_ok=True)

# The browsers stay where Playwright installed them; every other profile folder is a new one under --work.
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"))
for var, name in (("APPDATA", "roaming"), ("LOCALAPPDATA", "local"), ("USERPROFILE", "home"), ("HOME", "home"),
                  ("TEMP", "temp"), ("TMP", "temp")):
    (work / "profile" / name).mkdir(parents=True, exist_ok=True)
    os.environ[var] = str(work / "profile" / name)
os.environ.update(CUDA_VISIBLE_DEVICES="-1", RULZ_SEND_DIR="")
for var in [v for v in os.environ if v.startswith("CRAWLER_") or v in ("CACHE_PATH", "LLAMA_URL", "LLAMA_URLS")]:
    del os.environ[var]
# A subst drive must stay a drive letter: resolved, it is a folder below the Windows user's own.
os.path.realpath = lambda p, **_: os.path.abspath(p)

import uvicorn  # noqa: E402
from playwright.async_api import BrowserType as AsyncBrowserType  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from crawler_app.config import AppSettings  # noqa: E402
from crawler_app.server import create_app  # noqa: E402

for mod in ("crawler_app.server", "image_detection"):
    assert Path(sys.modules[mod].__file__).absolute().is_relative_to(APP.absolute()), f"{mod} is not this checkout's"

# The app's own crawl browser (headless) without the GPU.
_launch = AsyncBrowserType.launch


async def _launch_no_gpu(self, *args, **kwargs):
    kwargs["args"] = [*kwargs.get("args", []), "--disable-gpu"]
    return await _launch(self, *args, **kwargs)


AsyncBrowserType.launch = _launch_no_gpu

# ---- the demo site: two gallery pages of demo pictures ----
site = work / "site"
(site / "gallery" / "photos").mkdir(parents=True)
names: dict[str, str] = {}  # sha256 -> picture name, for the stand-in's verdicts
for p in pictures:
    data = p.read_bytes()
    names[hashlib.sha256(data).hexdigest()] = p.stem
    (site / "gallery" / "photos" / p.name.replace(" ", "-").lower()).write_bytes(data)
half = (len(pictures) + 1) // 2


def page(title: str, pics: list[Path], extra: str) -> str:
    imgs = "\n".join(
        f'<figure><img src="photos/{html.escape(p.name.replace(" ", "-").lower())}" width="320">'
        f"<figcaption>{html.escape(p.stem)}</figcaption></figure>" for p in pics)
    return f"<!doctype html><html><head><title>{title}</title></head><body><h1>{title}</h1>\n{imgs}\n{extra}</body></html>"


(site / "gallery" / "index.html").write_text(
    page("Demo gallery", pictures[:half], '<a href="page-2.html">Next page</a> <a href="/about.html">About</a>'),
    encoding="utf-8")
(site / "gallery" / "page-2.html").write_text(
    page("Demo gallery, page 2", pictures[half:],
         '<img src="photos/sunset-99.jpg" width="320"><a href="index.html">First page</a>'), encoding="utf-8")
(site / "about.html").write_text("<!doctype html><p>A demo site.</p>", encoding="utf-8")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


# ---- the stand-in for image_detection.DetectionService ----
RUBRIC = (
    "SUBJECT: a natural outdoor scene. REQUIRE: at least one mountain must be visible; the mountain must be a "
    "natural landform with a steep slope or peak; the scene must be outdoors and not indoors or digitally "
    "generated. EXCLUDE: urban scenes with buildings or roads; hills that are too low or rounded to be "
    "mountains; mountains obscured by clouds or fog; artificial structures like ski resorts or dams on the "
    "mountain; mountains in paintings or illustrations. FALSE IF: the image is indoors or a close-up of an "
    "object; no natural landform is visible; the mountain is too small or indistinct to be identified as a mountain."
)
MOUNTAINS = ("Ridge Lines", "Alpine Haze", "Lakeside", "Mountain Light", "Peaks")
YES = ["Visible mountains, natural outdoor scene, no artificial structures", "Mountain peak visible above trees",
       "Multiple mountain ranges visible, natural outdoor scene", "Steep peaks reflected in a lake"]
NO = {"Meadow": "Rolling hills, too low to be mountains", "Hillside": "Rounded hills, no steep peaks",
      "Dunes": "Sand dunes, no mountains", "Desert": "Sand dunes, no mountains",
      "Aurora": "Night sky with aurora, no mountain visible", "Northern Lights": "Aurora over flat land",
      "Bokeh": "Blurred city lights, not a landscape", "City Lights": "Blurred city lights, not a landscape",
      "Shapes": "Abstract shapes, not a landscape", "Composition": "Abstract shapes, not a landscape"}


class DemoService:
    async def health(self):
        return {"model": "demo", "server": "up", "slots_free": 2, "stats": {}}

    async def expand_tag(self, text: str):
        await asyncio.sleep(0.5)
        return {"id": "landscapes_with_mountains", "rubric": RUBRIC}

    async def classify(self, images, tags, threshold=None):
        threshold = 0.7 if threshold is None else threshold
        result = {}
        for img in images:
            await asyncio.sleep(0.25)
            name = names.get(img.id, "")
            h = int(img.id[:8], 16)
            if name.startswith(MOUNTAINS):
                match, conf, ev = True, 0.80 + (h % 20) / 100, YES[h % len(YES)]
            else:
                match, conf = False, 0.85 + (h % 14) / 100
                ev = next((v for k, v in NO.items() if name.startswith(k)), "Open sea and sky, no mountains")
            result[img.id] = {"status": "ok", "cached": False,
                              "tags": {t.id: {"match": match and conf >= threshold, "confidence": conf,
                                              "evidence": ev} for t in tags}}
        return result

    async def aclose(self):
        pass


# ---- the pictures ----
# The workspace (the parent of --work) reads as R:\ on the page, in texts and in input boxes.
ROOT = str(work.parent).rstrip("\\") + "\\"
SHOW = """([from, to]) => {
  const swap = s => s.split(from).join(to)
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  let n
  while ((n = w.nextNode())) if (n.textContent.includes(from)) n.textContent = swap(n.textContent)
  for (const e of document.querySelectorAll('input[type=text], textarea'))
    if (e.value.includes(from)) e.value = swap(e.value)
}"""
EVERYTHING = """() => document.body.innerText + '\\n' +
  [...document.querySelectorAll('input[type=text], textarea')].map(e => e.value).join('\\n')"""
# Every picture that is on screen has arrived.
LOADED = """() => [...document.images].filter(i => { const r = i.getBoundingClientRect()
  return r.width && r.bottom > 0 && r.top < innerHeight }).every(i => i.complete && i.naturalWidth > 0)"""


def capture(pg) -> None:
    base = f"http://127.0.0.1:{a.port}/"
    done = "!document.querySelector('#newBtn').classList.contains('hidden')"

    def shot(name: str, top: str, above: int = 20, bottom: str | None = None) -> None:
        """960 px high from `top`, or as high as it takes to show everything down to `bottom`."""
        pg.evaluate("document.activeElement.blur()")
        pg.set_viewport_size({"width": 1600, "height": 960})
        if bottom:
            high = pg.evaluate("([a, b]) => document.querySelector(b).getBoundingClientRect().bottom - "
                               "document.querySelector(a).getBoundingClientRect().top", [top, bottom])
            pg.set_viewport_size({"width": 1600, "height": int(high) + above + 9})
        pg.evaluate("([s, d]) => scrollTo({top: document.querySelector(s).getBoundingClientRect().top "
                    "+ scrollY - d, behavior: 'instant'})", [top, above])
        pg.wait_for_timeout(800)
        pg.wait_for_function(LOADED)
        assert "Notifications are blocked" not in pg.inner_text("body"), f"a headless-only hint shows on {name}"
        pg.evaluate(SHOW, [ROOT, "R:\\"])
        text = pg.evaluate(EVERYTHING)
        assert "\\Users\\" not in text and (ROOT == "R:\\" or ROOT not in text), f"a private path is on {name}"
        assert not pg.locator(".error:visible, #engineBanner:visible").count(), f"an error shows on {name}"
        pg.screenshot(path=str(out / name))
        print("saved", out / name, flush=True)

    def checklist(source: str, where: str) -> None:
        pg.goto(base)
        pg.wait_for_selector("#modelLine:has-text('Model ready')")
        pg.check(f"input[type=radio][value={source}]")
        pg.fill("#url" if source == "web" else "#folderPath", where)
        pg.fill(".d-prompt", a.prompt)
        pg.click(".d-gen")
        pg.wait_for_function("document.querySelector('.r-rubric').value.length > 20")

    def run() -> None:
        pg.click("#startBtn")
        pg.wait_for_function(done, timeout=120000)
        pg.wait_for_selector("#tabReview:visible")
        pg.wait_for_selector("#exportBtnOpen:visible")

    checklist("folder", str(images))
    run()
    assert pg.locator("#grid .card").count() >= 6, "too few matches: are the pictures named by --names titles?"
    shot("01-matches.png", "#results")
    pg.click("#themeBtn")
    shot("03-light-mode.png", "#progress")
    pg.click("#themeBtn")

    checklist("folder", str(images))
    pg.click(".r-save")
    pg.wait_for_selector("#savedSelect:visible")
    pg.evaluate("document.querySelector('.r-save-note').textContent = ''")
    shot("02-checklist.png", "#setup h2", 16, "#testHint")

    checklist("web", a.typed_url)
    pg.check("#stayInPath")
    shot("04-website.png", "#setup h2", 16, "#signinPanel")

    checklist("web", f"http://127.0.0.1:{a.site_port}/gallery/")
    pg.check("#stayInPath")
    pg.fill("#delay", "0.5")
    run()
    pg.click("#errorsBox summary")
    shot("05-website-run.png", "#progress")


app = create_app(AppSettings(
    output_dir=work / "output", checklists_path=work / "checklists.json", queue_path=work / "queue.json",
    sessions_dir=work / "sessions", export_settings_path=work / "export_settings.json"), service=DemoService())
site_server = http.server.ThreadingHTTPServer(("127.0.0.1", a.site_port), functools.partial(Quiet, directory=str(site)))
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning"))
serving = threading.Thread(target=server.run, daemon=True)
try:
    threading.Thread(target=site_server.serve_forever, daemon=True).start()
    serving.start()
    deadline = time.monotonic() + 60
    while not server.started:
        if not serving.is_alive() or time.monotonic() > deadline:
            sys.exit("the app did not start")
        time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        pg = browser.new_page(viewport={"width": 1600, "height": 960})
        # A headless browser reports notifications as blocked and the page says so; a first visit has not been asked.
        pg.add_init_script("Object.defineProperty(Notification, 'permission', {get: () => 'default'})")
        capture(pg)
        browser.close()
finally:
    server.should_exit = True
    if serving.is_alive():
        serving.join(20)
    site_server.shutdown()
    site_server.server_close()
