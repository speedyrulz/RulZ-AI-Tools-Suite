"""The committed build of the new UI (web/dist): its stamp matches the sources, the files the server expects are there,
it stays small, and the sources use no raw colour values (colours come from the design guide's tokens)."""
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DIST = WEB / "dist"
GUIDE_DIR = WEB / "src" / "guide"  # copied from the design guide export; the only place raw colours may live
MAX_DIST_BYTES = 3 * 1024 * 1024
PNG_HEAD = bytes([0x89, 0x50, 0x4E, 0x47, 0x00])  # includes a zero byte on purpose


def _buildstamp():
    # Loaded by path so this test does not depend on what rulztrainer/app/__init__.py imports.
    spec = importlib.util.spec_from_file_location("rulz_buildstamp", ROOT / "rulztrainer" / "app" / "buildstamp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_web(web: Path, data: bytes, with_public: bool = True) -> None:
    (web / "src" / "deep").mkdir(parents=True)
    for f in ("index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json", "tsconfig.node.json"):
        (web / f).write_bytes(data)
    (web / ".env").write_bytes(b"VITE_A=1" + data)
    (web / ".env.local").write_bytes(b"VITE_B=2" + data)
    (web / "TSCONFIG.JSON").write_bytes(b"not hashed")  # tsconfig*.json is matched case-sensitively
    (web / ".envrc").write_bytes(b"not hashed")
    (web / "src" / "a.ts").write_bytes(data)
    (web / "src" / "deep" / "b.tsx").write_bytes(data)
    if with_public:
        (web / "public").mkdir()
        (web / "public" / "p.png").write_bytes(PNG_HEAD + data)


def test_build_stamp_matches_sources():
    bs = _buildstamp()
    stamp_file = DIST / "BUILD_STAMP"
    assert stamp_file.is_file(), "web/dist/BUILD_STAMP is missing: run `npm run build` in apps/RulzTrainer/web"
    committed = stamp_file.read_text(encoding="ascii").strip()
    assert committed == bs.compute_stamp(WEB), (
        "web/ sources changed without a rebuild: run `npm run build` in apps/RulzTrainer/web and commit web/dist")


def test_stamp_ignores_line_endings(tmp_path):
    bs = _buildstamp()
    _make_web(tmp_path / "lf", b"a\nb\n")
    _make_web(tmp_path / "crlf", b"a\r\nb\r\n")
    assert bs.compute_stamp(tmp_path / "lf") == bs.compute_stamp(tmp_path / "crlf")


def test_stamp_file_set(tmp_path):
    bs = _buildstamp()
    _make_web(tmp_path / "w", b"a\nb\n")
    assert bs.stamp_files(tmp_path / "w") == sorted([
        ".env", ".env.local", "index.html", "package-lock.json", "package.json", "public/p.png", "src/a.ts",
        "src/deep/b.tsx", "tsconfig.json", "tsconfig.node.json", "vite.config.ts"])
    _make_web(tmp_path / "nopub", b"x\n", with_public=False)
    assert not any(f.startswith("public/") for f in bs.stamp_files(tmp_path / "nopub"))


def test_python_and_js_stamps_agree(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    bs = _buildstamp()
    for name, data in (("lf", b"a\nb\n\r\rc\n"), ("crlf", b"a\r\nb\r\n\r\rc\r\n")):
        web = tmp_path / name
        _make_web(web, data)
        (web / "scripts").mkdir()
        shutil.copy(WEB / "scripts" / "stamp.mjs", web / "scripts" / "stamp.mjs")
        subprocess.run([node, str(web / "scripts" / "stamp.mjs")], check=True, capture_output=True)
        js = (web / "dist" / "BUILD_STAMP").read_text(encoding="ascii")
        assert js == bs.compute_stamp(web), name


def test_index_html_has_token_placeholder_and_stable_assets():
    index = (DIST / "index.html").read_text(encoding="utf-8")
    assert '<meta name="rulz-token" content="__RULZ_TOKEN__"' in index
    assert "/app/assets/index.js" in index
    assert "/app/assets/index.css" in index
    for name in ("index.js", "vendor.js", "index.css", "charts.js"):
        assert (DIST / "assets" / name).is_file(), name
    assert (DIST / "mark.png").is_file() and (DIST / "mark-light.png").is_file()
    # no content hashes in the file names; charts.js is the lazily loaded ECharts chunk (phase 2)
    assert sorted(p.name for p in (DIST / "assets").iterdir()) == ["charts.js", "index.css", "index.js", "vendor.js"]


def test_dist_stays_under_three_megabytes():
    total = sum(p.stat().st_size for p in DIST.rglob("*") if p.is_file())
    assert total <= MAX_DIST_BYTES, f"web/dist is {total} bytes, over the 3 MB alarm"


_RAW_COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla|hwb|lab|lch|oklab|oklch)\(", re.IGNORECASE)


def test_sources_use_no_raw_colour_values():
    bad = []
    for path in sorted((WEB / "src").rglob("*")):
        if not path.is_file() or GUIDE_DIR in path.parents or path.suffix not in {".ts", ".tsx", ".css", ".js"}:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _RAW_COLOUR.search(line):
                bad.append(f"{path.relative_to(WEB).as_posix()}:{n}: {line.strip()}")
    index = (WEB / "index.html").read_text(encoding="utf-8")
    bad += [f"index.html: {m.group(0)}" for m in _RAW_COLOUR.finditer(index)]
    assert not bad, "raw colour values (use the guide's tokens):\n" + "\n".join(bad)
