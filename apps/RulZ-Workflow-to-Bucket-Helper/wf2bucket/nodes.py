"""Custom node detection: core node list, repo resolution, grouping by pack."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import warnings
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import cache_get, cache_put, fetch_json
from .parser import Node

MANAGER_MAP_URL = "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/extension-node-map.json"
REGISTRY_URL = "https://api.comfy.org/nodes/{}"
FRONTEND_NODES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode", "GroupNode"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", "tests", "test", "docs", "web", "js"}


def norm_repo(url: str | None) -> str | None:
    """Normalise a git remote to https://host/owner/repo (no .git, no trailing slash)."""
    if not url:
        return None
    u = url.strip()
    m = re.match(r"^git@([^:]+):(.+)$", u)
    if m:
        u = f"https://{m.group(1)}/{m.group(2)}"
    u = re.sub(r"^(git\+)?(ssh|git|http)://(git@)?", "https://", u)
    u = re.sub(r"\.git$", "", u.rstrip("/"))
    return u


def repo_name(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def looks_like_commit(ver: str | None) -> bool:
    if not ver or not re.fullmatch(r"[0-9a-f]{7,40}", ver):
        return False
    return len(ver) >= 10 or bool(re.search(r"[a-f]", ver))


# ---------- scanning the local ComfyUI ----------

def _walk_near(tree: ast.AST, text: str, word: str):
    """ast.walk without the statements and expressions that do not hold `word` in their lines: only a few of the
    thousands of nodes in a file of node classes are about its mappings."""
    lines, line, at = [], 1, 0   # the lines with the word, in order (read as text: every line ends in \n)
    while (found := text.find(word, at)) >= 0:
        line += text.count("\n", at, found)
        lines.append(line)
        at = found + 1
    todo = [tree]
    while todo:
        n = todo.pop()
        yield n
        for c in ast.iter_child_nodes(n):
            first = getattr(c, "lineno", None)   # a comprehension or an argument list has no lines of its own
            if first is not None:
                i = bisect_left(lines, min([first, *(d.lineno for d in getattr(c, "decorator_list", ()))]))
                if i == len(lines) or lines[i] > c.end_lineno:
                    continue
            todo.append(c)


def _mapping_keys(text: str) -> set[str]:
    """Keys of NODE_CLASS_MAPPINGS assignments/updates plus new-schema node_id= values."""
    keys = set(re.findall(r"""node_id\s*=\s*["']([^"']+)["']""", text))
    if "NODE_CLASS_MAPPINGS" not in text:
        return keys
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # third-party sources: invalid escape warnings etc.
            tree = ast.parse(text)
    except SyntaxError:
        return keys

    def is_map(t):
        return isinstance(t, ast.Name) and t.id == "NODE_CLASS_MAPPINGS"

    for n in _walk_near(tree, text, "NODE_CLASS_MAPPINGS"):
        d = None
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(is_map(t) for t in targets) and isinstance(n.value, ast.Dict):
                d = n.value
            for t in targets:  # NODE_CLASS_MAPPINGS["X"] = ...
                if isinstance(t, ast.Subscript) and is_map(t.value):
                    k = t.slice
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "update" \
                and is_map(n.func.value) and n.args and isinstance(n.args[0], ast.Dict):
            d = n.args[0]
        if d is not None:
            for k in d.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
    return keys


def scan_core_nodes(comfy: str) -> set[str]:
    root = Path(comfy)
    nodes_py = root / "nodes.py"
    stamp = f"{comfy}:{nodes_py.stat().st_mtime if nodes_py.exists() else 0}"
    key = "corenodes:" + stamp
    hit = cache_get(key, max_age=7 * 86400)
    if hit is not None:
        return set(hit)
    keys: set[str] = set()
    files = [nodes_py] + list((root / "comfy_extras").glob("*.py")) + list((root / "comfy_api_nodes").rglob("*.py"))
    for f in files:
        try:
            keys |= _mapping_keys(f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    if keys:
        cache_put(key, sorted(keys))
    return keys


# custom_nodes folder -> {python file: ((time, size), node names)} of its last scan: every Analyze scans the packs, and
# reading and parsing all their files again takes about a second.
_SCANNED: dict[str, dict[str, tuple[tuple[int, int], set[str]]]] = {}


def scan_local_packs(comfy: str) -> dict[str, str]:
    """node class name -> pack folder name for every pack in custom_nodes. Reads only files that are new or changed."""
    cn = Path(comfy) / "custom_nodes"
    before = _SCANNED.get(str(cn), {})
    files: dict[str, tuple[tuple[int, int], set[str]]] = {}
    out: dict[str, str] = {}
    if not cn.is_dir():
        return out
    for pack in sorted(cn.iterdir()):
        if not pack.is_dir() or pack.name.startswith((".", "__")):
            continue
        for dirpath, dirnames, filenames in os.walk(pack):
            depth = len(Path(dirpath).relative_to(pack).parts)
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and depth < 3]
            for fn in filenames:
                if fn.endswith(".py"):
                    path = os.path.join(dirpath, fn)
                    try:
                        st = os.stat(path)
                        stamp = (st.st_mtime_ns, st.st_size)
                        known = before.get(path)
                        if known is None or known[0] != stamp:
                            known = (stamp, _mapping_keys(Path(path).read_text(encoding="utf-8", errors="replace")))
                    except OSError:
                        continue
                    files[path] = known
                    for k in known[1]:
                        out.setdefault(k, pack.name)
    _SCANNED[str(cn)] = files
    return out


def same_dir(a: str, b: str) -> bool:
    """True when both name the same folder (on Windows: any case, either slash, C:/ or C:\\, \\\\wsl.localhost)."""
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _loose_ref(git: Path, ref: str) -> Path | None:
    """The file of a loose ref (refs/heads/main) inside .git, or None for anything that could lead out of it: a
    backslash or drive (Windows reads refs\\..\\x as a path), an empty, . or .. part, a symlink on the way."""
    parts = ref.split("/")
    if "\\" in ref or ":" in ref or parts[0] != "refs" or any(p in ("", ".", "..") for p in parts):
        return None
    p = git.joinpath(*parts)
    try:
        if p.is_symlink() or not p.resolve().is_relative_to(git.resolve()):
            return None
    except (OSError, ValueError):
        return None
    return p if p.is_file() else None


def read_git_files(pack_dir: str) -> dict:
    """{'remote', 'head'} read as text from pack_dir/.git (config and HEAD, refs and packed-refs), running nothing.

    For a pack Git refuses to open: Git for Windows calls a repository inside WSL (\\\\wsl.localhost\\...) or one made
    by another user "dubious ownership". Turning that check off would let such a repository's config run programs."""
    git = Path(pack_dir) / ".git"
    try:
        if git.is_file():  # a worktree or submodule: "gitdir: <path>"
            line = git.read_text(encoding="utf-8", errors="replace").strip()
            if not line.startswith("gitdir:"):
                return {"remote": None, "head": None}
            git = (Path(pack_dir) / line[len("gitdir:"):].strip()).resolve()
        if not git.is_dir():
            return {"remote": None, "head": None}
        remote, section = None, None
        for raw in (git / "config").read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if s.startswith("["):
                section = re.sub(r"\s+", " ", s.strip("[]").strip())
            elif section == 'remote "origin"' and re.match(r"url\s*=", s):
                remote = s.split("=", 1)[1].strip().strip('"')
                break
        head = (git / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            loose = _loose_ref(git, ref)
            if loose is not None:
                head = loose.read_text(encoding="utf-8", errors="replace").strip()
            else:  # packed-refs is only compared by name, nothing is opened through the ref
                packed = git / "packed-refs"
                text = packed.read_text(encoding="utf-8", errors="replace") if packed.is_file() else ""
                head = next((ln.split(" ", 1)[0] for ln in text.splitlines() if ln.endswith(" " + ref)), None)
    except OSError:
        return {"remote": None, "head": None}
    return {"remote": norm_repo(remote), "head": head if head and _SHA_RE.fullmatch(head) else None}


def git_info(pack_dir: str) -> dict:
    """{'remote': normalised url|None, 'head': sha|None} - only if pack_dir is itself a git repo root."""
    def run(*args):
        try:
            r = subprocess.run(["git", "-C", pack_dir, *args], capture_output=True, encoding="utf-8",
                               errors="replace", timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    top = run("rev-parse", "--show-toplevel")
    if not top:
        # No Git, or Git refuses the folder (see read_git_files): read the pack's own .git as text instead.
        return read_git_files(pack_dir)
    if not same_dir(top, pack_dir):
        return {"remote": None, "head": None}  # inside someone else's repo (e.g. ComfyUI itself)
    return {"remote": norm_repo(run("remote", "get-url", "origin")), "head": run("rev-parse", "HEAD")}


def _is_core(n: Node, subgraph_ids: set, core: set[str]) -> bool:
    return (n.type in subgraph_ids or n.type in FRONTEND_NODES or n.type.startswith("workflow>")
            or n.cnr_id == "comfy-core" or n.type in core)


def _aux_repo(n: Node) -> str | None:
    return f"https://github.com/{n.aux_id}" if n.aux_id and re.fullmatch(r"[\w.-]+/[\w.-]+", n.aux_id) else None


class Resolver:
    """Everything that touches the outside world, injectable for tests."""

    def __init__(self, comfy: str, fetch=fetch_json, git=git_info, offline: bool = False):
        self.comfy = comfy
        self.fetch = (lambda *a, **k: None) if offline else fetch
        self._git = git
        self._core = self._local = self._mgr = None
        self._reg: dict = {}
        self._git_info: dict[str, dict] = {}

    def core_names(self) -> set[str]:
        if self._core is None:
            self._core = scan_core_nodes(self.comfy)
        return self._core

    def local_index(self) -> dict[str, str]:
        if self._local is None:
            self._local = scan_local_packs(self.comfy)
        return self._local

    def local_pack_dir(self, name: str) -> str:
        return str(Path(self.comfy) / "custom_nodes" / name)

    def git(self, pack_dir: str) -> dict:
        """git_info of a pack folder, read once: it starts git three times, and a pack has many nodes in one workflow."""
        if pack_dir not in self._git_info:
            self._git_info[pack_dir] = self._git(pack_dir)
        return self._git_info[pack_dir]

    def ask_ahead(self, nodes: list[Node]) -> None:
        """What resolve_packs will ask about these nodes for certain, several at a time: one after the other, a workflow
        with 15 packs waited for 15 answers of the registry and 45 starts of git."""
        ids = {n.cnr_id: None for n in nodes if n.cnr_id and not _aux_repo(n)}
        dirs = {self.local_pack_dir(p): None for n in nodes if (p := self.local_index().get(n.type))}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for _ in ex.map(lambda ask: ask[0](ask[1]),
                            [(self.registry_repo, i) for i in ids] + [(self.git, d) for d in dirs]):
                pass

    def manager_repo(self, node_type: str) -> str | None:
        if self._mgr is None:
            data = self.fetch(MANAGER_MAP_URL, 86400, 60) or {}
            self._mgr = {}
            for repo, entry in data.items():
                try:
                    for nt in entry[0]:
                        self._mgr.setdefault(nt, repo)
                except (TypeError, IndexError):
                    pass
        return norm_repo(self._mgr.get(node_type))

    def registry_repo(self, cnr_id: str) -> str | None:
        if cnr_id not in self._reg:
            data = self.fetch(REGISTRY_URL.format(cnr_id), 86400, 20)
            self._reg[cnr_id] = norm_repo((data or {}).get("repository")) if isinstance(data, dict) else None
        return self._reg[cnr_id]


def resolve_packs(nodes: list[Node], subgraph_ids: set, rs: Resolver) -> tuple[list[dict], list[str]]:
    """Group the custom nodes by pack. Returns (packs, warnings)."""
    core = rs.core_names()
    groups: dict[str, dict] = {}
    warnings: list[str] = []
    nodes = [n for n in nodes if not _is_core(n, subgraph_ids, core)]
    if nodes:
        rs.ask_ahead(nodes)
    for n in nodes:
        repo, by = _aux_repo(n), "aux_id"
        local_name = rs.local_index().get(n.type)
        if not repo and n.cnr_id:
            repo = rs.registry_repo(n.cnr_id)
            by = "registry" if repo else None
        if not repo:
            repo = rs.manager_repo(n.type)
            by = "manager-map" if repo else None
        linfo = None
        if local_name:
            linfo = rs.git(rs.local_pack_dir(local_name))
            if not repo and linfo.get("remote"):
                repo, by = linfo["remote"], "local-git"
        if repo:
            key = repo.lower()
        elif local_name:
            key = "local:" + local_name
        else:
            key = "unresolved:" + (n.cnr_id or n.type)
        g = groups.setdefault(key, {
            "id": f"p{len(groups)}", "name": None, "repo": repo, "commit": None, "commit_source": None,
            "local_path": None, "local_only": False, "resolved_by": by or ("local-scan" if local_name else None),
            "nodes": [], "cnr_ids": [], "_vers": [], "_local_name": None, "_linfo": None, "warnings": [],
        })
        if n.type not in g["nodes"]:
            g["nodes"].append(n.type)
        if n.cnr_id and n.cnr_id not in g["cnr_ids"]:
            g["cnr_ids"].append(n.cnr_id)
        if n.ver:
            g["_vers"].append(n.ver)
        if local_name and not g["_local_name"]:
            g["_local_name"], g["_linfo"] = local_name, linfo

    packs = []
    for key, g in groups.items():
        local_name, linfo = g.pop("_local_name"), g.pop("_linfo")
        vers = g.pop("_vers")
        if g["repo"]:
            g["name"] = repo_name(g["repo"])
        elif local_name:
            g["name"] = local_name
        else:
            g["name"] = (g["cnr_ids"] or g["nodes"])[0]
        if local_name:
            g["local_path"] = rs.local_pack_dir(local_name)
        g["local_only"] = bool(local_name and not g["repo"])
        if not g["repo"] and not local_name:
            g["warnings"].append("Could not find a git repository or a local copy for this pack.")
            warnings.append(f"Unresolved custom nodes: {', '.join(g['nodes'])}")
        if g["repo"]:
            for v in vers:
                if looks_like_commit(v):
                    g["commit"], g["commit_source"] = v, "workflow"
                    break
            if not g["commit"] and linfo and linfo.get("head") and linfo.get("remote") == norm_repo(g["repo"]):
                g["commit"], g["commit_source"] = linfo["head"], "local"
        packs.append(g)
    # two different repos with the same final name would share one custom_nodes folder: rename the later ones
    used: set = set()
    for g in packs:
        base = g["name"]
        if base.lower() in used:
            owner = (g["repo"] or "").rstrip("/").rsplit("/", 2)[-2:-1] or ["local"]
            name = f"{base}-{owner[0]}"
            n = 2
            while name.lower() in used:
                name, n = f"{base}-{owner[0]}-{n}", n + 1
            g["name"] = name
            g["warnings"].append(f"folder name {base} is taken by another pack; installed as {name}")
            warnings.append(f"Two packs are both called {base}; the second is installed as {name}")
        used.add(g["name"].lower())
    return packs, warnings
