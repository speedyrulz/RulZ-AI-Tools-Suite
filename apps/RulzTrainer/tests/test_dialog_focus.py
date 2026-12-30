"""UI audit of 30 December 2026: after a question is answered with the keyboard, the focus is back on what opened it."""
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import webui  # noqa: E402

SCRIPT = """
const on = {}; let changed;
const el = (id) => ({ id, nodeType: 1, isConnected: true, kids: [], contains(n) { return n === this || this.kids.includes(n); },
  focus() { document.activeElement = this; on.focusin({ target: this }); } });
const body = el('body');
globalThis.document = { body, activeElement: body, addEventListener: (t, f) => { on[t] = f; } };
globalThis.MutationObserver = class { constructor(f) { changed = (c) => f([{ addedNodes: [], removedNodes: [], ...c }]); } observe() {} };
eval(CODE); on.DOMContentLoaded();
const remove = el('remove'), out = [];
const ask = (between) => {
  const yes = el('yes'), dialog = el('q-portal--dialog--1'); dialog.kids = [yes];
  changed({ addedNodes: [dialog] }); yes.focus(); between();
  document.activeElement = body; changed({ removedNodes: [dialog] });
  out.push(document.activeElement.id);
};
remove.focus(); ask(() => {});
remove.focus(); ask(() => { remove.isConnected = false; });  // its row went with the answer
remove.isConnected = true; remove.focus(); on.pointerdown({ target: body }); ask(() => {});  // opened by a click on something without focus
remove.focus(); on.pointerdown({ target: remove }); ask(() => {});  // a click on what had the focus already
remove.focus(); changed({ removedNodes: [el('q-portal--menu--2')] }); out.push(document.activeElement.id);
console.log(out.join());
"""


def test_the_focus_goes_back_to_what_opened_the_dialog():
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    head = webui.FOCUS_BACK_HEAD
    code = head.removeprefix("<script>").removesuffix("</script>")
    done = subprocess.run([node, "-"], input=f"const CODE = {json.dumps(code)};" + SCRIPT, capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert done.stdout.strip() == "remove,body,body,remove,remove", done.stderr


def test_every_page_has_it():
    assert "add_head_html(FOCUS_BACK_HEAD" in inspect.getsource(webui.setup_theme)
