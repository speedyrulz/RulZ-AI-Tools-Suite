"""Combined adapter kinds: several plain adapters trained together on the same layers and saved as ONE file. No torch
here (config.py reads the tables too); lora.py has the layer math, the export and the loaders.

    network_type   parts, in apply order      display name        file layout
    oftlora        ("oft", "lora")            OFT + LoRA          1
    oftlokr        ("oft", "lokr")            OFT + LoKr          2
    loralokr       ("lora", "lokr")           LoRA + LoKr         2
    oftloralokr    ("oft", "lora", "lokr")    OFT + LoRA + LoKr   2

Every tensor key of a combined file is <prefix of its part> + the key a plain file of that part holds. One family of
prefixes per file: layout 1 (OFT + LoRA only, 4.65.0) "rz_oft." / "rz_lora."; layout 2 "rz2_oft." / "rz2_lora." /
"rz2_lokr." (a second family on purpose: a reader that knows layout 1 only refuses a layout-2 file instead of applying
part of it). Metadata: rulztrainer_network = the network_type, rulztrainer_oftlora_layout = "1" or "2". Readers detect
the kind from the key prefixes, never from the metadata, and refuse what they do not know (file_error). The ComfyUI
side is the "RulZ OFT + LoRA + LoKr Loader" node (ComfyUI-RulZnodes 1.18.0 or later reads all four kinds; 1.17.0 reads
OFT + LoRA files only).
"""
from __future__ import annotations

import re
from pathlib import Path

COMBINED_PARTS = {"oftlora": ("oft", "lora"), "oftlokr": ("oft", "lokr"), "loralokr": ("lora", "lokr"),
                  "oftloralokr": ("oft", "lora", "lokr")}
COMBINED_KINDS = tuple(COMBINED_PARTS)
LAYOUT_OF = {"oftlora": "1", "oftlokr": "2", "loralokr": "2", "oftloralokr": "2"}  # rulztrainer_oftlora_layout
DISPLAY = {"oftlora": "OFT + LoRA", "oftlokr": "OFT + LoKr", "loralokr": "LoRA + LoKr",
           "oftloralokr": "OFT + LoRA + LoKr"}
PREFIXES = {"1": {"oft": "rz_oft.", "lora": "rz_lora."},
            "2": {"oft": "rz2_oft.", "lora": "rz2_lora.", "lokr": "rz2_lokr."}}
LAYOUTS = tuple(PREFIXES)
NODE = "RulZ OFT + LoRA + LoKr Loader"  # formerly "RulZ OFT + LoRA Loader" (ComfyUI-RulZnodes 1.17.0)
NODE_VERSION = {"oftlora": "1.17.0", "oftlokr": "1.18.0", "loralokr": "1.18.0", "oftloralokr": "1.18.0"}  # first with it
KEY_START = re.compile(r"rz\d*_[A-Za-z0-9]+\.")  # a combined file's key begins with one of the prefixes (known or not)
_LAYOUT_PARTS = {}  # layout -> {frozenset(parts): kind}
for _kind, _parts in COMBINED_PARTS.items():
    _LAYOUT_PARTS.setdefault(LAYOUT_OF[_kind], {})[frozenset(_parts)] = _kind


def is_combined(kind) -> bool:
    return kind in COMBINED_PARTS


def parts_of(kind) -> tuple:
    """The plain parts of a combined kind in apply order; () for any other kind."""
    return COMBINED_PARTS.get(kind, ())


def has_part(kind, part: str) -> bool:
    """Whether a combined kind holds the plain part `part` ("oft", "lora" or "lokr"); False for every other kind."""
    return part in COMBINED_PARTS.get(kind, ())


def combined_with(part: str) -> tuple:
    """The combined kinds that hold `part`."""
    return tuple(k for k, parts in COMBINED_PARTS.items() if part in parts)


def display_name(kind: str) -> str:
    return DISPLAY.get(kind, str(kind))


def named(kind: str) -> str:
    """The display name with its article: "an OFT + LoRA", "a LoRA + LoKr"."""
    name = display_name(kind)
    return ("an " if name.startswith("OFT") else "a ") + name


def layout_of(kind: str) -> str:
    return LAYOUT_OF[kind]


def prefix_of(kind: str, part: str) -> str:
    return PREFIXES[LAYOUT_OF[kind]][part]


def prefix_list(kind: str) -> str:
    """The prefixes of a kind's file, as text: "rz_oft. / rz_lora."."""
    return " / ".join(prefix_of(kind, p) for p in COMBINED_PARTS[kind])


def node_text(kind: str) -> str:
    """The ComfyUI node that reads a kind's file, with the first ComfyUI-RulZnodes version that does."""
    return f"the {NODE} node (ComfyUI-RulZnodes {NODE_VERSION[kind]} or later)"


def is_combined_key(key: str) -> bool:
    """A tensor key of a combined file, of any layout or prefix (known or not)."""
    return KEY_START.match(key) is not None


def strip_prefix(key: str) -> str:
    """The plain key a combined file's key stands for (its prefix removed); any other key as it is."""
    m = KEY_START.match(key)
    return key[m.end():] if m else key


def part_of_key(key: str):
    """(layout, part) of a key with a known combined prefix, else None."""
    m = KEY_START.match(key)
    if m is None:
        return None
    return next(((lay, part) for lay in LAYOUTS for part, pre in PREFIXES[lay].items() if m.group(0) == pre), None)


def classify(path, keys, meta: dict | None = None):
    """(kind, layout, {part: [keys]}) of a combined file read from its keys, None for a file with no combined key.
    ValueError, naming the file, when the keys are not a well-formed combined file: a prefix this version does not know
    (a newer RulZ AI Trainer may have written it), keys of both families, a key without a prefix, a set of parts that no
    kind has, or (when `meta` is given) a metadata layout that is neither "1" nor "2"."""
    keys = list(keys)
    prefixed = [k for k in keys if is_combined_key(k)]
    if not prefixed:
        return None
    name = Path(str(path)).name
    families: dict[str, list] = {}
    parts: dict[str, list] = {}
    for k in prefixed:
        hit = part_of_key(k)
        if hit is None:
            prefix = KEY_START.match(k).group(0)
            raise ValueError(f"{name}: the key prefix {prefix!r} (e.g. {k}) is not one this RulZ AI Trainer knows; the "
                             "file may come from a newer RulZ AI Trainer")
        layout, part = hit
        families.setdefault(layout, []).append(k)
        parts.setdefault(part, []).append(k)
    if len(families) > 1:
        raise ValueError(f"{name}: keys of two combined-file layouts in one file (rz_ and rz2_ prefixes, e.g. "
                         f"{families['1'][0]} and {families['2'][0]})")
    layout = next(iter(families))
    plain = [k for k in keys if not is_combined_key(k)]
    if plain:
        shown = " / ".join(PREFIXES[layout].values())
        who = "an OFT + LoRA file" if layout == "1" else "a combined adapter file"
        raise ValueError(f"{name}: {who} holds only {shown} keys, but this one also has {len(plain)} without "
                         f"(e.g. {plain[0]})")
    kind = _LAYOUT_PARTS[layout].get(frozenset(parts))
    if kind is None:
        if layout == "1":
            half = PREFIXES["1"]["lora"] if "oft" in parts else PREFIXES["1"]["oft"]
            raise ValueError(f"{name}: an OFT + LoRA file needs both halves, and this one has no {half} keys")
        have = " + ".join(display_name_of_part(p) for p in COMBINED_PARTS["oftloralokr"] if p in parts)
        want = ", ".join(display_name(k) for k, lay in LAYOUT_OF.items() if lay == layout)
        raise ValueError(f"{name}: a layout-{layout} combined adapter file holds {want}; this one has only {have} keys")
    if meta is not None:
        stated = meta.get("rulztrainer_oftlora_layout")
        if stated is not None and str(stated) not in LAYOUTS:
            raise ValueError(f"{name}: its metadata says combined-file layout {stated!r}; this RulZ AI Trainer knows "
                             f"layouts {' and '.join(LAYOUTS)} (the file may come from a newer one)")
    return kind, layout, parts


def display_name_of_part(part: str) -> str:
    return {"oft": "OFT", "lora": "LoRA", "lokr": "LoKr"}[part]


def file_error(path, keys, meta: dict | None = None) -> str | None:
    """Why a file's keys are not a well-formed combined file (None when they are, or when it is no such file)."""
    try:
        classify(path, keys, meta)
    except ValueError as e:
        return str(e)
    return None


def split(state: dict, path="", meta: dict | None = None):
    """(kind, {part: {plain key: tensor}}) of a combined file's tensors, each part's prefix stripped: the keys a plain
    file of that part holds. None for a file without combined keys. ValueError for a malformed one (classify)."""
    got = classify(path, state, meta)
    if got is None:
        return None
    kind, layout, _ = got
    table = PREFIXES[layout]
    out = {part: {} for part in COMBINED_PARTS[kind]}
    for k, v in state.items():
        part = part_of_key(k)[1]
        out[part][k[len(table[part]):]] = v
    return kind, out
