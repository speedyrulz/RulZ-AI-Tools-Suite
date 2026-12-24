"""A sandboxed calculator as a stdio MCP server, so the model can do the arithmetic an RE task
ends in (hash rounds, XOR decoding) without a shell.

    python -I calc_mcp.py   (RulZ LLM Suite starts it as the built-in "calc" server)

One tool, `calc`: a few lines of Python-like code over ints, strings, bytes, lists, with
assignments, `for`/`if`, and a fixed set of helper functions. No attribute access, imports,
or names starting with `_`, so it can't reach files, processes or the network. The value of
the last line (or anything passed to `print`) is returned.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import time

MAX_STEPS = 200_000
MAX_ROUNDS = 5_000_000  # rounds of list comprehensions, far cheaper than steps: a brute force of a million values is fine
MAX_SECONDS = 60  # for the whole call; the app stops waiting after 120
MAX_SIZE = 1_000_000  # longest sequence, and widest int in bits


def _range(*args):
    r = range(*args)
    if len(r) > MAX_STEPS:
        raise CalcError(f"range longer than {MAX_STEPS}")
    return r


def _mul(a, b):
    for seq, n in ((a, b), (b, a)):
        if isinstance(seq, (str, bytes, bytearray, list, tuple)) and isinstance(n, int) and len(seq) * n > MAX_SIZE:
            raise CalcError("result too large")
    if isinstance(a, int) and isinstance(b, int) and a.bit_length() + b.bit_length() > MAX_SIZE:
        raise CalcError("result too large")
    return a * b


def _lshift(a, n):
    if n > MAX_SIZE:
        raise CalcError("shift too large")
    return a << n


def _sized(value):
    if isinstance(value, (str, bytes, bytearray, list, tuple)) and len(value) > MAX_SIZE:
        raise CalcError("result too large")
    return value


def _spec(spec):
    """A format such as ">20" after the colon in an f-string: its width or precision sets the size of the result."""
    if any(int(n) > MAX_SIZE for n in re.findall(r"\d+", spec)):
        raise CalcError("format width too large")
    return spec


def _check_count(args):
    if args and isinstance(args[0], int) and args[0] > MAX_SIZE:
        raise CalcError("result too large")


# bytes(n) and bytearray(n) make n zero bytes. Subclasses, so bytes.fromhex still works; what they make is a plain
# bytes or bytearray.
class _Bytes(bytes):
    def __new__(cls, *args):
        _check_count(args)
        return bytes(*args)


class _Bytearray(bytearray):
    def __new__(cls, *args):
        _check_count(args)
        return bytearray(*args)


def _add(a, b):
    return _sized(a + b)


def _meth(obj, name, *args):
    if name not in METHODS:
        raise CalcError(f".{name}() is not allowed")
    result = getattr(obj, name)(*args)
    _sized(obj)  # .extend/.append grow the list in place
    return _sized(result)


class _Guard(ast.NodeTransformer):
    """Route *, <<, +, method calls and f-string widths through size checks, so a loop that keeps
    doubling a value stops instead of exhausting memory, and count the rounds of comprehensions."""

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.iter = ast.copy_location(ast.Call(ast.Name("_rounds", ast.Load()), [node.iter], []), node.iter)
        return node

    def visit_FormattedValue(self, node):
        self.generic_visit(node)
        if node.format_spec is not None:
            call = ast.Call(ast.Name("_spec", ast.Load()), [node.format_spec], [])
            node.format_spec = ast.JoinedStr([ast.FormattedValue(call, -1, None)])
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if not isinstance(node.func, ast.Attribute):
            return node
        args = [node.func.value, ast.Constant(node.func.attr), *node.args]
        return ast.copy_location(ast.Call(ast.Name("_meth", ast.Load()), args, []), node)

    def visit_BinOp(self, node):
        self.generic_visit(node)
        fn = {ast.Mult: "_mul", ast.LShift: "_lshift", ast.Add: "_add"}.get(type(node.op))
        if not fn:
            return node
        return ast.copy_location(ast.Call(ast.Name(fn, ast.Load()), [node.left, node.right], []), node)

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        fn = {ast.Mult: "_mul", ast.LShift: "_lshift", ast.Add: "_add"}.get(type(node.op))
        if not fn:
            return node
        target = ast.Name(node.target.id, ast.Load()) if isinstance(node.target, ast.Name) else node.target
        call = ast.Call(ast.Name(fn, ast.Load()), [target, node.value], [])
        return ast.copy_location(ast.Assign([node.target], call), node)


FUNCS = {
    "ord": ord, "chr": chr, "hex": hex, "bin": bin, "int": int, "str": str, "len": len,
    "range": _range, "list": list, "bytes": _Bytes, "bytearray": _Bytearray, "reversed": reversed,
    "sum": sum, "min": min, "max": max, "abs": abs, "enumerate": enumerate, "zip": zip,
    "rotl32": lambda x, n: ((x << (n & 31)) | (x >> ((32 - n) & 31))) & 0xFFFFFFFF,
    "rotr32": lambda x, n: ((x >> (n & 31)) | (x << ((32 - n) & 31))) & 0xFFFFFFFF,
    "u32": lambda x: x & 0xFFFFFFFF,
    "u8": lambda x: x & 0xFF,
    "hex32": lambda x: f"{x & 0xFFFFFFFF:08X}",
    "join": lambda items, sep="": sep.join(map(str, items)),
    "chars": lambda codes: "".join(chr(c & 0xFF) for c in codes),
}

# Methods of lists, strings and bytes the code may call. Nothing that reaches beyond the value
# itself, and nothing that pads to a caller-chosen size (f-strings cover formatting).
METHODS = {
    "append", "extend", "pop", "insert", "reverse", "index", "count", "copy",
    "upper", "lower", "strip", "split", "join", "replace", "startswith", "endswith", "find",
    "encode", "decode", "hex", "fromhex",
}

ALLOWED = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.If, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.JoinedStr, ast.FormattedValue,
    ast.ListComp, ast.comprehension, ast.Pass, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
    ast.expr_context, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.While, ast.Break,
    ast.Continue,
)
if sys.version_info < (3, 9):  # what x[0] and x[1:2, 3] are made of there
    ALLOWED += (ast.Index, ast.ExtSlice)


class CalcError(Exception):
    pass


def run(code: str) -> str:
    tree = ast.parse(code, mode="exec")
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    methods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr not in METHODS:
                raise CalcError(f".{node.func.attr}() is not allowed; methods: " + ", ".join(sorted(METHODS)))
            methods.add(id(node.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if id(node) not in methods:
                raise CalcError("attributes are only allowed as method calls: " + ", ".join(sorted(METHODS)))
            continue
        if not isinstance(node, ALLOWED):
            raise CalcError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("_")):
            raise CalcError("decorators and names starting with _ are not allowed")
        if isinstance(node, (ast.Name, ast.arg)) and (getattr(node, "id", None) or node.arg).startswith("_"):
            raise CalcError("names starting with _ are not allowed")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute) and not (
                isinstance(node.func, ast.Name) and
                (node.func.id in FUNCS or node.func.id in defined or node.func.id == "print")):
            raise CalcError("only these functions can be called: print, your own defs, " + ", ".join(FUNCS))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise CalcError("** is not allowed; use * or <<")

    out: list[str] = []
    steps = 0
    rounds = 0
    deadline = time.monotonic() + MAX_SECONDS

    def check_time():
        if time.monotonic() > deadline:
            raise CalcError(f"stopped after {MAX_SECONDS} seconds")

    def tick(*_):
        nonlocal steps
        steps += 1
        if steps > MAX_STEPS:
            raise CalcError(f"stopped after {MAX_STEPS} steps")
        check_time()

    def count_rounds(items):
        nonlocal rounds
        for item in items:
            rounds += 1
            if rounds > MAX_ROUNDS:
                raise CalcError(f"stopped after {MAX_ROUNDS} rounds of list comprehensions")
            check_time()
            yield item

    env = {"__builtins__": {}, **FUNCS, "print": lambda *a: out.append(" ".join(map(str, a)))}
    body, last = tree.body, None
    if body and isinstance(body[-1], ast.Expr):
        body, last = body[:-1], body[-1]
    # Count loop iterations so a runaway loop stops instead of hanging the server.
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, (ast.For, ast.While, ast.FunctionDef)):
            node.body.insert(0, ast.Expr(ast.Call(ast.Name("_tick", ast.Load()), [], [])))
    env.update(_tick=tick, _rounds=count_rounds, _spec=_spec, _mul=_mul, _lshift=_lshift, _add=_add, _meth=_meth)
    tree = ast.fix_missing_locations(_Guard().visit(ast.Module(body=body, type_ignores=[])))
    exec(compile(tree, "<calc>", "exec"), env)
    if last is not None:
        expr = ast.fix_missing_locations(_Guard().visit(ast.Expression(last.value)))
        value = eval(compile(expr, "<calc>", "eval"), env)
        if isinstance(value, int) and not isinstance(value, bool):
            out.append(f"{value} (0x{value & (2**64 - 1):X})")
        elif value is not None:
            out.append(repr(value))
    return "\n".join(out) or "(no output)"


TOOL = {
    "name": "calc",
    "description": (
        "Evaluate a few lines of Python-like arithmetic: ints, strings, bytes, lists, assignments, "
        "for/while/if, def, list comprehensions, and list/str/bytes methods such as .append and .decode. Returns the last line's value (ints also in hex) and anything "
        "printed. Helpers: " + ", ".join(FUNCS) + ". No imports, other attributes, or files. Example:\n"
        "h = 0x12345678\nfor c in 'name':\n    h = rotl32(u32((h ^ ord(c)) * 0x01000193), 5)\nhex32(h)"
    ),
    "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
}


def handle(msg: dict) -> dict | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None
    if method == "initialize":
        result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "calc", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call":
        try:
            text, err = run(msg["params"]["arguments"].get("code", "")), False
        except Exception as e:  # report every failure to the model as a tool error
            text, err = f"{type(e).__name__}: {e}", True
        result = {"content": [{"type": "text", "text": text}], "isError": err}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    # The app sends and reads UTF-8; Windows would use its own code page here and stop at some characters.
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        if not line.strip():
            continue
        reply = handle(json.loads(line))
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
