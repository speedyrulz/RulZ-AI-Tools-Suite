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
import codecs
import gc
import json
import re
import sys
import time

MAX_STEPS = 200_000
MAX_ROUNDS = 5_000_000  # rounds of comprehensions, far cheaper than steps: a brute force of a million values is fine
MAX_SECONDS = 60  # for the whole call; the app stops waiting after 120
MAX_SIZE = 1_000_000  # longest sequence, and widest int in bits
MAX_MOD_POW_BITS = 4096  # widest number in pow(a, b, m): its time grows with the operands, not with the result
MAX_DIGITS = 4300  # longest decimal number read or written: the time grows with the square of the length
MAX_TEXT = 20_000_000  # characters of a list written as text, and of the whole reply
MAX_COMPARE = 20_000_000  # size of a list that is compared or searched, counting the lists inside it every time they occur
MAX_SORT = 300_000_000  # the same for all the comparisons of one sort
MAX_DEPTH = 1000  # lists in lists in lists; a list that holds itself has no end
MAX_STRIP = 10_000  # characters for .strip() to look for
MEMORY_LIMIT = 2**30  # bytes this process may use

# The code runs in this process and nothing can stop a call into Python's own C code, so the time is only checked
# between loop rounds. Every operation that could take long, or make something huge, in one go is checked here first.


def _range(*args):
    r = range(*args)
    if len(r) > MAX_STEPS:
        raise CalcError(f"range longer than {MAX_STEPS}")
    return r


def _weight(value, text=False):
    """How much work it is to compare `value`, or with `text` about how many characters its repr has. A list that
    holds the same list twice counts it twice, as both of those do: x = [x, x] doubles it every time."""
    limit = MAX_TEXT if text else MAX_COMPARE
    total = 0
    stack = [iter((value,))]
    while stack:
        for v in stack[-1]:
            kind = type(v)
            if kind is int:
                bits = v.bit_length()
                total += bits // 3 + 3 if text else 1 + (bits >> 6)
            elif kind in (str, bytes, bytearray):
                total += len(v) + 3 if text else 1 + (len(v) >> 2)
            elif kind in (list, tuple):
                total += 2
                if len(stack) > MAX_DEPTH:
                    raise CalcError("a list is nested too deeply, or holds itself")
                stack.append(iter(v))
                break
            else:
                total += 24 if text else 2
            if total > limit:
                raise CalcError("list too large to " + ("write out" if text else "compare"))
        else:
            stack.pop()
    return total


def _weighed(items):
    """The items one by one, stopping when comparing or adding up all of them would take too long."""
    total = 0
    for v in items:
        total += 1 if type(v) is int and v.bit_length() < 64 else _weight(v)
        if total > MAX_COMPARE:
            raise CalcError("list too large to compare")
        yield v


def _listed(items):
    """An iterator such as zip(x) as a list. One that reads the list it is added to would never end."""
    return list(items) if hasattr(items, "__next__") else items


def _digits(n):
    if n.bit_length() > MAX_DIGITS * 3.3222:
        raise CalcError(f"a number of more than {MAX_DIGITS} digits can only be written with hex() or bin()")


def _shown(value):
    """A value about to be written as text."""
    todo = value if isinstance(value, (list, tuple)) else (value,)
    if todo is value:
        _weight(value, text=True)
        stack = [todo]  # no longer than the weight just checked
        while stack:
            for v in stack.pop():
                if isinstance(v, int):
                    _digits(v)
                elif isinstance(v, (list, tuple)):
                    stack.append(v)
    elif isinstance(value, int):
        _digits(value)
    return value


def _codec(args):
    """The name of a text encoding. Python's punycode and idna take minutes for a long text."""
    if args and isinstance(args[0], str) and codecs.lookup(args[0]).name in ("punycode", "idna"):
        raise CalcError(f"the encoding {args[0]} is not allowed")


def _find_cost(text, part):
    """Before 3.10, looking for a long text in a long text takes the product of both lengths."""
    if sys.version_info < (3, 10) and hasattr(text, "__len__") and hasattr(part, "__len__"):
        if len(text) * len(part) > 2_000_000_000:
            raise CalcError("text too large to search for")


def _mul(a, b):
    for seq, n in ((a, b), (b, a)):
        if isinstance(seq, (str, bytes, bytearray, list, tuple)) and isinstance(n, int) and len(seq) * n > MAX_SIZE:
            raise CalcError("result too large")
    if isinstance(a, int) and isinstance(b, int) and a.bit_length() + b.bit_length() > MAX_SIZE:
        raise CalcError("result too large")
    return a * b


def _floordiv(a, b):
    # Not left to the code itself: for large numbers Python 3.12 and later import a module, which fails there.
    return a // b


def _imul(a, b):
    if not isinstance(a, (list, bytearray)):
        return _mul(a, b)
    if isinstance(b, int) and len(a) * b > MAX_SIZE:
        raise CalcError("result too large")
    a *= b
    return a


def _lshift(a, n):
    if n > MAX_SIZE or (isinstance(a, int) and isinstance(n, int) and a.bit_length() + n > MAX_SIZE + 1):
        raise CalcError("shift too large")
    return a << n


def _pow(a, b, m=None):
    numbers = (a, b) if m is None else (a, b, m)
    if not all(isinstance(n, int) for n in numbers):
        raise CalcError("pow() takes whole numbers only")
    if m is not None:
        if any(n.bit_length() > MAX_MOD_POW_BITS for n in numbers):
            raise CalcError(f"pow() with a modulus takes numbers of at most {MAX_MOD_POW_BITS} bits")
    elif b < 0:
        raise CalcError("pow() needs an exponent of 0 or more, unless you give a modulus")
    elif abs(a) > 1 and a.bit_length() * b > MAX_SIZE:
        raise CalcError("result too large")
    return pow(a, b, m)


def _sized(value):
    if isinstance(value, (str, bytes, bytearray, list, tuple)) and len(value) > MAX_SIZE:
        raise CalcError("result too large")
    return value


def _width(digits):
    if len(digits) > 7 or int(digits) > MAX_SIZE:
        raise CalcError("format width too large")
    return int(digits)


def _spec(spec):
    """A format such as ">20" after the colon in an f-string: its width or precision sets the size of the result."""
    for n in re.findall(r"\d+", spec):
        _width(n)
    return spec


def _format(value, spec):
    """f"{value:spec}"."""
    if isinstance(value, int) and spec[-1:] not in tuple("xXobc"):
        _digits(value)
    return format(value, _spec(spec))


_PERCENT = re.compile(r"%%|%(\(?)[#0 +\-]*(\*|\d*)(?:\.(\*|\d*))?(.?)", re.DOTALL)


def _mod(a, b):
    if isinstance(a, (str, bytes, bytearray)):
        total = 0
        decimal = False
        for m in _PERCENT.finditer(a if isinstance(a, str) else a.decode("latin-1")):
            key, *widths, kind = m.groups()
            decimal = decimal or kind in tuple("diusrab")
            if key:
                raise CalcError("%(name) formats are not allowed")
            if "*" in widths:
                raise CalcError("* widths and precisions are not allowed in % formats")
            total += sum(_width(n) for n in widths if n)
        if total > MAX_SIZE:
            raise CalcError("format width too large")
        if decimal:
            _shown(b)  # older Pythons have no limit of their own on the digits
        else:
            _weight(b, text=True)
    return a % b


def _check_count(args):
    if args and isinstance(args[0], int) and args[0] > MAX_SIZE:
        raise CalcError("result too large")
    _codec(args[1:])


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


def _int(*args):
    text, base = args[0] if args else 0, args[1] if len(args) > 1 else 10
    if isinstance(text, (str, bytes, bytearray)) and len(text) > MAX_DIGITS and base not in (2, 4, 8, 16, 32):
        raise CalcError(f"int() reads at most {MAX_DIGITS} digits, unless the base is 2, 4, 8, 16 or 32")
    return int(*args)


def _str(*args):
    if args:
        _shown(args[0])
    _codec(args[1:])
    return str(*args)


def _join(items, sep=""):
    items = list(items)
    _weight(items, text=True)  # all of them together; _str only checks one
    return _meth(sep, "join", [_str(v) for v in items])


def _sum(items, start=0):
    if not isinstance(start, (list, tuple)):
        return sum(_weighed(items), start)
    # Python makes a new list for every item, which takes hours for a long list of lists.
    total = list(start)
    for v in items:
        if type(v) is not type(start):
            raise TypeError(f"can only add {type(start).__name__}s to a {type(start).__name__}, not {type(v).__name__}")
        total.extend(v)
        _sized(total)
    return total if isinstance(start, list) else tuple(total)


def _pick(best):
    def pick(*args):
        if len(args) == 1:
            return best(_weighed(args[0]))
        _weight(args)
        return best(*args)
    return pick


def _sorted(items, *, reverse=False):
    items = _sized(list(items))
    # One item at a time: weighing a million large items would itself take hours.
    most = MAX_SORT // max(1, len(items) * len(items).bit_length())
    if any(_weight(v) > most for v in items):
        raise CalcError("list too large to sort")
    return sorted(items, reverse=reverse)


def _add(a, b):
    return _sized(a + b)


def _iadd(a, b):
    """a += b. Python grows a list or bytearray in place, so other names for it see the change."""
    if not isinstance(a, (list, bytearray)):
        return _add(a, b)
    b = _listed(b)
    if hasattr(b, "__len__") and len(a) + len(b) > MAX_SIZE:
        raise CalcError("result too large")
    a += b
    return a


def _cmp(value):
    """One side of a comparison."""
    if isinstance(value, (list, tuple)):
        _weight(value)
    return value


def _in(value, items):
    items = _cmp(_listed(items))
    if isinstance(items, (str, bytes, bytearray)):
        _find_cost(items, value)
    return _cmp(value) in items


def _meth(obj, name, *args):
    if name not in METHODS:
        raise CalcError(f".{name}() is not allowed")
    if isinstance(obj, type) and name != "fromhex":
        raise CalcError(f"call .{name}() on a value, not on {obj.__name__.strip('_').lower()}")
    if name in ("extend", "join"):
        args = tuple(map(_listed, args))
    if name == "join" and args and hasattr(args[0], "__iter__") and hasattr(obj, "__len__"):
        if len(obj) * len(args[0]) + sum(len(v) for v in args[0] if hasattr(v, "__len__")) > MAX_SIZE + len(obj):  # one more separator than it writes
            raise CalcError("result too large")
    elif name in ("index", "count", "startswith", "endswith"):
        _cmp(obj)
        _cmp(args)
    elif name == "strip" and args and hasattr(args[0], "__len__") and len(args[0]) > MAX_STRIP:
        raise CalcError(f".strip() takes at most {MAX_STRIP} characters")
    elif name in ("encode", "decode"):
        _codec(args)
    if name in ("index", "count", "find", "split", "replace") and args and isinstance(obj, (str, bytes, bytearray)):
        _find_cost(obj, args[0])
        if name == "replace" and len(args) > 1 and hasattr(args[1], "__len__"):
            n = obj.count(args[0])
            if len(args) > 2 and isinstance(args[2], int) and args[2] >= 0:
                n = min(n, args[2])
            if len(obj) + n * (len(args[1]) - len(args[0])) > MAX_SIZE:
                raise CalcError("result too large")
    result = getattr(obj, name)(*args)
    _sized(obj)  # .extend/.append grow the list in place
    return _sized(result)


def _int_text(value):
    """Decimal and hex. A negative that fits in 64 bits is shown in two's complement."""
    _digits(value)
    if -(2**63) <= value < 0:
        return f"{value} (0x{value & (2**64 - 1):X})"
    return f"{value} ({'-' if value < 0 else ''}0x{abs(value):X})"


def _call(name, *args):
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


class _Guard(ast.NodeTransformer):
    """Route the operators, comparisons, method calls and f-string values that can take long or make something huge
    through the checks above, and count the rounds of comprehensions."""

    temps = 0

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.iter = ast.copy_location(_call("_rounds", node.iter), node.iter)
        return node

    def visit_FormattedValue(self, node):
        self.generic_visit(node)
        if node.format_spec is None or node.conversion != -1:
            node.value = _call("_shown", node.value)
        if node.format_spec is None:
            return node
        if node.conversion != -1:
            node.value = ast.JoinedStr([ast.FormattedValue(node.value, node.conversion, None)])
        return ast.FormattedValue(_call("_format", node.value, node.format_spec), -1, None)

    def visit_Call(self, node):
        self.generic_visit(node)
        if not isinstance(node.func, ast.Attribute):
            return node
        return ast.copy_location(_call("_meth", node.func.value, ast.Constant(node.func.attr), *node.args), node)

    def visit_Compare(self, node):
        self.generic_visit(node)
        if isinstance(node.ops[0], (ast.In, ast.NotIn)):  # run() allows only one of these at a time
            found = _call("_in", node.left, node.comparators[0])
            return ast.copy_location(found if isinstance(node.ops[0], ast.In) else ast.UnaryOp(ast.Not(), found), node)
        node.left, *node.comparators = [n if isinstance(n, ast.Constant) else _call("_cmp", n)
                                        for n in (node.left, *node.comparators)]
        return node

    OPS = {ast.Mult: "_mul", ast.LShift: "_lshift", ast.Add: "_add", ast.Mod: "_mod",
           ast.FloorDiv: "_floordiv"}
    AUG_OPS = {**OPS, ast.Mult: "_imul", ast.Add: "_iadd"}

    def visit_BinOp(self, node):
        self.generic_visit(node)
        fn = self.OPS.get(type(node.op))
        return ast.copy_location(_call(fn, node.left, node.right), node) if fn else node

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        fn = self.AUG_OPS.get(type(node.op))
        if not fn:
            return node
        if isinstance(node.target, ast.Name):
            call = _call(fn, ast.Name(node.target.id, ast.Load()), node.value)
            return ast.copy_location(ast.Assign([node.target], call), node)
        # a[i] += x reads and writes a[i]: keep a and i in names of their own, so both are worked out once.
        before = []

        def once(value):
            if value is None:
                return None
            self.temps += 1
            name = f"_t{self.temps}"
            before.append(ast.Assign([ast.Name(name, ast.Store())], value))
            return ast.Name(name, ast.Load())

        seq, index = once(node.target.value), node.target.slice
        if type(index).__name__ == "Index":  # Python 3.8
            index = index.value
        if isinstance(index, ast.Slice):
            index = ast.Slice(once(index.lower), once(index.upper), once(index.step))
        elif any(isinstance(n, ast.Slice) for n in getattr(index, "elts", [])) or not isinstance(index, ast.expr):
            raise CalcError("give one index or slice")
        else:
            index = once(index)
            if sys.version_info < (3, 9):
                index = ast.Index(index)
        call = _call(fn, ast.Subscript(seq, index, ast.Load()), node.value)
        write = ast.Assign([ast.Subscript(seq, index, ast.Store())], call)
        return [ast.copy_location(n, node) for n in (*before, write)]


FUNCS = {
    "ord": ord, "chr": chr, "hex": hex, "bin": bin, "int": _int, "str": _str, "len": len,
    "range": _range, "list": list, "bytes": _Bytes, "bytearray": _Bytearray, "reversed": reversed,
    "sum": _sum, "min": _pick(min), "max": _pick(max), "abs": abs, "enumerate": enumerate, "zip": zip,
    "rotl32": lambda x, n: ((x << (n & 31)) | (x >> ((32 - n) & 31))) & 0xFFFFFFFF,
    "rotr32": lambda x, n: ((x >> (n & 31)) | (x << ((32 - n) & 31))) & 0xFFFFFFFF,
    "u32": lambda x: x & 0xFFFFFFFF,
    "u8": lambda x: x & 0xFF,
    "hex32": lambda x: f"{x & 0xFFFFFFFF:08X}",
    "join": _join,
    "chars": lambda codes: "".join(chr(c & 0xFF) for c in codes),
    "sorted": _sorted, "pow": _pow, "any": any, "all": all,
}

# What can take long enough that many of them in a row, without a loop, need the time checked as well.
SLOW = ("int", "str", "sum", "min", "max", "join", "sorted", "pow",
        "_mul", "_imul", "_mod", "_floordiv", "_add", "_iadd", "_in", "_meth")

# The only places a generator may stand: as the first argument of these functions and methods, which use it up at
# once. The code never gets hold of the generator itself, so it can't keep, print or format one.
GENERATOR_FUNCS = ("sum", "any", "all", "min", "max", "sorted", "list", "bytes", "bytearray", "join", "chars")
GENERATOR_METHODS = ("join", "extend")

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
    ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.keyword, ast.Pass, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
    ast.expr_context, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.While, ast.Break,
    ast.Continue,
)
if sys.version_info < (3, 9):  # what x[0] and x[1:2, 3] are made of there
    ALLOWED += (ast.Index, ast.ExtSlice)


class CalcError(Exception):
    pass


def _check_keywords(node: ast.Call) -> None:
    """Only sorted(x, reverse=...). _Guard drops the keywords of a method call, so any other one has to be an error
    here or it would give a wrong result."""
    if node.keywords and not (isinstance(node.func, ast.Name) and node.func.id == "sorted"
                              and [k.arg for k in node.keywords] == ["reverse"]):
        raise CalcError("keyword arguments are not allowed, except reverse in sorted(x, reverse=True)")


def _generators_in_place(tree: ast.AST) -> set:
    """ids of the generators that are the first argument of a function or method that uses them up."""
    # A name the code gives a new meaning (def sum(g): ...) could hand the generator on.
    rebound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    rebound |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    rebound |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.GeneratorExp):
            f = node.func
            if (f.attr in GENERATOR_METHODS if isinstance(f, ast.Attribute) else
                    isinstance(f, ast.Name) and f.id in GENERATOR_FUNCS and f.id not in rebound):
                found.add(id(node.args[0]))
    return found


def run(code: str) -> str:
    tree = ast.parse(code, mode="exec")
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    generators = _generators_in_place(tree)
    methods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            _check_keywords(node)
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
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Pow):
            raise CalcError("** is not allowed; use pow(a, b), * or <<")
        if isinstance(node, ast.Compare) and len(node.ops) > 1 and any(isinstance(o, (ast.In, ast.NotIn)) for o in node.ops):
            raise CalcError("in can't be chained with another comparison; use and")
        if isinstance(node, ast.GeneratorExp) and id(node) not in generators:
            raise CalcError("a generator (x for ...) is only allowed directly inside " +
                            ", ".join(f"{f}()" for f in GENERATOR_FUNCS) + "; use a list [x for ...]")
        if isinstance(node, ast.comprehension) and node.is_async:
            raise CalcError("async is not allowed")

    out: list[str] = []
    written = 0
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

    def timed(fn):
        def call(*args, **kwargs):
            check_time()
            return fn(*args, **kwargs)
        return call

    def write(text):
        nonlocal written
        written += len(text)
        if written > MAX_TEXT:
            raise CalcError("output too large")
        out.append(text)

    env = {"__builtins__": {}, **FUNCS, "print": lambda *a: write(" ".join(str(_shown(v)) for v in a))}
    body, last = tree.body, None
    if body and isinstance(body[-1], ast.Expr):
        body, last = body[:-1], body[-1]
    # Count loop iterations so a runaway loop stops instead of hanging the server.
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, (ast.For, ast.While, ast.FunctionDef)):
            node.body.insert(0, ast.Expr(ast.Call(ast.Name("_tick", ast.Load()), [], [])))
    env.update(_tick=tick, _rounds=count_rounds, _format=_format, _shown=_shown, _cmp=_cmp, _in=_in, _mul=_mul, _imul=_imul,
               _lshift=_lshift, _add=_add, _iadd=_iadd, _mod=_mod, _floordiv=_floordiv, _meth=_meth)
    env.update({name: timed(env[name]) for name in SLOW})
    tree = ast.fix_missing_locations(_Guard().visit(ast.Module(body=body, type_ignores=[])))
    try:
        exec(compile(tree, "<calc>", "exec"), env)
        if last is not None:
            expr = ast.fix_missing_locations(_Guard().visit(ast.Expression(last.value)))
            value = eval(compile(expr, "<calc>", "eval"), env)
            if isinstance(value, int) and not isinstance(value, bool):
                write(_int_text(value))
            elif value is not None:
                write(repr(_shown(value)))
    finally:
        env.clear()  # a def in the code refers to env, which would keep all of its values in memory
    return "\n".join(out) or "(no output)"


TOOL = {
    "name": "calc",
    "description": (
        "Evaluate a few lines of Python-like arithmetic: ints, strings, bytes, lists, assignments, "
        "for/while/if, def, list comprehensions, and list/str/bytes methods such as .append and .decode. Returns the last line's value (ints also in hex) and anything "
        "printed. Helpers: " + ", ".join(FUNCS) + ". sorted takes reverse=True and pow takes a modulus; "
        "** is not allowed. No imports, other attributes, or files. Example:\n"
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
        except MemoryError:
            text, err = f"MemoryError: the calculation needs more than {MEMORY_LIMIT >> 20} MB", True
        except Exception as e:  # report every failure to the model as a tool error
            text, err = f"{type(e).__name__}: {e}", True
        gc.collect()  # lists that hold themselves would otherwise count towards the memory of the next call
        result = {"content": [{"type": "text", "text": text}], "isError": err}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _limit_memory(limit: int = MEMORY_LIMIT) -> bool:
    """Put this process under a memory cap: a Job Object on Windows, RLIMIT_AS elsewhere.
    Without the cap (False) the calculator still works, with only the size checks above."""
    try:
        if sys.platform != "win32":
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
            return True
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)  # left open for the life of the process
        if not job:
            return False
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = limit
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):  # Extended info
            return False
        return bool(k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()))
    except Exception:
        return False


def main() -> None:
    _limit_memory()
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
