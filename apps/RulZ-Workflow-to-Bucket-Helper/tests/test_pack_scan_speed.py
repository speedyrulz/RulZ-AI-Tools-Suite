"""Looking through the custom node packs goes only into the parts of a file that are about its mappings. Counts of what is
looked at, never times, and the same names as before."""
import ast

import pytest

from wf2bucket import nodes as N

SOURCES = {
    "empty": "",
    "no mappings": "class A:\n    def run(self):\n        return 1\n",
    "not python": "NODE_CLASS_MAPPINGS = {'A': 1\n",
    "schema only": 'io.Schema(node_id="NewStyle")\n',
    "schema and mappings": 'io.Schema(node_id = \'NewStyle\')\nNODE_CLASS_MAPPINGS = {"Old": 1}\n',
    "several lines": 'x = 1\nNODE_CLASS_MAPPINGS = {\n    "A": 1,\n\n    # a note\n    "B":\n        2,\n    **OTHER, KEY: 3, 4: 5,\n}\ny = 2\n',
    "typed": 'NODE_CLASS_MAPPINGS: dict[str, type] = {"A": 1}\nNODE_CLASS_MAPPINGS: dict\n',
    "one by one": 'NODE_CLASS_MAPPINGS = {}\nNODE_CLASS_MAPPINGS["A"] = 1\nNODE_CLASS_MAPPINGS[name] = 2\nNODE_CLASS_MAPPINGS["B"], z = 1, 2\n',
    "two targets": 'a = NODE_CLASS_MAPPINGS = {"A": 1}\n',
    "update": 'NODE_CLASS_MAPPINGS.update({"A": 1})\nNODE_CLASS_MAPPINGS.update(other)\nNODE_CLASS_MAPPINGS.update()\n',
    "update over lines": 'NODE_CLASS_MAPPINGS.update(\n    {\n        "A": 1,\n    }\n)\n',
    "deep inside": 'def f():\n    try:\n        import x\n    except ImportError:\n        pass\n    else:\n        if x:\n'
                   '            for k in (1, 2):\n                NODE_CLASS_MAPPINGS.update({"A": k})\n'
                   'class C:\n    NODE_CLASS_MAPPINGS = {"B": 1}\n',
    "in expressions": 'x = [NODE_CLASS_MAPPINGS.update({"A": i}) for i in range(3)]\nf = lambda: NODE_CLASS_MAPPINGS.update({"B": 1})\n'
                      'def g(a=NODE_CLASS_MAPPINGS.update({"C": 1})):\n    pass\n'
                      'match 1:\n    case 1:\n        NODE_CLASS_MAPPINGS["D"] = 1\n'
                      'with a as b, NODE_CLASS_MAPPINGS.update({"E": 1}):\n    pass\n',
    "in a decorator": '@reg(\n    NODE_CLASS_MAPPINGS.update({"A": 1})\n)\ndef f():\n    pass\n',
    "one line": 'x = 1; NODE_CLASS_MAPPINGS = {"A": 1}; NODE_CLASS_MAPPINGS["B"] = 2\n',
    "unicode": '"""Ünï\u2028 \x0c text"""\nä = "ß\u2029"\nNODE_CLASS_MAPPINGS = {"Größe 图像": 1}\n',
    "form feed": 'a = 1\n\x0c\nb = 2\nNODE_CLASS_MAPPINGS = {"A": 1}\n',
    "continued": 'NODE_CLASS_MAPPINGS \\\n    = \\\n    {"A": 1}\n',
    "only a comment": '# NODE_CLASS_MAPPINGS\nOTHER = {"A": 1}\n',
    "no last line end": 'NODE_CLASS_MAPPINGS = {"A": 1}',
}


@pytest.mark.parametrize("what", SOURCES)
def test_the_names_are_those_of_a_look_at_every_part(what, monkeypatch):
    got = N._mapping_keys(SOURCES[what])
    monkeypatch.setattr(N, "_walk_near", lambda tree, text, word: ast.walk(tree))
    assert got == N._mapping_keys(SOURCES[what])


def test_the_names_are_found():
    assert N._mapping_keys(SOURCES["several lines"]) == {"A", "B"}
    assert N._mapping_keys(SOURCES["deep inside"]) == {"A", "B"}
    assert N._mapping_keys(SOURCES["in expressions"]) == {"A", "B", "C", "D", "E"}
    assert N._mapping_keys(SOURCES["unicode"]) == {"Größe 图像"}


def test_the_classes_around_the_mappings_are_not_walked():
    text = "".join(f"class N{i}:\n    def run(self, a, b):\n        return [x + 1 for x in a if x > b]\n" for i in range(200))
    text += "NODE_CLASS_MAPPINGS = {" + ", ".join(f'"N{i}": N{i}' for i in range(200)) + "}\n"
    tree = ast.parse(text)
    near = list(N._walk_near(tree, text, "NODE_CLASS_MAPPINGS"))
    assert len(near) < 700 < 5000 < sum(1 for _ in ast.walk(tree))
    assert len(N._mapping_keys(text)) == 200
