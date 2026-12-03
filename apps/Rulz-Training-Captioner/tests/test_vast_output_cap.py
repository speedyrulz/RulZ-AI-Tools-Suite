"""The PC caps what a rented instance can send back (the instance is someone else's machine)."""
import sys

from captioner import vast


def test_ssh_output_over_the_cap_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "MAX_OUTPUT", 100_000)
    r = vast.Remote("203.0.113.5", 22, tmp_path / "kh")
    flood = [sys.executable, "-c", "import sys\nfor _ in range(100): sys.stdout.write('x' * 10000)"]
    code, out, err = r._run(flood, 30)
    assert code == 125 and out == b"" and b"more output" in err


def test_ssh_output_under_the_cap_comes_back_whole(tmp_path):
    r = vast.Remote("203.0.113.5", 22, tmp_path / "kh")
    echo = [sys.executable, "-c", "import sys\nsys.stdout.write(sys.stdin.read().upper())\nsys.stderr.write('e')"]
    assert r._run(echo, 30, data=b"abc") == (0, b"ABC", b"e")
