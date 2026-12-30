"""Which ssh and scp a job uses, and that they get their options as meant, also from a Git Bash window on Windows.

Git for Windows has an ssh of its own, first on the PATH in Git Bash. It takes its command line apart by other rules than
Windows' programs: an option with quotes but no spaces ran into the ones after it, and ssh only printed its usage.
Nothing here connects to anything.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mqo.remote import own, transfer, vast


def _ssh_programs():
    """Every ssh of this PC that a job could get: the one it chooses, and Git's."""
    found = [transfer.ssh_program("ssh")]
    git = shutil.which("git")
    if os.name == "nt" and git:
        found += [str(p) for p in (Path(git).parents[1] / "usr/bin/ssh.exe", Path(git).parents[2] / "usr/bin/ssh.exe") if p.is_file()]
    return [p for p in found if shutil.which(p)]


class SshProgramTests(unittest.TestCase):
    def test_every_ssh_gets_the_known_hosts_file_as_meant(self):
        programs = _ssh_programs()
        if not programs:
            self.skipTest("no ssh on this PC")
        with tempfile.TemporaryDirectory() as tmp:
            for program in programs:
                for name in ("plain", "with space"):
                    with self.subTest(program=program, name=name):
                        hosts = Path(tmp) / name
                        # -G: print the settings, connect to nothing
                        done = subprocess.run([program, "-G"] + transfer._ssh_opts(hosts) + ["-p", "40022", "root@127.0.0.1", "true"],
                                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        lines = done.stdout.splitlines()
                        self.assertIn(f"userknownhostsfile {hosts}", lines)
                        self.assertIn("port 40022", lines)
                        self.assertIn("user root", lines)

    def test_windows_own_programs_come_before_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "System32" / "OpenSSH"
            folder.mkdir(parents=True)
            (folder / "ssh.exe").write_bytes(b"")
            with patch.dict(os.environ, {"SystemRoot": tmp}):
                self.assertEqual(transfer.ssh_program("ssh", windows=True), str(folder / "ssh.exe"))
                self.assertEqual(transfer.ssh_program("scp", windows=True), "scp")  # not there: the PATH decides
                self.assertEqual(transfer.ssh_program("ssh", windows=False), "ssh")

    def test_rentals_and_own_instances_use_it(self):
        used = []

        def run(args, *rest, **kwargs):
            used.append(args[0])
            return subprocess.CompletedProcess(args, 0, '@mqo {"ok": true}\n', "")
        with patch.object(transfer, "ssh_program", lambda name: "chosen-" + name), \
                patch.object(own, "_run", run), patch.object(vast.subprocess, "run", run):
            link = own._Link(1, "127.0.0.1", 22)
            link.ask("probe")
            link.copy("a", "b")
            vast._ssh("127.0.0.1", 22, "true")
            vast._scp("127.0.0.1", 22, "a", "b")
        self.assertEqual(used, ["chosen-ssh", "chosen-scp"] * 2)


if __name__ == "__main__":
    unittest.main()
