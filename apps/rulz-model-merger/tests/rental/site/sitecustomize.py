"""Loaded by every Python process of a rental test that has this folder on PYTHONPATH (the engine, its reaper, the
rental check). It leaves them no way to anything but the fake vast.ai on 127.0.0.1:

* requests to https://console.vast.ai go to the fake server, with an X-Test-From header that says who asks;
* every other address is refused, at the level of sockets too;
* every start of ssh and scp, by name or by path, starts fake_ssh.py instead (a real child process on the same console, as ssh is);
* time.sleep is shortened by RENTAL_TEST_SLEEP (1 = as shipped).

If any of this cannot be set up, the process ends at once: Python would only print a line and go on.
"""
import os
import sys


def set_up():
    import json
    import socket
    import subprocess
    import time

    port = int(os.environ["RENTAL_TEST_PORT"])
    folder = os.environ["RENTAL_TEST_DIR"]
    factor = float(os.environ.get("RENTAL_TEST_SLEEP", "1"))
    here = os.path.dirname(os.path.abspath(__file__))
    argv = list(sys.orig_argv)
    role = next((name for name, mark in (("reaper", "mqo.remote.reaper"), ("runner", "mqo_run.py"),
                                         ("check", "rental_check.py")) if any(mark in a for a in argv)), "other")
    with open(os.path.join(folder, "pythons.txt"), "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "role": role, "argv": argv}) + "\n")

    # Sockets: nothing but the fake server.
    plain_connect, plain_connect_ex, plain_info = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def allowed(address):
        if not (isinstance(address, tuple) and address[0] == "127.0.0.1" and address[1] == port):
            raise ConnectionRefusedError("a rental test reaches nothing but its fake server")

    def connect(self, address):
        allowed(address)
        return plain_connect(self, address)

    def connect_ex(self, address):
        allowed(address)
        return plain_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if host not in ("127.0.0.1", b"127.0.0.1"):
            raise socket.gaierror("a rental test looks up no names")
        return plain_info(host, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo

    import requests
    plain_request = requests.sessions.Session.request

    def request(self, method, url, **kwargs):
        real = "https://console.vast.ai/"
        if not url.startswith(real):
            raise requests.ConnectionError("a rental test reaches nothing but its fake server")
        self.trust_env = False   # no proxy, no .netrc
        kwargs["headers"] = {**(kwargs.get("headers") or {}), "X-Test-From": f"{role}:{os.getpid()}"}
        return plain_request(self, method, f"http://127.0.0.1:{port}/" + url[len(real):], **kwargs)

    requests.sessions.Session.request = request

    class Popen(subprocess.Popen):   # subprocess.run starts its programs with it too
        def __init__(self, args, *rest, **kwargs):
            if isinstance(args, (list, tuple)) and args:
                # "ssh", or Windows' own by its whole path
                name = os.path.basename(str(args[0])).lower().removesuffix(".exe")
                if name in ("ssh", "scp"):
                    args = [sys._base_executable, "-I", "-S", os.path.join(here, "fake_ssh.py"), folder, name, *map(str, args[1:])]
            super().__init__(args, *rest, **kwargs)

    subprocess.Popen = Popen

    plain_sleep = time.sleep
    time.sleep = lambda seconds: plain_sleep(seconds * factor)


try:
    set_up()
except BaseException as exc:  # noqa: BLE001
    sys.stderr.write(f"rental test: sitecustomize failed: {type(exc).__name__}: {exc}\n")
    sys.stderr.flush()
    os._exit(97)
