"""The fake vast.ai of tests/rental for the TypeScript tests: prints {"port", "key", "account"}, then answers every line on
stdin with its state. Ends when stdin closes. Reached on 127.0.0.1 only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rental"))
from fake_vast import ACCOUNT, KEY, FakeVast  # noqa: E402

server = FakeVast()
print(json.dumps({"port": server.port, "key": KEY, "account": ACCOUNT}), flush=True)
for _ in sys.stdin:
    with server.lock:
        print(json.dumps({"machines": sorted(server.machines), "created": server.created, "deleted": server.deleted}), flush=True)
server.close()
