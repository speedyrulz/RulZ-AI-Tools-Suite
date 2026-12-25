"""0.17.0: a real process that repairs a file through the Library and is ended at a chosen step, and one that starts the
app again on what is left. Run by test_0170_repair.py (not a test itself).

run <folder> <k> <before|after> <native|links>: exit code 9 = ended at step k, 0 = there were fewer steps.
recover <folder>: start the app, let it look at the open repair, scan everything, print what is there as JSON.
swap <folder> <native|links>: only the short part (fsops repair-swap), ended before and after every call that changes
something, run again, ended again at some of its calls, and run once more (POSIX: it forks).
agent <k> <before|after> <wsl_agent.py> <args...>: the WSL helper itself, ended at step k of its swap."""
import hashlib
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
MTIME_NS = 1_600_000_000_123_456_700
HEAD = json.dumps({'x.lora_A.weight': {'dtype': 'F32', 'shape': [10000], 'data_offsets': [0, 40000]}}).encode()
GOOD = struct.pack('<Q', len(HEAD)) + HEAD + b'good' * 10000
BAD = GOOD[:20000] + b'!' + GOOD[20001:]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def library(base: Path, **kw):
    from rulz_model_library import sources
    from rulz_model_library.config import Root, Settings
    from rulz_model_library.service import Library
    sources.detect_roots = lambda s, wsl=True, cancel=None: []
    Library._list_distros = staticmethod(lambda: [])
    Library._auto_distro = staticmethod(lambda settings, cancel=None: '')
    Library.AUTO_EMPTY = False
    roots = [Root('win-a', 'Models A', 'win', str(base / 'models'), 'custom'),
             Root('win-b', 'Models B', 'win', str(base / 'more'), 'comfyui')]
    return Library(Settings(roots=roots, **kw), data_dir=base / 'data', allow_index_rebuild=True)


def wait(cond, timeout=40.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise SystemExit('timed out')
        time.sleep(0.005)


def scan(lib):
    lib.rescan()
    wait(lambda: not lib.scan_status()['running'])


def make(base: Path):
    """The flagged file, its healthy copy, and a library that knows both. The flag is put there the way a re-check
    does (Index.put_verify), without the wait for one."""
    f, d = base / 'models' / 'loras' / 'face.safetensors', base / 'more' / 'copy.safetensors'
    for p, data in ((f, BAD), (d, GOOD), (f.with_name('face.json'), b'{}')):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        os.utime(p, ns=(MTIME_NS, MTIME_NS))
    lib = library(base, hash_auto=False)
    lib._ready.wait(20)
    scan(lib)
    for p in (f, d):
        row = lib._index.get('win:' + str(p))
        lib._index.set_hash('win', row['real_path'], sha(GOOD), row['size'], row['mtime'])
    row = lib._index.get('win:' + str(f))
    assert lib._index.put_verify('win', row['real_path'], row['size'], row['mtime'], sha(GOOD), sha(BAD), 'changed')
    return lib, 'win:' + str(f), 'lib:win:' + str(d)


def wrap_steps(k: int, after: bool, links: bool) -> list:
    """End this process at the k-th step of the action worker: a rename, link, unlink, new or removed folder, replaced
    file (record and journals), or index write."""
    from rulz_model_library import fsops
    from rulz_model_library.index import Index
    seen = []

    def wrap(owner, name):
        real = getattr(owner, name)

        def step(*a, **kw):
            if threading.current_thread().name != 'ml-action':
                return real(*a, **kw)
            seen.append(name)
            mine = len(seen) == k
            if mine and not after:
                os._exit(9)
            try:
                return real(*a, **kw)
            finally:  # also when it was refused
                if mine:
                    os._exit(9)

        setattr(owner, name, step)

    for name in ('replace', 'link', 'unlink', 'mkdir', 'rmdir') + (('rename',) if fsops.IS_WINDOWS else ()):
        wrap(os, name)
    for name in ('set_hash', 'put_verify', 'forget_pickle'):
        wrap(Index, name)
    if links:
        def unsupported(src, dst):
            raise fsops._Unsupported()
        fsops._renameat2_noreplace = unsupported
    else:
        wrap(fsops, '_renameat2_noreplace')
    return seen


def run(base: Path, k: int, when: str, how: str) -> None:
    lib, key, donor = make(base)
    plan = lib.repair_plan(key, donor)
    assert plan['ok'], plan
    seen = wrap_steps(k, when == 'after', how == 'links')
    lib.repair(key, donor, plan['fingerprint'])
    wait(lambda: not lib.action_status()['running'])
    last = lib.action_status()['last']
    assert last['ok'] and last['op'] == 'repair', last
    print(json.dumps(seen))
    lib.close()


def recover(base: Path) -> None:
    lib = library(base, hash_auto=True)
    wait(lambda: lib._ready.is_set() and not lib.action_status()['running'])
    scan(lib)
    wait(lambda: not lib.hash_status()['running'])
    key = 'win:' + str(base / 'models' / 'loras' / 'face.safetensors')
    row = lib.file(key) or {}
    out = {'sha': row.get('sha256'), 'flags': row.get('flags'), 'verify': (row.get('verify') or {}).get('state'),
           'open': lib.repair_open(), 'record': bool(lib._repairs), 'held': lib.held(),
           'history': [(h['op'], h['result']) for h in lib.action_history()], 'blocked': len(lib._hash._blocked)}
    print(json.dumps(out))
    lib.close()


def staged(base: Path) -> dict:
    """A damaged file with its staged copy next to it: the request of the short part."""
    from rulz_model_library import fsops
    f, d = base / 'r' / 'loras' / 'm.safetensors', base / 'r' / 'd.safetensors'
    f.parent.mkdir(parents=True)
    for p, data in ((f, BAD), (d, GOOD), (f.with_suffix('.png'), b'p')):
        p.write_bytes(data)
        os.utime(p, ns=(MTIME_NS, MTIME_NS))
    req = {'side': 'win', 'path': str(f), 'roots': [str(base / 'r')], 'holding': str(base / 'hold'), 'root_id': 'r',
           'expected': sha(GOOD), 'found': sha(BAD)}
    got = fsops.run_op(dict(req, op='repair-stage', donor=str(d), donor_roots=[str(base / 'r')], op_id='a' * 12,
                            expect_size=len(BAD), expect_mtime=f.stat().st_mtime))
    assert got['result'] == 'staged', got
    return dict(req, op='repair-swap', nonce='ab' * 8, partial=got['partial'], ident=got['ident'],
                partial_ident=got['partial_ident'])


def forked(req: dict, k: int, after: bool, links: bool, fresh: bool) -> int:
    from rulz_model_library import fsops
    pid = os.fork()
    if pid:
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    seen = [0]

    def wrap(real):
        def step(*a, **kw):
            seen[0] += 1
            if seen[0] == k and not after:
                os._exit(9)
            mine = seen[0] == k
            try:
                return real(*a, **kw)
            finally:  # also when it was refused
                if mine:
                    os._exit(9)
        return step

    for name in ('mkdir', 'link', 'unlink', 'replace', 'rmdir', 'fsync', 'open', 'utime'):
        setattr(os, name, wrap(getattr(os, name)))
    if links:
        def unsupported(src, dst):
            raise fsops._Unsupported()
        fsops._renameat2_noreplace = unsupported
    else:
        fsops._renameat2_noreplace = wrap(fsops._renameat2_noreplace)
    try:
        out = fsops.run_op(dict(req, fresh=fresh))
    except BaseException as e:
        print('raised', repr(e))
        os._exit(3)
    os._exit(0 if out['result'] == 'repaired' else 4)


def check_swapped(base: Path, req: dict) -> None:
    from rulz_model_library import fsops
    f = Path(req['path'])
    assert f.read_bytes() == GOOD and f.stat().st_nlink == 1 and f.stat().st_mtime_ns == MTIME_NS
    assert (base / 'r' / 'd.safetensors').read_bytes() == GOOD
    assert sorted(os.listdir(f.parent)) == ['m.png', 'm.safetensors']
    held = fsops.held_list([req['holding']], 'win')
    assert len(held) == 1 and held[0]['state'] == 'held' and held[0]['check_pending'] and not held[0]['problem'], held
    assert held[0]['reason'] == 'repair' and held[0]['files'][0]['sha256'] == sha(BAD)
    kept = Path(req['holding']) / held[0]['id'] / f.name
    assert kept.read_bytes() == BAD and kept.stat().st_nlink == 1


def swap(base: Path, links: bool) -> None:
    n = runs = 0

    def fresh_state() -> tuple:
        nonlocal n
        n += 1
        return base / str(n), staged(base / str(n))

    for after in (False, True):
        k = 0
        while True:
            k += 1
            where, req = fresh_state()
            code = forked(req, k, after, links, True)
            if code == 0:
                check_swapped(where, req)
                break
            assert code == 9, (k, after, code)
            assert forked(req, 0, False, links, False) == 0, (k, after)
            check_swapped(where, req)
            for k2 in range(1 + k % 4, 60, 4):  # ended twice
                where, req = fresh_state()
                assert forked(req, k, after, links, True) == 9
                code = forked(req, k2, after, links, False)
                assert code in (0, 9), (k, k2, after, code)
                if code == 9:
                    assert forked(req, 0, False, links, False) == 0, (k, k2, after)
                check_swapped(where, req)
                runs += 1
                if code == 0:
                    break
        assert k > 15
    print(runs)


def agent(k: int, after: bool, script: str, args: list) -> int:
    sys.path.insert(0, os.path.dirname(script))
    import fsops
    import wsl_agent
    if args[0] == 'fileop' and '"repair-swap"' in args[1]:
        seen = [0]

        def wrap(owner, name):
            real = getattr(owner, name)

            def step(*a, **kw):
                seen[0] += 1
                if seen[0] == k and not after:
                    os._exit(9)
                mine = seen[0] == k
                try:
                    return real(*a, **kw)
                finally:
                    if mine:
                        os._exit(9)
            setattr(owner, name, step)

        for name in ('replace', 'unlink', 'mkdir', 'rmdir', 'link'):
            wrap(os, name)
        wrap(fsops, '_renameat2_noreplace')
    return wsl_agent.main(args)


if __name__ == '__main__':
    if sys.argv[1] == 'agent':
        sys.exit(agent(int(sys.argv[2]), sys.argv[3] == 'after', sys.argv[4], sys.argv[5:]))
    sys.path.insert(0, str(APP))
    folder = Path(sys.argv[2])
    if sys.argv[1] == 'run':
        run(folder, int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif sys.argv[1] == 'swap':
        swap(folder, sys.argv[3] == 'links')
    else:
        recover(folder)
