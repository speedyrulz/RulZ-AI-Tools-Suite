"""Linux-only checks of fsops and the agent's fileop command (unittest, so they run in WSL without pytest):

    cd <app folder> && python3 -m unittest tests.test_fsops_posix -v

Everything happens in a fresh folder under the home folder (~/rulz-ml-test-<random>, removed afterwards), with the
holding folder inside it: never a real model folder or the real ~/.rulz-model-trash."""
import errno
import hashlib
import json
import os
import subprocess
import sys
import unittest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(APP, 'rulz_model_library')
AGENT = os.path.join(PKG, 'wsl_agent.py')
if PKG not in sys.path:
    sys.path.insert(0, PKG)

import fsops  # noqa: E402  (the same import the agent uses)


def remove_tree(top):
    """Remove the test's own temp folder bottom-up with unlink/rmdir (no rmtree; links are unlinked, never
    followed). Only folders named rulz-ml-test-*."""
    if not os.path.basename(top).startswith('rulz-ml-test-') or not os.path.isdir(top) or os.path.islink(top):
        return
    for dirpath, dirnames, filenames in os.walk(top, topdown=False, followlinks=False):
        for n in filenames:
            os.unlink(os.path.join(dirpath, n))
        for n in dirnames:
            p = os.path.join(dirpath, n)
            if os.path.islink(p):
                os.unlink(p)
            else:
                os.rmdir(p)
    os.rmdir(top)


@unittest.skipIf(os.name == 'nt', 'Linux only')
class PosixFsops(unittest.TestCase):
    def setUp(self):
        self.base = os.path.join(os.path.expanduser('~'), 'rulz-ml-test-' + os.urandom(4).hex())
        os.mkdir(self.base)
        self.root = os.path.join(self.base, 'root')
        self.other = os.path.join(self.base, 'other')
        self.holding = os.path.join(self.base, 'holding')
        os.makedirs(os.path.join(self.root, 'loras'))
        os.mkdir(self.other)
        self.model = os.path.join(self.root, 'loras', 'face.safetensors')
        self.data = b'model-bytes' * 5000
        with open(self.model, 'wb') as f:
            f.write(self.data)
        for name, body in (('face.preview.png', b'png'), ('face.json', b'{}')):
            with open(os.path.join(self.root, 'loras', name), 'wb') as f:
                f.write(body)
        self._saved = fsops._renameat2

    def tearDown(self):
        fsops._renameat2 = self._saved
        remove_tree(self.base)

    def write(self, path, data=b'x'):
        with open(path, 'wb') as f:
            f.write(data)
        return path

    def expect(self, path):
        st = os.stat(path)
        return {'expect_size': st.st_size, 'expect_mtime': st.st_mtime}

    def agent(self, req):
        proc = subprocess.run([sys.executable, '-B', AGENT, 'fileop', json.dumps(req)], capture_output=True,
                              text=True, timeout=120)
        lines = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return lines[-1], lines

    # ---- rename_noreplace

    def test_renameat2_refuses_an_existing_target(self):
        a = self.write(os.path.join(self.base, 'a'), b'a')
        b = self.write(os.path.join(self.base, 'b'), b'b')
        self.assertTrue(fsops._load_renameat2(), 'renameat2 should exist in glibc 2.28+')
        with self.assertRaises(FileExistsError):
            fsops.rename_noreplace(a, b)
        with open(b, 'rb') as f:
            self.assertEqual(f.read(), b'b')
        fsops.rename_noreplace(a, os.path.join(self.base, 'c'))
        self.assertFalse(os.path.exists(a))

    def test_eexist_never_falls_back_to_link(self):
        a = self.write(os.path.join(self.base, 'a'), b'a')
        b = self.write(os.path.join(self.base, 'b'), b'b')
        real_link = os.link
        used = []
        os.link = lambda *x, **k: used.append(x) or real_link(*x, **k)
        try:
            with self.assertRaises(FileExistsError):
                fsops.rename_noreplace(a, b)
        finally:
            os.link = real_link
        self.assertEqual(used, [])

    def test_link_fallback_when_renameat2_is_unsupported(self):
        def unsupported(*args):
            import ctypes
            ctypes.set_errno(errno.ENOSYS)
            return -1
        fsops._renameat2 = unsupported
        a = self.write(os.path.join(self.base, 'a'), b'a')
        b = self.write(os.path.join(self.base, 'b'), b'b')
        with self.assertRaises(FileExistsError):
            fsops.rename_noreplace(a, b)
        self.assertTrue(os.path.exists(a))
        fsops.rename_noreplace(a, os.path.join(self.base, 'c'))
        self.assertFalse(os.path.exists(a))
        self.assertEqual(os.stat(os.path.join(self.base, 'c')).st_nlink, 1)
        fsops._renameat2 = False  # the symbol is missing: same fallback
        fsops.rename_noreplace(os.path.join(self.base, 'c'), os.path.join(self.base, 'd'))
        self.assertTrue(os.path.exists(os.path.join(self.base, 'd')))

    def test_no_link_support_is_refused(self):
        fsops._renameat2 = False
        a = self.write(os.path.join(self.base, 'a'), b'a')
        real_link = os.link

        def nolink(*x, **k):
            raise OSError(errno.EPERM, 'not permitted')
        os.link = nolink
        try:
            with self.assertRaises(fsops.OpError) as e:
                fsops.rename_noreplace(a, os.path.join(self.base, 'z'))
        finally:
            os.link = real_link
        self.assertEqual(e.exception.code, 'unsupported')
        self.assertTrue(os.path.exists(a))

    def test_a_symlink_is_renamed_as_a_link(self):
        target = self.write(os.path.join(self.base, 'target.safetensors'), b'target')
        link = os.path.join(self.root, 'loras', 'l.safetensors')
        os.symlink(target, link)
        for impl in (self._saved, False):
            fsops._renameat2 = impl
            new = link + '.x.safetensors'
            fsops.rename_noreplace(link, new)
            self.assertTrue(os.path.islink(new))
            self.assertEqual(os.readlink(new), target)
            fsops.rename_noreplace(new, link)
        with open(target, 'rb') as f:
            self.assertEqual(f.read(), b'target')

    # ---- the agent, end to end

    def test_agent_rename_and_clash(self):
        roots = [self.root]
        res, _ = self.agent(dict(op='rename', path=self.model, new_name='smile.safetensors', roots=roots,
                                 **self.expect(self.model)))
        self.assertEqual(res['type'], 'result')
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, 'loras'))),
                         ['smile.json', 'smile.preview.png', 'smile.safetensors'])
        new = os.path.join(self.root, 'loras', 'smile.safetensors')
        self.write(os.path.join(self.root, 'loras', 'face.json'), b'taken')
        res, _ = self.agent(dict(op='rename', path=new, new_name='face.safetensors', roots=roots, **self.expect(new)))
        self.assertEqual((res['type'], res['code']), ('error', 'exists'))
        self.assertTrue(os.path.exists(new))

    def test_agent_move_copy_hold_restore_empty(self):
        roots = [self.root, self.other]
        dest = os.path.join(self.root, 'sorted')
        res, _ = self.agent(dict(op='move', path=self.model, dest_dir=dest, roots=roots, **self.expect(self.model)))
        self.assertEqual(res['type'], 'result', res)
        moved = os.path.join(dest, 'face.safetensors')
        self.assertEqual(sorted(os.listdir(dest)), ['face.json', 'face.preview.png', 'face.safetensors'])
        # a verified copy (same filesystem here, which copy does not mind)
        sha = hashlib.sha256(self.data).hexdigest()
        res, lines = self.agent(dict(op='copy', src=moved, dest_dir=os.path.join(self.other, 'x'),
                                     op_id='0123456789ab', sha256=sha, roots=roots, **self.expect(moved)))
        self.assertEqual(res['type'], 'result', res)
        with open(os.path.join(self.other, 'x', 'face.safetensors'), 'rb') as f:
            self.assertEqual(f.read(), self.data)
        self.assertEqual(os.stat(os.path.join(self.other, 'x', 'face.safetensors')).st_mtime_ns,
                         os.stat(moved).st_mtime_ns)
        res, _ = self.agent(dict(op='copy', src=moved, dest_dir=os.path.join(self.other, 'y'),
                                 op_id='0123456789ab', sha256='0' * 64, roots=roots, **self.expect(moved)))
        self.assertEqual(res['code'], 'mismatch')
        self.assertFalse(os.path.exists(os.path.join(self.other, 'y')))
        self.assertTrue(os.path.exists(moved))
        # hold, list, restore under a new name, hold again, empty
        res, _ = self.agent(dict(op='hold', path=moved, holding=self.holding, root_id='r', reason='delete',
                                 sha256=sha, roots=roots, **self.expect(moved)))
        self.assertEqual(res['type'], 'result', res)
        eid = res['id']
        self.assertFalse(os.path.exists(moved))
        res, _ = self.agent(dict(op='held-list', holding=self.holding, roots=roots))
        self.assertEqual([e['id'] for e in res['entries']], [eid])
        self.assertEqual(res['entries'][0]['side'], 'wsl')
        res, _ = self.agent(dict(op='restore', holding=self.holding, id=eid, new_name='back.safetensors',
                                 roots=roots))
        self.assertEqual(res['type'], 'result', res)
        back = os.path.join(dest, 'back.safetensors')
        self.assertEqual(sorted(os.listdir(dest)), ['back.json', 'back.preview.png', 'back.safetensors'])
        res, _ = self.agent(dict(op='hold', path=back, holding=self.holding, root_id='r', reason='delete',
                                 roots=roots, **self.expect(back)))
        eid = res['id']
        res, _ = self.agent(dict(op='empty', holding=self.holding, ids=[eid, '../../etc']))
        self.assertEqual([r['ok'] for r in res['results']], [True, False])
        self.assertEqual(os.listdir(self.holding), [])

    def test_agent_refuses_paths_outside_the_roots(self):
        res, _ = self.agent(dict(op='rename', path=self.model, new_name='x.safetensors', roots=[self.other],
                                 **self.expect(self.model)))
        self.assertEqual(res['code'], 'outside')
        res, _ = self.agent(dict(op='cleanup-partial', path=self.model, roots=[self.root]))
        self.assertEqual(res['code'], 'invalid')
        self.assertTrue(os.path.exists(self.model))

    def test_agent_empty_refuses_a_symlink_that_replaced_a_held_file(self):
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        eid = res['id']
        precious = self.write(os.path.join(self.base, 'precious'), b'keep')
        held = os.path.join(self.holding, eid, 'face.safetensors')
        os.unlink(held)
        os.symlink(precious, held)
        res, _ = self.agent(dict(op='empty', holding=self.holding, ids=[eid]))
        self.assertFalse(res['results'][0]['ok'])
        with open(precious, 'rb') as f:
            self.assertEqual(f.read(), b'keep')

    def test_agent_empty_refuses_an_entry_folder_that_is_a_link(self):
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        eid = res['id']
        entry = os.path.join(self.holding, eid)
        elsewhere = os.path.join(self.base, 'elsewhere')
        os.mkdir(elsewhere)
        self.write(os.path.join(elsewhere, 'face.safetensors'), b'keep me')
        for n in os.listdir(entry):
            os.unlink(os.path.join(entry, n))
        os.rmdir(entry)
        os.symlink(elsewhere, entry)
        res, _ = self.agent(dict(op='empty', holding=self.holding, ids=[eid]))
        self.assertFalse(res['results'][0]['ok'])
        self.assertEqual(res['results'][0]['code'], 'outside')
        with open(os.path.join(elsewhere, 'face.safetensors'), 'rb') as f:
            self.assertEqual(f.read(), b'keep me')

    def test_a_relative_link_is_not_moved_to_another_folder(self):
        link = os.path.join(self.root, 'loras', 'rel.safetensors')
        os.symlink('face.safetensors', link)
        res, _ = self.agent(dict(op='move', path=link, dest_dir=os.path.join(self.root, 'x'), roots=[self.root],
                                 **self.expect(link)))
        self.assertEqual(res['code'], 'invalid')
        self.assertTrue(os.path.islink(link))
        res, _ = self.agent(dict(op='rename', path=link, new_name='rel2.safetensors', roots=[self.root],
                                 **self.expect(link)))
        self.assertEqual(res['type'], 'result')  # a rename in the same folder keeps it working
        self.assertEqual(os.path.realpath(os.path.join(self.root, 'loras', 'rel2.safetensors')),
                         os.path.realpath(self.model))

    def test_default_holding_is_the_home_one_for_home_files(self):
        """A dry run creates nothing: safe to check against the real home folder."""
        res, _ = self.agent(dict(op='hold', path=self.model, root_id='r', reason='delete', roots=[self.root],
                                 dry_run=True, **self.expect(self.model)))
        self.assertEqual(res['holding'], os.path.join(os.path.expanduser('~'), '.rulz-model-trash'))
        self.assertEqual(fsops.default_holding('/mnt/c/x/y.safetensors'), '/mnt/c/.rulz-model-trash')

    # ---- review fix round 1

    def test_a2_dotdot_after_a_link_cannot_reach_outside(self):
        """root/a/out -> <base>/elsewhere: root/a/out/../victim.rulz-partial-... is lexically inside the root but
        the kernel resolves it to elsewhere/../victim... = <base>/victim... outside every root."""
        os.mkdir(os.path.join(self.root, 'a'))
        elsewhere = os.path.join(self.base, 'elsewhere')
        os.mkdir(elsewhere)
        os.symlink(elsewhere, os.path.join(self.root, 'a', 'out'))
        victim = self.write(os.path.join(self.base, 'victim.rulz-partial-0123456789ab'), b'keep')
        sneaky = os.path.join(self.root, 'a', 'out', '..', 'victim.rulz-partial-0123456789ab')
        self.assertTrue(os.path.exists(sneaky))  # the kernel does reach the victim through it
        res, _ = self.agent(dict(op='cleanup-partial', path=sneaky, roots=[self.root]))
        self.assertEqual(res['type'], 'error')
        self.assertTrue(os.path.exists(victim))

    def test_codex_case_variant_sibling_model_keeps_its_side_files(self):
        loras = os.path.join(self.root, 'loras')
        self.write(os.path.join(loras, 'FACE.safetensors'), b'other model')
        self.write(os.path.join(loras, 'FACE.json'), b'{"other": 1}')
        sides, shared = fsops.side_files(self.model)
        self.assertEqual((sides, shared), ([], 'FACE.safetensors'))
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        self.assertEqual(res['type'], 'result', res)
        self.assertTrue(os.path.exists(os.path.join(loras, 'FACE.json')))
        self.assertTrue(os.path.exists(os.path.join(loras, 'face.json')))  # shared: stays too

    def test_s2_holding_is_made_private_and_a_shared_one_is_refused(self):
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        self.assertEqual(res['type'], 'result', res)
        st = os.stat(self.holding)
        self.assertEqual((st.st_mode & 0o777, st.st_uid), (0o700, os.getuid()))
        shared = os.path.join(self.base, 'shared-holding')
        os.mkdir(shared)
        os.chmod(shared, 0o777)
        x = self.write(os.path.join(self.root, 'loras', 'x.safetensors'), b'x')
        res, _ = self.agent(dict(op='hold', path=x, holding=shared, root_id='r', reason='delete', roots=[self.root],
                                 **self.expect(x)))
        self.assertEqual(res.get('code'), 'unsafe')
        self.assertTrue(os.path.exists(x))

    def test_a7_default_holding_follows_a_linked_parent_to_mnt(self):
        if not os.path.isdir('/mnt/c'):
            self.skipTest('no /mnt/c')
        link = os.path.join(self.base, 'tomnt')
        os.symlink('/mnt/c', link)
        self.assertEqual(fsops.default_holding(os.path.join(link, 'x.safetensors')), '/mnt/c/.rulz-model-trash')

    def test_a4_closing_stdin_cancels_a_copy_cleanly(self):
        import hashlib
        data = os.urandom(fsops.CHUNK * 32)
        big = self.write(os.path.join(self.root, 'big.safetensors'), data)
        req = dict(op='copy', src=big, dest_dir=self.other, op_id='0123456789ab',
                   sha256=hashlib.sha256(data).hexdigest(), roots=[self.root, self.other], cancel_on_eof=True,
                   **self.expect(big))
        proc = subprocess.Popen([sys.executable, '-B', AGENT, 'fileop', json.dumps(req)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        lines = []
        for raw in proc.stdout:
            line = json.loads(raw)
            lines.append(line)
            if line['type'] == 'partial-created':
                proc.stdin.close()  # cancel
        proc.wait(30)
        err = proc.stderr.read()
        proc.stderr.close()
        self.assertEqual(proc.returncode, 0, err)
        self.assertIn('partial-removed', [x['type'] for x in lines])
        self.assertEqual(lines[-1].get('code'), 'cancelled')
        self.assertEqual(os.listdir(self.other), [])

    # ---- review round 3

    def test_r3_empty_rechecks_each_file_before_its_own_unlink(self):
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        eid = res['id']
        entry = os.path.join(self.holding, eid)
        real = fsops._check_entry_files

        def swap_after_check(j, lstat_name):
            targets = real(j, lstat_name)
            os.unlink(os.path.join(entry, 'face.json'))
            self.write(os.path.join(entry, 'face.json'), b'swapped in')
            return targets

        fsops._check_entry_files = swap_after_check
        try:
            out = fsops.run_op(dict(op='empty', side='wsl', holding=self.holding, ids=[eid]))['results'][0]
        finally:
            fsops._check_entry_files = real
        self.assertFalse(out['ok'])
        self.assertEqual(out['code'], 'changed')
        with open(os.path.join(entry, 'face.json'), 'rb') as f:
            self.assertEqual(f.read(), b'swapped in')

    # ---- review round 2

    def test_agy2_drvfs_is_decided_by_the_mount_not_the_name(self):
        if os.path.isdir('/mnt/c'):
            self.assertTrue(fsops._on_drvfs('/mnt/c'))
        self.assertFalse(fsops._on_drvfs(self.base))
        fake_mnt = os.path.join(self.base, 'mnt', 'x')  # looks like /.../mnt/x, is the home filesystem
        os.makedirs(fake_mnt)
        self.assertFalse(fsops._on_drvfs(fake_mnt))
        self.assertNotIn(fsops._mount_fstype(self.base), ('9p', 'drvfs', 'v9fs'))

    def test_agy2_a_holding_folder_with_group_bits_is_refused(self):
        os.mkdir(self.holding)
        os.chmod(self.holding, 0o750)  # no write for others, but not private either
        self.assertTrue(fsops.holding_problem(self.holding))
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        self.assertEqual(res.get('code'), 'unsafe')
        os.chmod(self.holding, 0o700)
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        self.assertEqual(res['type'], 'result', res)
        self.assertEqual(os.stat(os.path.join(self.holding, res['id'])).st_mode & 0o777, 0o700)

    def test_agy2_empty_checks_the_opened_entry_folder(self):
        res, _ = self.agent(dict(op='hold', path=self.model, holding=self.holding, root_id='r', reason='delete',
                                 roots=[self.root], **self.expect(self.model)))
        eid = res['id']
        os.chmod(os.path.join(self.holding, eid), 0o777)  # others could put things in it
        res, _ = self.agent(dict(op='empty', holding=self.holding, ids=[eid]))
        self.assertFalse(res['results'][0]['ok'])
        self.assertEqual(res['results'][0]['code'], 'unsafe')
        self.assertTrue(os.path.exists(os.path.join(self.holding, eid, 'face.safetensors')))

    def test_agy5_extension_case_rename_keeps_side_files_in_place(self):
        res, _ = self.agent(dict(op='rename', path=self.model, new_name='face.SAFETENSORS', roots=[self.root],
                                 **self.expect(self.model)))
        self.assertEqual(res['type'], 'result', res)
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, 'loras'))),
                         ['face.SAFETENSORS', 'face.json', 'face.preview.png'])

    def test_agy7_a_side_file_swapped_for_a_link_after_the_check_stops_the_hold(self):
        plan = fsops.run_op(dict(op='hold', side='wsl', path=self.model, holding=self.holding, root_id='r',
                                 reason='delete', roots=[self.root], dry_run=True, **self.expect(self.model)))
        verify = [dict(f['ident'], name=f['name']) for f in plan['files']]
        side = os.path.join(self.root, 'loras', 'face.json')
        os.unlink(side)
        os.symlink('/etc/hostname', side)
        with self.assertRaises(fsops.OpError) as e:
            fsops.run_op(dict(op='hold', side='wsl', path=self.model, holding=self.holding, root_id='r',
                              reason='delete', roots=[self.root], verify=verify, **self.expect(self.model)))
        self.assertEqual(e.exception.code, 'changed')
        self.assertTrue(os.path.exists(self.model))

    @unittest.skipUnless(os.environ.get('RULZ_ML_DRVFS_DIR'),
                         'set RULZ_ML_DRVFS_DIR to an empty /mnt/<x> test folder')
    def test_drvfs_rename_noreplace_and_hold(self):
        """On WSL's drvfs renameat2(RENAME_NOREPLACE) answers EINVAL for a new name (the link fallback runs) and
        EEXIST for an existing one (never a fallback)."""
        top = os.path.join(os.environ['RULZ_ML_DRVFS_DIR'], 'rulz-ml-test-' + os.urandom(4).hex())
        d = os.path.join(top, 'models')
        os.makedirs(d)
        try:
            a = self.write(os.path.join(d, 'a.safetensors'), b'a')
            b = self.write(os.path.join(d, 'b.safetensors'), b'b')
            with self.assertRaises(FileExistsError):
                fsops.rename_noreplace(a, b)
            fsops.rename_noreplace(a, os.path.join(d, 'c.safetensors'))
            self.assertEqual(sorted(os.listdir(d)), ['b.safetensors', 'c.safetensors'])
            hold = os.path.join(top, 'holding')
            res, _ = self.agent(dict(op='hold', path=b, holding=hold, root_id='r', reason='delete', roots=[d],
                                     **self.expect(b)))
            self.assertEqual(res['type'], 'result', res)
            res, _ = self.agent(dict(op='restore', holding=hold, id=res['id'], roots=[d]))
            self.assertEqual(res['type'], 'result', res)
            self.assertTrue(os.path.exists(b))
        finally:
            for name in ('a.safetensors', 'b.safetensors', 'c.safetensors'):
                p = os.path.join(d, name)
                if os.path.lexists(p):
                    os.unlink(p)
            if os.path.isdir(os.path.join(top, 'holding')):
                os.rmdir(os.path.join(top, 'holding'))
            os.rmdir(d)
            os.rmdir(top)

    def test_agent_malformed_argument(self):
        proc = subprocess.run([sys.executable, '-B', AGENT, 'fileop', 'not json'], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)


if __name__ == '__main__':
    unittest.main()
