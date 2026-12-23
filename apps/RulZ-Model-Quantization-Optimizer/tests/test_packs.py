import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from mqo import cli, packs
from mqo.remote import install_packs


class PackTests(unittest.TestCase):
    def test_long_key_line_is_fast(self):
        path = self.put('node.py', 'a-' * (512 * 1024))
        start = time.perf_counter()
        self.assertFalse(packs._secret(path, 'node.py'))
        self.assertLess(time.perf_counter() - start, 2)

    def test_dotted_acronym_and_token_names(self):
        for key in ('openai.api_key', 'self.api_key', 'self.token', 'db.password', 'HFToken', 'APIKey', 'token', 'hf_token', 'auth_token', 'access_token', 'github_token'):
            with self.subTest(key=key):
                self.assertTrue(packs._secret_key(key))
        for key in ('key', 'pad_token', 'bos_token', 'eos_token', 'unk_token', 'image_token', 'cancel_token', 'start_token', 'max_tokens'):
            with self.subTest(key=key):
                self.assertFalse(packs._secret_key(key))

    def test_extended_literal_forms(self):
        value = 'AbCdEf1234567890xyz'
        lines = [f'api_key = {prefix}"{value}"' for prefix in ('r', 'B', 'u', 'f', 'rb', 'BR')]
        lines += [f'api_key: {annotation} = "{value}"' for annotation in ('str | None', 'Optional[str]')]
        lines += [f'{call}("API_KEY", "{value}")' for call in ('os.environ.get', 'os.getenv', 'environ.setdefault')]
        lines += [f'os.environ["API_KEY"] = "{value}"', f'"Authorization": "Bearer {value}"']
        for line in lines:
            with self.subTest():
                path = self.put('node.py', line)
                self.assertTrue(packs._secret(path, 'node.py'))
        for line in (f'API_KEY: {value}', f'Authorization: Bearer {value}'):
            path = self.put('notes.txt', line)
            self.assertTrue(packs._secret(path, 'notes.txt'))
        # an empty default (real ComfyUI-RulZnodes code) is no secret and must not crash the scan
        for line in ('key = os.environ.get("ANTHROPIC_API_KEY", "")', 'os.environ["HF_TOKEN"] = ""',
                     'x = os.getenv("OPENAI_API_KEY", "") or os.getenv("OTHER_KEY", "")'):
            with self.subTest(line=line):
                path = self.put('node.py', line)
                self.assertFalse(packs._secret(path, 'node.py'))

    def test_tokenize_alignment_and_partial_masks(self):
        value = 'AbCdEf1234567890xyz'
        for line in (f'x = 1\f\napi_key = "{value}"',
                     f'api_key = "{value}"; x = """doc\nbody\nend"""',
                     f'x = """doc\nbody\nend"""; api_key = "{value}"',
                     f'x = """doc\nbody\nend"""\napi_key = "{value}"\n(',
                     f'x = f"""doc\nbody\nend"""; api_key = "{value}"'):
            with self.subTest():
                path = self.put('node.py', line)
                self.assertTrue(packs._secret(path, 'node.py'))
        for line in (f'x = f"api_key = {value}"', f'x = f"""\napi_key = \'{value}\'\n"""'):
            path = self.put('node.py', line)
            self.assertFalse(packs._secret(path, 'node.py'))

    def test_placeholders_and_config_comments(self):
        for value in ('prefixYourSuffix123', 'abcdXXXXefgh1234', 'somethingHere1234', 'placeholder12345', 'example12345', 'changeme12345', 'dummy12345', 'fake123456', 'redacted12345', '<credential>', '{{credential}}', '${credential}', '$credential', 'abc...def1234', 'hf_XXXXXXXXXXXXXX', 'sk-************'):
            with self.subTest():
                self.assertFalse(packs._secret_value(value))
        for suffix in ('.yaml', '.yml', '.toml', '.ini', '.cfg', '.conf', '.env', '.txt'):
            path = self.put('config' + suffix, '# api_key: AbCdEf1234567890\n ; token=AbCdEf1234567890')
            self.assertFalse(packs._secret(path, path.name))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / 'pack'
        self.pack.mkdir()

    def put(self, name, data='ok'):
        p = self.pack / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding='utf-8')
        return p

    def git(self, *args, cwd=None):
        subprocess.run(['git', '-C', str(cwd or self.pack), *args], check=True, capture_output=True)

    def test_git_only_tracked_and_archive(self):
        self.git('init')
        self.put('a.py')
        self.put('untracked.py')
        self.put('__pycache__/a.pyc')
        self.git('add', 'a.py', '-f', '__pycache__/a.pyc')
        method, files, problem = packs.pack_files(self.pack)
        self.assertEqual((method, files, problem), ('git', ['a.py'], None))
        archive = self.root / 'a.tar.gz'
        packs.make_archive(self.pack, method, files, archive)
        with tarfile.open(archive) as tar:
            self.assertEqual(tar.getnames(), ['a.py'])
            self.assertTrue(tar.getmembers()[0].isfile())

    def test_tracking_nested_in_parent_repo_and_invalid(self):
        self.git('init', cwd=self.root)
        self.put('a.py')
        self.put('.tracking', '# comment\n\na.py\nmissing\n.git/config\n__pycache__/x\na.pyc\n')
        self.assertEqual(packs.pack_files(self.pack), ('tracking', ['a.py'], None))
        self.put('.tracking', '../outside\n')
        self.assertIn('unsafe', packs.pack_files(self.pack)[2])

    def test_single_missing_and_no_list(self):
        self.assertIn('no file list', packs.pack_files(self.pack)[2])
        f = self.root / 'one.py'
        f.write_text('x', encoding='utf-8')
        self.assertEqual(packs.pack_files(f), ('file', ['one.py'], None))
        archive = self.root / 'one.tar.gz'
        packs.make_archive(f, 'file', ['one.py'], archive)
        with tarfile.open(archive) as tar:
            self.assertEqual(tar.getnames(), ['one.py'])

    def test_outside_symlink_skipped(self):
        outside = self.root / 'outside'
        outside.write_text('x', encoding='utf-8')
        try:
            (self.pack / 'link').symlink_to(outside)
        except OSError:
            self.skipTest('symlinks unavailable')
        self.put('.tracking', 'link\n')
        self.assertEqual(packs.pack_files(self.pack)[1], [])

    def test_secret_detection_and_placeholders(self):
        self.put('.tracking', 'config.json\n')
        self.put('config.json', '{"openai_api_key": "sensitive-value"}')
        problem = packs.pack_files(self.pack)[2]
        self.assertIn('config.json', problem)
        self.assertNotIn('sensitive-value', problem)
        self.put('config.json', 'token: "your-token"\npassword: null\n')
        self.assertIsNone(packs.pack_files(self.pack)[2])
        self.put('.tracking', 'config.example.json\n')
        self.put('config.example.json', '{"token": "real-value"}')
        self.assertIn('config.example.json', packs.pack_files(self.pack)[2])
        self.put('.tracking', '.env\n')
        self.put('.env', '')
        self.assertIn('.env', packs.pack_files(self.pack)[2])

    def test_code_and_text_secret_literals(self):
        for name, content in (('node.py', 'HF_TOKEN = "hf_AbCdEf1234567890xyz"'),
                              ('notes.txt', 'export OPENAI_API_KEY=sk-AbCd1234567890EfGh'),
                              ('node.py', "hf_token: str = 'hf_AbCdEf1234567890xyz'"),
                              ('node.py', 'call(hf_token="hf_AbCdEf1234567890xyz")')):
            with self.subTest(name=name, content=content):
                self.put('.tracking', name + '\n')
                self.put(name, content)
                self.assertIn(name, packs.pack_files(self.pack)[2] or '')

    def test_code_text_nonsecrets_and_binary(self):
        lines = ('token = tokenizer(text)', 'api_key = os.environ["OPENAI_API_KEY"]',
                 'self.secret_key = secret_key', 'password = ""', 'api_key = "your-api-key-here"',
                 '"key": "positive_prompt"', 'hf_token = "models/llm/tokenizer.json"',
                 'TOKEN_PATH = "/home/x/token.txt"', 'hf_token = "positive_prompt_text_input"',
                 '"""\napi_key = "hf_AbCdEf1234567890xyz"\n"""',
                 "'''api_key = \"hf_AbCdEf1234567890xyz\"'''", '# hf_token = "hf_AbCdEf1234567890xyz"')
        self.put('.tracking', 'node.py\n')
        for line in lines:
            with self.subTest(line=line):
                self.put('node.py', line)
                self.assertIsNone(packs.pack_files(self.pack)[2])
        (self.pack / 'node.py').write_bytes(b'\0HF_TOKEN = "hf_AbCdEf1234567890xyz"')
        self.assertIsNone(packs.pack_files(self.pack)[2])
        self.put('.tracking', 'config.json\n')
        self.put('config.json', '{"hf_token": "models/vae/foo.safetensors"}')
        self.assertIsNone(packs.pack_files(self.pack)[2])

    def test_modified_git_files_and_errors(self):
        self.git('init')
        self.git('config', 'user.name', 'Test')
        self.git('config', 'user.email', 'test@example.invalid')
        self.put('a.py', 'original')
        self.put('b.py', 'original')
        self.git('add', 'a.py', 'b.py')
        self.git('commit', '-m', 'initial')
        method, files, _ = packs.pack_files(self.pack)
        self.assertEqual(packs.modified_files(self.pack, method, files), [])
        self.put('a.py', 'changed')
        self.put('untracked.py', 'changed')
        self.assertEqual(packs.modified_files(self.pack, method, files), ['a.py'])
        self.assertEqual(packs.modified_files(self.pack, method, ['b.py']), [])
        self.assertEqual(packs.modified_files(self.pack, 'tracking', files), [])
        custom = self.root / 'custom_nodes'
        custom.mkdir()
        self.pack.rename(custom / 'pack')
        mapping = {'N': type('N', (), {'RELATIVE_PYTHON_MODULE': 'custom_nodes.pack'})}
        result = packs.discover(self.root, {'1': {'class_type': 'N', 'inputs': {}}}, mapping)
        self.assertEqual(result['packs'][0]['modified'], ['a.py'])
        with patch('mqo.packs.subprocess.run', side_effect=OSError):
            self.assertEqual(packs.modified_files(custom / 'pack', method, files), [])

    def test_settings_that_mention_tokens_are_not_secrets(self):
        # was-node-suite's example workflows: max_tokens 512, token_limit 77, extra_tokens true, ...
        self.put('.tracking', 'wf.json\n')
        self.put('wf.json', '{"max_tokens": 512,\n "token_limit": 77,\n "extra_tokens": true,\n "min_tokens": 12288,\n'
                            ' "token_slice": false,\n "tokenizer": "some/long/model/path",\n "vae_key": "abcdefghijkl"}\n')
        self.assertIsNone(packs.pack_files(self.pack)[2])
        # a node widget named just "key" (was-node-suite's image_minimax_h3_image_t2i.json), nested in a workflow
        self.put('wf.json', json.dumps({'nodes': [{'widgets_values_named': {'key': 'positive_prompt'}}]}))
        self.assertIsNone(packs.pack_files(self.pack)[2])
        for line in ('"hf_token": "hf_abcdefghijkl"', 'HF_TOKEN=hf_abcdefghijkl', 'apiKey: abcdefghijkl',
                     'client_secret: "abcdefghijkl"', 'password = abcdefghijkl'):
            with self.subTest(line=line):
                self.put('wf.json', line + '\n')
                self.assertIn('wf.json', packs.pack_files(self.pack)[2] or '')
        for line in ('hf_token: short', 'auth_token: 123456789', 'api_key: replace-me-please'):
            with self.subTest(line=line):
                self.put('wf.json', line + '\n')
                self.assertIsNone(packs.pack_files(self.pack)[2])

    def test_cap(self):
        self.put('.tracking', 'a\n')
        self.put('a', 'abcd')
        with patch.object(packs, 'LIMIT', 3):
            self.assertIn('over the 400 MB', packs.pack_files(self.pack)[2])

    def test_secret_json_bom_non_utf8_and_line_pairs(self):
        self.put('.tracking', 'config.json\n')
        for data in (b'{"ok": 1, "nested": [{"private_key": "abcdefghijk"}]}',
                     b'\xef\xbb\xbf{"ok": 1, "passwd": "abcdefghijk"}',
                     b'# latin-1: \xe9\nexport HF_TOKEN=abcdefghijk\n',
                     b'ordinary: yes, private_key: abcdefghijk\n'):
            with self.subTest(data=data):
                (self.pack / 'config.json').write_bytes(data)
                self.assertIn('possible secret', packs.pack_files(self.pack)[2] or '')

    def test_git_missing_uses_tracking_and_clean_environment(self):
        self.put('.tracking', 'a.py\n')
        self.put('a.py')
        with patch.dict(os.environ, {'GIT_DIR': 'bad', 'GIT_WORK_TREE': 'bad', 'GIT_INDEX_FILE': 'bad',
                                     'GIT_CEILING_DIRECTORIES': 'bad'}), patch('mqo.packs.subprocess.run', side_effect=FileNotFoundError) as run:
            self.assertEqual(packs.pack_files(self.pack), ('tracking', ['a.py'], None))
            self.assertTrue(all(k not in run.call_args.kwargs['env'] for k in
                                ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_CEILING_DIRECTORIES')))
            self.assertEqual(run.call_args.kwargs['encoding'], 'utf-8')

    def test_dotted_and_symlinked_single_file_discovery(self):
        custom = self.root / 'custom_nodes'
        custom.mkdir()
        target = custom / 'target.py'
        target.write_text('pass', encoding='utf-8')
        link = custom / 'Foo.v2.py'
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest('symlinks unavailable')
        mapping = {'N': type('N', (), {'RELATIVE_PYTHON_MODULE': 'custom_nodes.Foo.v2'})}
        result = packs.discover(self.root, {'1': {'class_type': 'N', 'inputs': {}}}, mapping)
        self.assertEqual((result['packs'][0]['name'], result['packs'][0]['files']), ('Foo.v2', 1))
        method, files, _ = packs.pack_files(link)
        archive = self.root / 'pack.tar.gz'
        packs.make_archive(link, method, files, archive)
        with tarfile.open(archive) as tar:
            self.assertEqual(tar.getnames(), ['Foo.v2.py'])

    def test_archive_rejects_changed_outside_symlink(self):
        outside = self.root / 'outside.py'
        outside.write_text('pass', encoding='utf-8')
        try:
            (self.pack / 'node.py').symlink_to(outside)
        except OSError:
            self.skipTest('symlinks unavailable')
        with self.assertRaises(ValueError):
            packs.make_archive(self.pack, 'tracking', ['node.py'], self.root / 'out.tar.gz')

    def test_cli_redirects_file_descriptor_stdout(self):
        workflow = self.root / 'workflow.json'
        workflow.write_text('{}', encoding='utf-8')
        output = self.root / 'stdout'
        with output.open('w+b') as capture:
            saved = os.dup(1)
            try:
                sys.stdout.flush()
                os.dup2(capture.fileno(), 1)
                with patch('mqo.comfy_env.setup', side_effect=lambda *a, **k: os.write(1, b'noise\n')), patch.dict(sys.modules, {'nodes': types.SimpleNamespace(NODE_CLASS_MAPPINGS={})}):
                    cli.main(['node-packs', '--comfy-root', str(self.root), '--workflow', str(workflow)])
                sys.stdout.flush()
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            capture.seek(0)
            self.assertEqual(json.loads(capture.read())['kind'], 'node-packs')

    def test_entry_point_keeps_late_prints_off_stdout(self):
        # ComfyUI-Manager logs from a background thread while the interpreter shuts down; the node-packs JSON must
        # stay the last thing on stdout, so the entry point sends anything after the command to stderr.
        workflow = self.root / 'workflow.json'
        workflow.write_text('{}', encoding='utf-8')
        code = ('import atexit, runpy, sys, types\n'
                'import mqo.comfy_env\n'
                "mqo.comfy_env.setup = lambda *a, **k: print('loading')\n"
                "sys.modules['nodes'] = types.SimpleNamespace(NODE_CLASS_MAPPINGS={})\n"
                "atexit.register(lambda: print('late output'))\n"
                "sys.argv = ['mqo', 'node-packs', '--comfy-root', sys.argv[1], '--workflow', sys.argv[2]]\n"
                "runpy.run_module('mqo', run_name='__main__')\n")
        repo = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, '-c', code, str(self.root), str(workflow)], cwd=repo,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)['kind'], 'node-packs')
        self.assertIn('late output', done.stderr)
        self.assertIn('loading', done.stderr)

    def test_installer_rejects_names_and_single_file_members(self):
        root = self.root / 'custom_nodes'
        root.mkdir()
        archive = self.root / 'pack.tar.gz'
        job = self.root / 'job.json'
        for name, members in (('../bad', ['bad.py']), ('.', ['x.py']), ('pack', ['other.py']),
                              ('pack', ['dir/pack.py']), ('pack', ['pack.py', 'extra.py']), ('pack', [])):
            with self.subTest(name=name, members=members):
                with tarfile.open(archive, 'w:gz') as tar:
                    for member in members:
                        data = b'pass'
                        info = tarfile.TarInfo(member)
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                job.write_text(json.dumps({'custom_node_packs': [{'name': name, 'single_file': True, 'archive': str(archive)}]}), encoding='utf-8')
                with patch.object(install_packs, 'open', side_effect=lambda *a, **k: open(job, *a[1:], **k), create=True), patch.object(install_packs, 'ROOT', root):
                    with self.assertRaises(ValueError):
                        install_packs.main()

    def test_discovery_and_cli(self):
        custom = self.root / 'custom_nodes' / 'pack'
        custom.parent.mkdir()
        self.pack.rename(custom)
        (custom / '.tracking').write_text('a.py\n', encoding='utf-8')
        (custom / 'a.py').write_text('x', encoding='utf-8')
        mapping = {'Custom': type('Custom', (), {'RELATIVE_PYTHON_MODULE': 'custom_nodes.pack'}),
                   'Built': type('Built', (), {})}
        workflow = {'1': {'class_type': 'Custom', 'inputs': {}}, '2': {'class_type': 'Built', 'inputs': {}},
                    '3': {'class_type': 'Missing', 'inputs': {}}}
        result = packs.discover(self.root, workflow, mapping)
        self.assertEqual(result['packs'][0]['modified'], [])
        self.assertEqual((result['builtin'], result['missing'], result['packs'][0]['classes']), (1, ['Missing'], ['Custom']))
        path = self.root / 'workflow.json'
        path.write_text(json.dumps(workflow), encoding='utf-8')
        out, err = io.StringIO(), io.StringIO()
        with patch('mqo.comfy_env.setup', side_effect=lambda *a, **k: print('loading')), patch.dict(sys.modules, {'nodes': types.SimpleNamespace(NODE_CLASS_MAPPINGS=mapping)}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(['node-packs', '--comfy-root', str(self.root), '--workflow', str(path), '--check'])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out.getvalue()), result)
        self.assertIn('missing node types: Missing', err.getvalue())
        del workflow['3']
        path.write_text(json.dumps(workflow), encoding='utf-8')
        out = io.StringIO()
        with patch('mqo.comfy_env.setup'), patch.dict(sys.modules, {'nodes': types.SimpleNamespace(NODE_CLASS_MAPPINGS=mapping)}), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(['node-packs', '--comfy-root', str(self.root), '--workflow', str(path), '--check']), 0)
        self.assertEqual(json.loads(out.getvalue())['missing'], [])
        # an installed copy without a file list (as on the rental) still passes --check: it only needs the classes
        (custom / '.tracking').unlink()
        out = io.StringIO()
        with patch('mqo.comfy_env.setup'), patch.dict(sys.modules, {'nodes': types.SimpleNamespace(NODE_CLASS_MAPPINGS=mapping)}), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(['node-packs', '--comfy-root', str(self.root), '--workflow', str(path), '--check']), 0)
        self.assertIn('no file list', json.loads(out.getvalue())['packs'][0]['problem'])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['node-packs', '--comfy-root', str(self.root), '--workflow', str(path) + 'bad']), 2)


if __name__ == '__main__':
    unittest.main()
