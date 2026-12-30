"""Install the runner's allowlisted pack archives on the machine the job runs on.

Without arguments: into the folders of a rental (bootstrap.sh). A run on the user's own instance names its own folders:
``python -m mqo.remote.install_packs <custom_nodes folder> <python> <constraints file>``.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = pathlib.Path('/root/ComfyUI/custom_nodes')
PYTHON = '/root/mqo-venv/bin/python'
CONSTRAINTS = '/root/mqo-work/constraints.txt'


def main(root=None, python=None, constraints=None):
    given = [value is not None for value in (root, python, constraints)]
    if any(given) and not all(given):
        raise ValueError('the folder, the python and the constraints file go together')
    if not any(given) and os.environ.get('MQO_OWN_RUN'):  # never the default folders on an instance of the user
        raise ValueError('a run on your own instance must name its folders')
    root, python, constraints = pathlib.Path(root or ROOT), python or PYTHON, constraints or CONSTRAINTS
    with open('job.json', encoding='utf-8') as job_file:
        entries = json.load(job_file).get('custom_node_packs', [])
    for pack in entries:
        name = pack['name']
        if not isinstance(name, str) or name in ('.', '..') or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise ValueError('unsafe pack name')
        dest = root if pack['single_file'] else root / pack['name']
        if not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError('unsafe pack destination')
        dest.mkdir(parents=True, exist_ok=True)
        members = []
        with tarfile.open(pack['archive'], 'r:gz') as tar:
            if pack['single_file']:
                entries = tar.getmembers()
                if (len(entries) != 1 or len(pathlib.PurePosixPath(entries[0].name).parts) != 1
                        or entries[0].name != name + '.py' or not entries[0].isfile()):
                    raise ValueError('invalid single-file pack archive')
            for member in tar:
                p = pathlib.PurePosixPath(member.name)
                if p.is_absolute() or '..' in p.parts or not member.isfile():
                    raise ValueError('unsafe pack archive member')
                target = dest.joinpath(*p.parts)
                if not target.resolve().is_relative_to(dest.resolve()):
                    raise ValueError('unsafe pack archive path')
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as out:
                    shutil.copyfileobj(src, out)
                members.append(member.name)
        if not pack['single_file']:
            (dest / '.tracking').write_text(''.join(name + '\n' for name in members if name != '.tracking'), encoding='utf-8')
        req = dest / 'requirements.txt'
        if not pack['single_file'] and req.is_file():
            if subprocess.call([python, '-m', 'pip', 'install', '-c', constraints, '-r', str(req)]):
                print('warning: requirements of %s failed to install' % pack['name'], flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
