# PyInstaller spec: one portable folder with two exes from one analysis.
#
#   RulZ Pose and Body Match.exe   windowed, opens the window
#   posematch.exe                  console: engine worker, setup-models, self-check, command line
#
# Run it through build.ps1 (which sets --distpath and --workpath under build\). The folder
# `models\`, the license files, README.md, LICENSE, LOGO-NOTICE.md and THIRD_PARTY_NOTICES.md are
# added next to the exes after the build. See posematch\frozen.py for what each exe does.
import shutil
import sys
from importlib.metadata import distributions, distribution
from pathlib import Path

root = Path(SPECPATH).parent
APP = 'RulZ Pose and Body Match'
build_dir = root / 'build'
build_dir.mkdir(exist_ok=True)

# The icon, made from the app's mark at build time (nothing binary is committed).
icon_path = build_dir / 'mark.ico'
from PIL import Image
with Image.open(root / 'posematch' / 'ui' / 'assets' / 'mark.png') as im:
    im = im.convert('RGBA')
    side = max(im.size)
    square = Image.new('RGBA', (side, side), (0, 0, 0, 0))
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    square.save(icon_path, format='ICO',
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])

datas = [
    (str(root / 'posematch' / 'ui' / 'assets'), 'posematch/ui/assets'),
    (str(root / 'posematch' / 'ui' / 'design'), 'posematch/ui/design'),
]

# The Windows HEIF wheel keeps its codec DLLs at site-packages root, next to the .pyd.
heif_dist = distribution('pillow-heif')
binaries = [(str(heif_dist.locate_file(f)), '.') for f in heif_dist.files or []
            if str(f).lower().endswith('.dll')]

# torchvision's compiled operators, which the NLF model needs. torchvision 0.29 renamed them from _C to
# _C_stable, a name that PyInstaller's own hook does not know, so the files are taken from the package.
vision_dist = distribution('torchvision')
binaries += [(str(vision_dist.locate_file(f)), 'torchvision') for f in vision_dist.files or []
             if f.parent.name == 'torchvision' and f.name.startswith('_C') and f.suffix in ('.pyd', '.so')]

excludes = [
    'tkinter', 'pytest', 'IPython', '_pytest', 'matplotlib', 'pandas', 'scipy', 'sklearn',
    'transformers', 'gradio', 'ultralytics', 'tensorboard', 'notebook', 'jupyter', 'sphinx',
    'numba', 'llvmlite', 'playwright', 'nicegui', 'fastapi', 'uvicorn', 'aiohttp',
    'pyarrow', 'av', 'cryptography', 'paramiko', 'nacl', 'bcrypt', 'lxml', 'lmdb', 'invoke',
    'bs4', 'pydantic', 'pydantic_core', 'torchaudio', 'sentencepiece', 'safetensors',
    'multidict', 'yarl', 'propcache',
    'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineQuick',
    'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets', 'PySide6.QtQuick3D',
    'PySide6.Qt3DCore', 'PySide6.Qt3DRender', 'PySide6.Qt3DInput', 'PySide6.Qt3DLogic',
    'PySide6.Qt3DAnimation', 'PySide6.Qt3DExtras', 'PySide6.QtPdf', 'PySide6.QtPdfWidgets',
    'PySide6.QtCharts', 'PySide6.QtDataVisualization', 'PySide6.QtMultimedia',
    'PySide6.QtMultimediaWidgets', 'PySide6.QtSql', 'PySide6.QtTest', 'PySide6.QtDesigner',
    'PySide6.QtHelp', 'PySide6.QtBluetooth', 'PySide6.QtNfc', 'PySide6.QtSensors',
    'PySide6.QtSerialPort', 'PySide6.QtSerialBus', 'PySide6.QtWebSockets', 'PySide6.QtWebChannel',
    'PySide6.QtPositioning', 'PySide6.QtLocation', 'PySide6.QtRemoteObjects',
    'PySide6.QtScxml', 'PySide6.QtStateMachine', 'PySide6.QtTextToSpeech', 'PySide6.QtSpatialAudio',
    'PySide6.QtGraphs', 'PySide6.QtGraphsWidgets', 'PySide6.QtHttpServer', 'PySide6.QtOpenGL',
    'PySide6.QtOpenGLWidgets',
]

a = Analysis(
    [str(root / 'packaging' / 'entry.py')],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=['pillow_heif'],
    excludes=excludes,
)
# Keep the folder independent of the build machine: drop anything that was found in a
# "Program Files\Git" folder on PATH (for example libcrypto/libssl from Git for Windows), and
# the Qt OpenSSL TLS plugin that needs them. The app never uses QtNetwork; the schannel and
# cert-only TLS backends stay (they use Windows' own libraries).
def _drop(entry):
    dest, src = str(entry[0]), str(entry[1])
    src_norm = src.replace('/', '\\').lower()
    if '\\program files\\git\\' in src_norm or src_norm.endswith('\\plugins\\tls\\qopensslbackend.dll') \
            or dest.replace('/', '\\').lower().endswith('plugins\\tls\\qopensslbackend.dll'):
        print(f'SPEC: dropped {dest} from {src}')
        return True
    return False

a.binaries = type(a.binaries)([e for e in a.binaries if not _drop(e)])
a.datas = type(a.datas)([e for e in a.datas if not _drop(e)])

pyz = PYZ(a.pure)

window_exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name=APP,
    console=False, debug=False, strip=False, upx=False, icon=str(icon_path),
)
console_exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name='posematch',
    console=True, debug=False, strip=False, upx=False, icon=str(icon_path),
)
coll = COLLECT(
    window_exe, console_exe, a.binaries, a.datas,
    strip=False, upx=False, name=APP,
)

# ---- after the build: license files, README, notices (outside _internal) ----
out = Path(DISTPATH) / APP

# Which installed distributions did the build bundle? Those that own a bundled file.
import os
def _norm(p):
    return os.path.normcase(os.path.abspath(str(p)))

bundled_sources = set()
for entry in list(a.binaries) + list(a.datas):
    bundled_sources.add(_norm(entry[1]))
for entry in a.pure:
    if entry[1]:
        bundled_sources.add(_norm(entry[1]))

lic_count = {}
no_license = []
for dist in distributions():
    name = dist.metadata['Name']
    files = dist.files or []
    owns = False
    for f in files:
        src = Path(dist.locate_file(f))
        if _norm(src) in bundled_sources:
            owns = True
            break
    if not owns:
        continue
    found = 0
    for f in files:
        if any(part.lower().startswith(('license', 'copying', 'notice')) for part in f.parts):
            src = Path(dist.locate_file(f))
            if src.is_file():
                dest = out / 'licenses' / name / Path(*f.parts[:-1]) / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                found += 1
    lic_count[name] = found
    if not found:
        no_license.append(name)

python_license = Path(sys.base_prefix) / 'LICENSE.txt'
if python_license.is_file():
    (out / 'licenses' / 'Python').mkdir(parents=True, exist_ok=True)
    shutil.copy2(python_license, out / 'licenses' / 'Python' / 'LICENSE.txt')

(out / 'licenses' / '_bundled-distributions.txt').write_text(
    ''.join(f'{n}: {c} license file(s)\n' for n, c in sorted(lic_count.items(), key=lambda x: x[0].lower())),
    encoding='utf-8')
print('LICENSES: bundled distributions: ' + ', '.join(sorted(lic_count, key=str.lower)))
print('LICENSES: without any license file: ' + (', '.join(sorted(no_license)) or '(none)'))

for document in ('README.md', 'LICENSE', 'LOGO-NOTICE.md', 'THIRD_PARTY_NOTICES.md'):
    src = root / document
    if src.is_file():
        shutil.copy2(src, out / document)
    else:
        print(f'WARNING: {document} is missing in the repo root; it was not copied.')
shutil.copy2(root / 'packaging' / 'Setup models.cmd', out / 'Setup models.cmd')
(out / 'models').mkdir(exist_ok=True)
