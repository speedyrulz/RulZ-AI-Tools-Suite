// The scripts that set a rental up. Every function here is pure: it returns bash text that the caller sends over ssh on
// stdin (`bash -s`), so no value ever sits on a command line. Each script writes its worker to a file, starts the worker
// detached and returns at once; the worker keeps going when the ssh connection drops and picks up where it stopped when
// the script is sent again. What was learned in gate E1 (the hand-run p2.sh and p5.sh) is kept: the same install order,
// 4 downloads at a time, OMP_NUM_THREADS from the container's CPU quota, ComfyUI on 127.0.0.1 only.
//
// Layout on the rental (root is /workspace/rulz-studio, or /root/rulz-studio without /workspace; RZ_ROOT overrides it
// for tests):
//   venv/ ComfyUI/ uv/ models/<folder>/<name>      what gets installed
//   state/step/<name>.ok|.failed|.running           one marker per install step; .ok holds the step's key
//   state/dl/<id>.ok|.failed                         one marker per model file
//   lock/<name>/                                     one lock per worker (pid + beat); a dead holder's lock is taken over
//   secret/<id>.curl                                 mode 600, holds a file's link, deleted when the file is finished
//   busy                                             touched every minute while an install or download runs
//   log/ bin/ tmp/ install/
// Test hooks (all optional): RZ_ROOT, RZ_BEAT_SECS (60), RZ_RESTART_MAX (5), RZ_RESTART_WINDOW (600),
// RZ_RESTART_DELAY (3), RZ_CPU_MAX (/sys/fs/cgroup/cpu.max).
import { createHash } from 'node:crypto'
import { MANIFEST_FOLDERS, checkPins, type ManifestPins } from './manifest'

export const COMFY_PORT = 8188
export const ROOT_WORKSPACE = '/workspace/rulz-studio'
export const ROOT_HOME = '/root/rulz-studio'
/** How many files download at once. */
export const DOWNLOAD_PARALLEL = 4

export class SetupScriptError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'SetupScriptError'
  }
}

/** Bash source written as a template: `@{` stands for a bash `${` (a JavaScript template would read that itself), and
 *  backslashes stay as typed. The text must not contain backticks. */
const bash = (strings: TemplateStringsArray): string => strings.raw.join('').replaceAll('@{', '${')

/** Single-quotes a value for bash. */
export function shq(value: string): string {
  if (value.includes('\0')) throw new SetupScriptError('A value for a script contained a NUL character.')
  return `'${value.replaceAll("'", `'\\''`)}'`
}

const sha = (text: string): string => createHash('sha256').update(text).digest('hex')

/** A here-document tag that does not occur in the text it wraps. */
function tagFor(content: string): string {
  let tag = `RZ_EOF_${sha(content).slice(0, 10)}`
  while (content.includes(tag)) tag += 'X'
  return tag
}

/** `rz_put <file> <<'TAG'` ... `TAG`, ending with a newline. The file appears in one step (a running worker keeps the
 *  copy it has open). */
function hereDoc(fn: string, file: string, content: string): string {
  const tag = tagFor(content)
  const body = content.endsWith('\n') ? content : `${content}\n`
  return `${fn} ${file} <<'${tag}'\n${body}${tag}\n`
}

// ---------------------------------------------------------------------------------------------------------------------
// Shared bash helpers, put at the top of every script and every worker.
// ---------------------------------------------------------------------------------------------------------------------

const PRELUDE = bash`
# --- RulZ Studio rental helpers
RZ_BEAT=@{RZ_BEAT_SECS:-60}
if [ -n "@{RZ_ROOT:-}" ]; then R="$RZ_ROOT"
elif [ -d /workspace ] && [ -w /workspace ]; then R=@WORKSPACE@
else R=@HOME@; fi
mkdir -p "$R/state/step" "$R/state/dl" "$R/lock" "$R/log" "$R/bin" "$R/tmp" "$R/install" "$R/models" "$R/secret" || { echo "RZ_ERROR The folder $R cannot be created."; exit 1; }
chmod 700 "$R/secret" 2>/dev/null
# (Counted in bash itself: a Windows test machine pays dearly for every process, and so does a busy rental.)
rz_read(){ local _l=""; [ -r "$2" ] && IFS= read -r _l < "$2"; printf -v "$1" '%s' "$_l"; }
rz_mtime(){ stat -c %Y "$1" 2>/dev/null || echo 0; }
rz_say(){ printf '%(%H:%M:%S)T %s\n' -1 "$*"; }
# One plain line for the status report: no tabs, at most 300 characters. The result is in RZ_L.
rz_oneline(){ RZ_L=@{1//$'\t'/ }; RZ_L=@{RZ_L//$'\r'/ }; RZ_L=@{RZ_L:0:300}; }
# A file appears in one step, so a reader never sees half of it and a running script keeps the copy it has open.
rz_put(){ local t="$1.new.$BASHPID"; cat > "$t" && mv -f "$t" "$1"; }
rz_set(){ local t="$1.new.$BASHPID"; printf '%s\n' "$2" > "$t" && mv -f "$t" "$1"; }
# Files that hold a link: readable by this user only.
rz_secret(){ ( umask 077; rz_put "$1" ); }
# Locks: a folder with the holder's number and a beat file. A lock is live while its holder runs and keeps the beat fresh.
rz_lock_write(){ rz_set "$1/pid" "$BASHPID"; touch "$1/beat"; }
rz_lock_live(){
  local d="$R/lock/$1" p b
  [ -d "$d" ] || return 1
  rz_read p "$d/pid"
  if [ -z "$p" ]; then [ $(( EPOCHSECONDS - $(rz_mtime "$d") )) -lt 10 ]; return; fi
  kill -0 "$p" 2>/dev/null || return 1
  [ $(( EPOCHSECONDS - $(rz_mtime "$d/beat") )) -lt $(( RZ_BEAT * 3 )) ]
}
rz_lock_take(){
  local d="$R/lock/$1" g="$R/lock/.guard" i
  if mkdir "$d" 2>/dev/null; then rz_lock_write "$d"; return 0; fi
  rz_lock_live "$1" && return 1
  # the holder is gone: one process at a time clears its lock, and looks again once it has the right to
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    if mkdir "$g" 2>/dev/null; then
      if rz_lock_live "$1"; then rmdir "$g"; return 1; fi
      rm -rf "$d"
      if mkdir "$d" 2>/dev/null; then rz_lock_write "$d"; rmdir "$g"; return 0; fi
      rmdir "$g"; return 1
    fi
    [ $(( EPOCHSECONDS - $(rz_mtime "$g") )) -gt 30 ] && rm -rf "$g"
    sleep 0.2
  done
  return 1
}
rz_lock_free(){ local p; rz_read p "$R/lock/$1/pid"; [ "$p" = "$BASHPID" ] && rm -rf "$R/lock/$1"; return 0; }
# Touches busy (the watchdog reads it) and the given locks' beats (names may hold a *) until the calling process ends.
rz_beat_start(){
  local me=$BASHPID
  ( while kill -0 "$me" 2>/dev/null; do
      [ -n "@{RZ_NO_BUSY:-}" ] || touch "$R/busy"
      for b in "$@"; do for f in "$R"/lock/$b/beat; do [ -e "$f" ] && touch "$f"; done; done
      sleep "$RZ_BEAT"
    done ) >/dev/null 2>&1 &
  RZ_BEAT_PID=$!
  disown "$RZ_BEAT_PID" 2>/dev/null   # a plain wait in the worker must not wait for the heartbeat
}
# A launcher takes the lock first, so a second copy of the same script changes nothing.
rz_begin(){ rz_lock_take "$1" || { echo "RZ_RESULT already-running"; return 1; }; }
# Starts the worker detached, hands the lock to it, and returns once it has taken the lock over.
rz_launch(){
  local name="$1" script="$2" log="$3" pid i
  rm -f "$R/lock/$name/ready"
  if command -v setsid >/dev/null 2>&1; then nohup setsid bash "$script" >>"$log" 2>&1 </dev/null &
  else nohup bash "$script" >>"$log" 2>&1 </dev/null &
  fi
  pid=$!
  rz_set "$R/lock/$name/pid" "$pid"
  for i in $(seq 1 100); do
    # The folder is gone: the worker had little or nothing to do and has ended already. Its markers say how.
    if [ -f "$R/lock/$name/ready" ] || [ ! -d "$R/lock/$name" ]; then echo "RZ_RESULT started"; return 0; fi
    sleep 0.1
  done
  kill "$pid" 2>/dev/null; rm -rf "$R/lock/$name"
  # the links belong to the download; another worker that fails leaves a download that runs alone
  [ "$name" = download ] && rm -f "$R"/secret/*.curl
  echo "RZ_RESULT failed-to-start"; return 1
}
# The worker's first lines: it now holds the lock under its own number.
rz_worker_init(){
  [ -d "$R/lock/$RZ_LOCK" ] || exit 1
  rz_lock_write "$R/lock/$RZ_LOCK"
  touch "$R/lock/$RZ_LOCK/ready"
  rz_beat_start "$@"
}
rz_worker_end(){
  [ -n "@{RZ_BEAT_PID:-}" ] && kill "$RZ_BEAT_PID" 2>/dev/null
  rz_lock_free "$RZ_LOCK"
}
`.replace('@WORKSPACE@', ROOT_WORKSPACE).replace('@HOME@', ROOT_HOME)

// ---------------------------------------------------------------------------------------------------------------------
// Where the root is
// ---------------------------------------------------------------------------------------------------------------------

/** Prints `RZ_ROOT=<path>`: the rental's root folder (so the app can put uploads there). */
export function rootProbeScript(): string {
  return `${PRELUDE}\necho "RZ_ROOT=$R"\n`
}

/** The last RZ_RESULT line a launcher printed: started, already-running, failed-to-start, not-installed, up, not-up... */
export function parseLaunchResult(output: string): { result: string; detail: string } | undefined {
  let found: { result: string; detail: string } | undefined
  for (const line of output.split(/\r?\n/)) {
    const m = /^RZ_RESULT (\S+)(?: (.*))?$/.exec(line.trim())
    if (m) found = { result: m[1], detail: m[2] ?? '' }
  }
  return found
}

// ---------------------------------------------------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------------------------------------------------

export interface InstallStep {
  name: string
  /** Chain key: the marker of a finished step holds it, and it changes when this step's pins or any step before it change. */
  key: string
  label: string
  /** What the user is told when the step fails. */
  failure: string
}

const CONSTRAINT_LINE = /^[A-Za-z0-9._-]+==[A-Za-z0-9._+!-]+$/

function checkConstraints(constraints: string): string {
  const lines = constraints.split(/\r?\n/).filter((l) => l.trim() !== '')
  for (const l of lines) {
    if (!CONSTRAINT_LINE.test(l)) throw new SetupScriptError(`The constraints file has a line that is not name==version: ${l.slice(0, 60)}`)
  }
  return `${lines.join('\n')}\n`
}

/** The install steps, in order, with their keys. The status script uses the same list. */
export function installSteps(pinsIn: ManifestPins, constraints: string): InstallStep[] {
  const pins = checkPins(pinsIn)
  const text = checkConstraints(constraints)
  const raw: { name: string; own: string; label: string; failure: string }[] = [
    { name: 'venv', own: 'python 3.12', label: 'Create the Python environment', failure: 'Could not create the Python environment on the rental.' },
    {
      name: 'comfyui',
      own: `comfyui ${pins.comfyui.repo} ${pins.comfyui.commit}`,
      label: 'Download ComfyUI',
      failure: 'Could not download ComfyUI from GitHub.'
    },
    ...pins.packs.map((p) => ({
      name: `pack-${p.name}`,
      own: `pack ${p.name} ${p.repo} ${p.commit}`,
      label: `Download ${p.name}`,
      failure: `Could not download ${p.name} from GitHub.`
    })),
    {
      name: 'torch',
      own: `torch ${pins.torch.torch} ${pins.torch.torchvision} ${pins.torch.torchaudio} ${pins.torch.indexUrl}`,
      label: 'Install PyTorch',
      failure: 'Could not install PyTorch.'
    },
    {
      name: 'requirements',
      own: `requirements ${sha(text)} ${pins.packs.filter((p) => p.requirements).map((p) => p.name).join(',')}`,
      label: "Install ComfyUI's Python packages",
      failure: "Could not install ComfyUI's Python packages."
    },
    { name: 'check', own: 'check', label: 'Check the graphics card', failure: 'PyTorch cannot see the graphics card on this rental.' }
  ]
  let prev = ''
  return raw.map((s) => {
    prev = sha(`${prev}\n${s.own}`).slice(0, 20)
    return { name: s.name, key: prev, label: s.label, failure: s.failure }
  })
}

const INSTALL_WORKER = bash`
RZ_LOCK=install
PY="$R/venv/bin/python"
ST="$R/state/step"
export UV_LINK_MODE=copy UV_CACHE_DIR="$R/uv" GIT_TERMINAL_PROMPT=0
trap rz_worker_end EXIT
trap 'exit 143' TERM INT HUP
rz_worker_init install
rm -f "$ST"/*.failed
rz_say "install: start"
# What downloads has a time limit: one that hangs would bill on as "installing" for ever. It took 3 minutes when measured.
# One step: skipped when its marker holds the key, otherwise run and marked. A failure stops the install here.
step(){
  local n="$1" k="$2" why="$3"; shift 3
  local cur; rz_read cur "$ST/$n.ok"
  if [ "$cur" = "$k" ]; then rz_say "$n: already done"; return 0; fi
  rm -f "$ST/$n.ok" "$ST/$n.failed"
  rz_set "$ST/$n.running" "$EPOCHSECONDS"
  rz_say "$n: start"
  if "$@"; then
    rz_set "$ST/$n.ok" "$k"; rm -f "$ST/$n.running"; rz_say "$n: done"
  else
    rz_set "$ST/$n.failed" "$why"; rm -f "$ST/$n.running"; rz_say "$n: FAILED"
    exit 1
  fi
}
do_venv(){
  command -v uv >/dev/null 2>&1 || { echo "uv is not installed on this machine"; return 1; }
  rm -rf "$R/venv"
  timeout -k 10 600 uv venv -q --python 3.12 --seed "$R/venv"
}
# A folder is made beside the target and moved in, so a half-finished download is never mistaken for a finished one.
do_clone(){
  local dir="$1" url="https://github.com/$2" c="$3" t="$R/tmp/clone.$BASHPID"
  command -v git >/dev/null 2>&1 || { echo "git is not installed on this machine"; return 1; }
  rm -rf "$t"
  git init -q "$t" || return 1
  timeout -k 10 600 git -C "$t" fetch -q --depth 1 "$url" "$c" || return 1
  git -C "$t" checkout -q FETCH_HEAD || return 1
  mkdir -p "$(dirname "$dir")" && rm -rf "$dir" && mv "$t" "$dir"
}
do_torch(){
  timeout -k 10 1800 uv pip install -q --python "$PY" "torch==$TORCH" "torchvision==$TORCHVISION" "torchaudio==$TORCHAUDIO" --index-url "$TORCH_INDEX"
}
do_requirements(){
  local args=(-r requirements.txt) n
  for n in "@{REQ_PACKS[@]}"; do args+=(-r "custom_nodes/$n/requirements.txt"); done
  cd "$R/ComfyUI" || return 1
  timeout -k 10 1800 uv pip install -q --python "$PY" "@{args[@]}" -c "$R/install/constraints.txt"
}
do_check(){
  "$PY" -c 'import sys, torch; assert torch.__version__.split("+")[0] == sys.argv[1], torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0))' "$TORCH"
}
`

function installWorker(pins: ManifestPins, steps: InstallStep[]): string {
  const byName = new Map(steps.map((s) => [s.name, s]))
  const get = (n: string): InstallStep => {
    const s = byName.get(n)
    if (!s) throw new SetupScriptError(`No install step ${n}.`)
    return s
  }
  const head = [
    `TORCH=${shq(pins.torch.torch)}`,
    `TORCHVISION=${shq(pins.torch.torchvision)}`,
    `TORCHAUDIO=${shq(pins.torch.torchaudio)}`,
    `TORCH_INDEX=${shq(pins.torch.indexUrl)}`,
    `REQ_PACKS=(${pins.packs.filter((p) => p.requirements).map((p) => shq(p.name)).join(' ')})`
  ].join('\n')
  const call = (s: InstallStep, ...fn: string[]): string => `step ${shq(s.name)} ${shq(s.key)} ${shq(s.failure)} ${fn.join(' ')}`
  const calls = [
    call(get('venv'), 'do_venv'),
    call(get('comfyui'), 'do_clone', '"$R/ComfyUI"', shq(pins.comfyui.repo), shq(pins.comfyui.commit)),
    ...pins.packs.map((p) => call(get(`pack-${p.name}`), 'do_clone', `"$R/ComfyUI/custom_nodes/"${shq(p.name)}`, shq(p.repo), shq(p.commit))),
    call(get('torch'), 'do_torch'),
    call(get('requirements'), 'do_requirements'),
    call(get('check'), 'do_check')
  ].join('\n')
  return `${PRELUDE}\n${head}\n${INSTALL_WORKER}\n${calls}\nrz_say "install: finished"\nexit 0\n`
}

/** The script that installs the Python environment, PyTorch, ComfyUI and the packs, step by step. It starts the worker
 *  detached and prints `RZ_RESULT started` (or `already-running` when a copy is already at work). Sending it again after
 *  a stop or a failure resumes: steps with a marker are skipped. */
export function installScript(pinsIn: ManifestPins, constraints: string): string {
  const pins = checkPins(pinsIn)
  const steps = installSteps(pins, constraints)
  return [
    PRELUDE,
    'rz_begin install || exit 0',
    hereDoc('rz_put', '"$R/install/constraints.txt"', checkConstraints(constraints)),
    hereDoc('rz_put', '"$R/bin/install.sh"', installWorker(pins, steps)),
    'rz_launch install "$R/bin/install.sh" "$R/log/install.log"',
    ''
  ].join('\n')
}

// ---------------------------------------------------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------------------------------------------------

export interface DownloadItem {
  folder: string
  /** The name a recipe uses, with its subfolder when it has one. */
  name: string
  /** Where to get it: the manifest's address, or for a gated file a link signed on this PC. */
  url: string
  size: number
  sha256: string
}

/** A file in the status script: no link. */
export type StatusFile = Pick<DownloadItem, 'folder' | 'name' | 'size' | 'sha256'>

const SEGMENT = '[A-Za-z0-9][A-Za-z0-9._+-]*'
const REL_PATH = new RegExp(`^${SEGMENT}(/${SEGMENT})*$`)
/** Letters, digits and URL punctuation: no quotes, backslash, backtick, spaces or angle brackets, so a link can sit in
 *  a curl config line as it is. */
const LINK = /^https:\/\/[A-Za-z0-9.-]+(:[0-9]+)?\/[A-Za-z0-9._~:/?#[\]@!$&()*+,;=%-]*$/

/** The id the rental uses for a file (its marker files are named by it). */
export function fileId(folder: string, name: string): string {
  return sha(`${folder}/${name}`).slice(0, 16)
}

function checkFileLinkHost(url: string, what: string): void {
  let host: string
  try {
    host = new URL(url).hostname
  } catch {
    throw new SetupScriptError(`The download link for ${what} is not valid.`)
  }
  const ok = host === 'huggingface.co' || host.endsWith('.huggingface.co') || host === 'hf.co' || host.endsWith('.hf.co')
  if (!ok) throw new SetupScriptError(`The download link for ${what} must be an https address on Hugging Face.`)
}

function checkStatusFile(f: StatusFile): void {
  const what = `${f.folder}/${f.name}`
  if (!(MANIFEST_FOLDERS as readonly string[]).includes(f.folder)) throw new SetupScriptError(`${what}: the folder is not one the rental holds.`)
  if (!REL_PATH.test(f.name)) throw new SetupScriptError(`${what}: the name must be a relative path with plain characters.`)
  if (!Number.isSafeInteger(f.size) || f.size <= 0) throw new SetupScriptError(`${what}: the size must be a whole number of bytes above 0.`)
  if (!/^[0-9a-f]{64}$/.test(f.sha256)) throw new SetupScriptError(`${what}: the checksum must be 64 hex characters.`)
}

function checkItem(it: DownloadItem): void {
  checkStatusFile(it)
  const what = `${it.folder}/${it.name}`
  if (!LINK.test(it.url)) throw new SetupScriptError(`The download link for ${what} is not a plain https address.`)
  checkFileLinkHost(it.url, what)
}

const listLine = (f: StatusFile): string => [fileId(f.folder, f.name), f.folder, f.name, String(f.size), f.sha256].join('\t')

const DOWNLOAD_WORKER = bash`
RZ_LOCK=download
M="$R/models"
S="$R/state/dl"
DLOG="$R/log/download.log"
trap 'rz_worker_end; rm -f "$R"/secret/*.curl' EXIT
trap 'for j in $(jobs -p); do kill "$j" 2>/dev/null; done; exit 143' TERM INT HUP
rz_worker_init download 'dl-*'
rm -f "$S"/*.failed
rz_say "download: start"
dl_fail(){ rz_set "$S/$1.failed" "$2"; rm -f "$R/secret/$1.curl"; rz_say "$3: FAILED: $2"; rz_lock_free "dl-$1"; }
dl_reason(){
  case "$1" in
    22) echo "The model server refused the download. The link may have expired, or the file needs a licence click." ;;
    23) echo "The file could not be written to the disk. The disk may be full." ;;
    6|7) echo "Could not reach the model server." ;;
    28) echo "The download timed out." ;;
    18|52|55|56|92) echo "The connection dropped too often during the download." ;;
    *) echo "The download stopped with an unexpected error (code $1)." ;;
  esac
}
# A finished file with the right size and a marker holding its size and hash; a file with no marker is hashed first.
dl_have(){
  local id="$1" dest="$2" size="$3" sha="$4" x cur
  [ -f "$dest" ] || return 1
  [ "$(stat -c %s "$dest")" = "$size" ] || return 1
  rz_read cur "$S/$id.ok"
  [ "$cur" = "$size $sha" ] && return 0
  x=$(sha256sum "$dest" | cut -d' ' -f1)
  [ "$x" = "$sha" ] || return 1
  rz_set "$S/$id.ok" "$size $sha"
}
# Stops a curl left behind by a worker that was killed, so two never write the same .part.
dl_orphans(){
  local p c
  for p in /proc/[0-9]*; do
    p=@{p#/proc/}
    [ "$p" = "$BASHPID" ] && continue
    [ -r "/proc/$p/cmdline" ] || continue
    c=$( { tr '\0' ' ' < "/proc/$p/cmdline"; } 2>/dev/null ) || continue
    case "$c" in *curl*"$1"*) kill "$p" 2>/dev/null ;; esac
  done
  return 0
}
# Leaves PART at SIZE bytes, resuming where it stopped. Returns 1 with DL_WHY set when it cannot.
dl_fetch(){
  local id="$1" part="$2" size="$3" cfg="$R/secret/$1.curl" got n=0 rc
  DL_WHY=""
  while :; do
    got=0; [ -f "$part" ] && got=$(stat -c %s "$part")
    if [ "$got" -gt "$size" ]; then rm -f "$part"; got=0; fi
    [ "$got" -eq "$size" ] && return 0
    n=$((n + 1))
    if [ "$n" -gt 4 ]; then DL_WHY="The server stopped sending before the file was complete."; return 1; fi
    [ -f "$cfg" ] || { DL_WHY="The download link for this file was not given."; return 1; }
    curl -sSfL -K "$cfg" -C - --retry 8 --retry-all-errors --retry-delay 3 --connect-timeout 30 --speed-limit 10240 --speed-time 120 -o "$part" 2>"$S/$id.err" </dev/null &
    CP=$!
    wait "$CP"; rc=$?
    CP=""
    sed -E 's#https?://[^[:space:]]*#<link>#g' "$S/$id.err" 2>/dev/null >>"$DLOG"; rm -f "$S/$id.err"
    if [ "$rc" -ne 0 ]; then
      case "$rc" in 18|28|52|55|56|92) [ "$n" -lt 4 ] && continue ;; esac
      DL_WHY=$(dl_reason "$rc"); return 1
    fi
  done
}
dl_one(){
  local id="$1" folder="$2" name="$3" size="$4" sha="$5" CP="" round x
  local dest="$M/$folder/$name"
  local part="$dest.part"
  trap 'kill "$CP" 2>/dev/null; exit 143' TERM INT
  rz_lock_take "dl-$id" || return 0
  rm -f "$S/$id.failed"
  if dl_have "$id" "$dest" "$size" "$sha"; then rz_say "$name: already done"; rm -f "$R/secret/$id.curl"; rz_lock_free "dl-$id"; return 0; fi
  rm -f "$dest" "$S/$id.ok"
  mkdir -p "@{dest%/*}" || { dl_fail "$id" "The folder for this file could not be made." "$name"; return 0; }
  [ -s "$part" ] && dl_orphans "$part"
  for round in 1 2; do
    dl_fetch "$id" "$part" "$size" || { dl_fail "$id" "$DL_WHY" "$name"; return 0; }
    x=$(sha256sum "$part" | cut -d' ' -f1)
    if [ "$x" = "$sha" ]; then
      if mv -f "$part" "$dest" && rz_set "$S/$id.ok" "$size $sha"; then
        rz_say "$name: done"; rm -f "$R/secret/$id.curl"; rz_lock_free "dl-$id"; return 0
      fi
      dl_fail "$id" "The finished file could not be put in place." "$name"; return 0
    fi
    rz_say "$name: wrong checksum on try $round"
    rm -f "$part"
  done
  dl_fail "$id" "The file did not match its expected checksum after two tries." "$name"
}
while IFS=$'\t' read -r id folder name size sha; do
  [ -n "$id" ] || continue
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n 2>/dev/null || true; done
  dl_one "$id" "$folder" "$name" "$size" "$sha" </dev/null >>"$DLOG" 2>&1 &
done < "$R/state/download.list"
wait
rz_say "download: finished"
exit 0
`

/** The script that downloads model files: 4 at a time, resuming a `.part`, checking size and SHA-256 before the rename,
 *  and trying once more with a fresh download when the hash is wrong. Each link goes into a mode-600 file that is
 *  deleted when its file is finished, and into no log and no command line. Prints `RZ_RESULT started` (or
 *  `already-running`). Files already in place are skipped, so it can be sent again at any time. */
export function downloadScript(items: readonly DownloadItem[], opts: { parallel?: number } = {}): string {
  if (items.length === 0) throw new SetupScriptError('There are no files to download.')
  const seen = new Set<string>()
  for (const it of items) {
    checkItem(it)
    const k = `${it.folder}/${it.name}`
    if (seen.has(k)) throw new SetupScriptError(`${k} is listed twice.`)
    seen.add(k)
  }
  const parallel = opts.parallel ?? DOWNLOAD_PARALLEL
  if (!Number.isInteger(parallel) || parallel < 1 || parallel > 8) throw new SetupScriptError('The number of parallel downloads must be 1 to 8.')
  const worker = `${PRELUDE}\nPARALLEL=${parallel}\n${DOWNLOAD_WORKER}`
  const parts: string[] = [PRELUDE, 'rz_begin download || exit 0']
  for (const it of items) {
    parts.push(hereDoc('rz_secret', `"$R/secret/${fileId(it.folder, it.name)}.curl"`, `url = "${it.url}"\n`))
  }
  parts.push(hereDoc('rz_put', '"$R/state/download.list"', items.map(listLine).join('\n')))
  parts.push(hereDoc('rz_put', '"$R/bin/download.sh"', worker))
  parts.push('rz_launch download "$R/bin/download.sh" "$R/log/download.log"', '')
  return parts.join('\n')
}

// ---------------------------------------------------------------------------------------------------------------------
// ComfyUI
// ---------------------------------------------------------------------------------------------------------------------

const COMFY_WORKER = bash`
RZ_LOCK=comfy
RZ_NO_BUSY=1
PY="$R/venv/bin/python"
MAX=@{RZ_RESTART_MAX:-5}
WINDOW=@{RZ_RESTART_WINDOW:-600}
DELAY=@{RZ_RESTART_DELAY:-3}
CPID=""
RESTARTS=()
# The container may be allowed far fewer CPUs than it can see; more threads than that only throttle it (gate E1).
omp_threads(){
  local q p n
  if [ -r "@{RZ_CPU_MAX:-/sys/fs/cgroup/cpu.max}" ]; then
    read -r q p < "@{RZ_CPU_MAX:-/sys/fs/cgroup/cpu.max}"
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)
    [ "$q" = "-1" ] && q=max
  fi
  n=$( (nproc 2>/dev/null || echo 4) )
  if [ -n "$q" ] && [ "$q" != "max" ] && [ "@{p:-0}" -gt 0 ] 2>/dev/null; then
    q=$(( q / p ))
    [ "$q" -lt 1 ] && q=1
    [ "$q" -lt "$n" ] && n=$q
  fi
  echo "$n"
}
stop_child(){
  local i
  [ -n "$CPID" ] || return 0
  kill "$CPID" 2>/dev/null
  for i in $(seq 1 100); do kill -0 "$CPID" 2>/dev/null || break; sleep 0.2; done
  kill -9 "$CPID" 2>/dev/null
  CPID=""
}
end(){ rz_worker_end; rm -f "$R/state/comfy.pid"; }
trap end EXIT
trap 'stop_child; exit 0' TERM INT HUP
rz_worker_init comfy
rz_say "comfy: supervisor start"
while :; do
  ( cd "$R/ComfyUI" && export OMP_NUM_THREADS="$(omp_threads)" && exec "$PY" main.py --listen 127.0.0.1 --port "$PORT" --models-directory "$R/models" --use-ck-attention --disable-auto-launch ) >>"$R/log/comfy.log" 2>&1 </dev/null &
  CPID=$!
  rz_set "$R/state/comfy.pid" "$CPID"
  rz_say "comfy: started (pid $CPID)"
  wait "$CPID"; rc=$?
  CPID=""
  now=$EPOCHSECONDS
  keep=()
  for t in "@{RESTARTS[@]}"; do [ $(( now - t )) -lt "$WINDOW" ] && keep+=("$t"); done
  RESTARTS=("@{keep[@]}")
  rz_say "comfy: exited with code $rc"
  if [ "@{#RESTARTS[@]}" -ge "$MAX" ]; then
    rz_set "$R/state/comfy.gaveup" "ComfyUI stopped $(( MAX + 1 )) times within $(( WINDOW / 60 )) minutes, so it was not started again."
    rz_say "comfy: giving up"
    exit 1
  fi
  RESTARTS+=("$now")
  sleep "$DELAY"
done
`

export interface StartComfyOptions {
  /** The port on the rental; 127.0.0.1 is the only address it listens on. */
  port?: number
  /** How long the script waits for ComfyUI to answer, seconds. 0 returns at once. */
  waitSeconds?: number
}

/** The script that starts ComfyUI under a supervisor that restarts it at most 5 times in 10 minutes. It prints
 *  `RZ_RESULT up <seconds>`, `not-up` (still starting, or gave up), `not-installed`, or `already-running`. */
export function startComfyScript(opts: StartComfyOptions = {}): string {
  const port = opts.port ?? COMFY_PORT
  const wait = opts.waitSeconds ?? 90
  if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new SetupScriptError('The ComfyUI port must be a number from 1024 to 65535.')
  if (!Number.isInteger(wait) || wait < 0 || wait > 600) throw new SetupScriptError('The wait must be 0 to 600 seconds.')
  const worker = `${PRELUDE}\nPORT=${port}\n${COMFY_WORKER}`
  const check = bash`
if [ ! -x "$R/venv/bin/python" ] || [ ! -f "$R/ComfyUI/main.py" ]; then echo "RZ_RESULT not-installed"; exit 0; fi
`
  const poll = bash`
for ((i = 0; i < WAIT; i++)); do
  if curl -sf --max-time 3 "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then echo "RZ_RESULT up $i"; exit 0; fi
  [ -f "$R/state/comfy.gaveup" ] && { echo "RZ_RESULT not-up $(head -n1 "$R/state/comfy.gaveup")"; exit 0; }
  rz_lock_live comfy || { echo "RZ_RESULT not-up ComfyUI stopped before it answered."; exit 0; }
  sleep 1
done
echo "RZ_RESULT not-up"
`
  return [
    PRELUDE,
    check,
    'rz_begin comfy || exit 0',
    'rm -f "$R/state/comfy.gaveup"',
    hereDoc('rz_put', '"$R/bin/comfy.sh"', worker),
    'rz_launch comfy "$R/bin/comfy.sh" "$R/log/comfy-supervisor.log" || exit 0',
    `PORT=${port}`,
    ...(wait > 0 ? [`WAIT=${wait}`, poll] : [])
  ].join('\n')
}

/** The script that stops ComfyUI and its supervisor. Nothing is left on the disk that would stop it from starting again.
 *  Prints `RZ_RESULT stopped` or `not-running`. */
export function stopComfyScript(): string {
  return `${PRELUDE}${bash`
was=0
if rz_lock_live comfy; then
  was=1
  rz_read p "$R/lock/comfy/pid"
  [ -n "$p" ] && kill -TERM "$p" 2>/dev/null
  for i in $(seq 1 100); do kill -0 "$p" 2>/dev/null || break; sleep 0.2; done
  kill -KILL "$p" 2>/dev/null
fi
rz_read c "$R/state/comfy.pid"
if [ -n "$c" ] && kill -0 "$c" 2>/dev/null; then
  was=1
  kill -TERM "$c" 2>/dev/null
  for i in $(seq 1 50); do kill -0 "$c" 2>/dev/null || break; sleep 0.2; done
  kill -KILL "$c" 2>/dev/null
fi
rm -rf "$R/lock/comfy"
rm -f "$R/state/comfy.pid" "$R/state/comfy.gaveup"
if [ "$was" = 1 ]; then echo "RZ_RESULT stopped"; else echo "RZ_RESULT not-running"; fi
`}`
}

// ---------------------------------------------------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------------------------------------------------

/** The script that reports where the setup stands. It changes nothing. Its lines start with `RZS<TAB>`; read them
 *  with parseStatus. */
export function setupStatusScript(steps: readonly InstallStep[], files: readonly StatusFile[]): string {
  for (const f of files) checkStatusFile(f)
  for (const s of steps) {
    if (!/^[A-Za-z0-9._-]+$/.test(s.name) || !/^[0-9a-f]+$/.test(s.key)) throw new SetupScriptError('An install step has a name or key that is not allowed.')
  }
  const body = bash`
rzs(){ local IFS=$'\t'; printf 'RZS\t%s\n' "$*"; }
while IFS=$'\t' read -r n key; do
  [ -n "$n" ] || continue
  rz_read cur "$R/state/step/$n.ok"
  if [ "$cur" = "$key" ]; then rzs step "$n" done ""
  elif [ -f "$R/state/step/$n.failed" ]; then rz_read why "$R/state/step/$n.failed"; rz_oneline "$why"; rzs step "$n" failed "$RZ_L"
  elif [ -f "$R/state/step/$n.running" ] && rz_lock_live install; then rzs step "$n" running ""
  else rzs step "$n" waiting ""; fi
done <<'RZ_STEPS'
@STEPS@
RZ_STEPS
while IFS=$'\t' read -r id folder name size sha; do
  [ -n "$id" ] || continue
  dest="$R/models/$folder/$name"
  got=0; [ -f "$dest.part" ] && got=$(stat -c %s "$dest.part" 2>/dev/null || echo 0)
  rz_read cur "$R/state/dl/$id.ok"
  if [ -f "$dest" ] && [ "$cur" = "$size $sha" ] && [ "$(stat -c %s "$dest" 2>/dev/null)" = "$size" ]; then
    rzs file "$folder" "$name" done "$size" "$size" ""
  elif [ -f "$R/state/dl/$id.failed" ]; then
    rz_read why "$R/state/dl/$id.failed"; rz_oneline "$why"
    rzs file "$folder" "$name" failed "$got" "$size" "$RZ_L"
  elif rz_lock_live "dl-$id"; then
    rzs file "$folder" "$name" running "$got" "$size" ""
  else
    rzs file "$folder" "$name" waiting "$got" "$size" ""
  fi
done <<'RZ_FILES'
@FILES@
RZ_FILES
for w in install download comfy; do if rz_lock_live "$w"; then rzs worker "$w" 1; else rzs worker "$w" 0; fi; done
if [ -f "$R/state/comfy.gaveup" ]; then rz_read why "$R/state/comfy.gaveup"; rz_oneline "$why"; rzs comfy-gaveup "$RZ_L"; fi
if [ -f "$R/busy" ]; then rzs busy $(( EPOCHSECONDS - $(rz_mtime "$R/busy") )); else rzs busy -1; fi
rzs disk "$(df -Pk "$R" 2>/dev/null | awk 'NR==2 { print $4 * 1024 }')"
rzs end
`
  const stepsText = steps.map((s) => `${s.name}\t${s.key}`).join('\n')
  const filesText = files.map(listLine).join('\n')
  return `${PRELUDE}\n${body.replace('@STEPS@', () => stepsText).replace('@FILES@', () => filesText)}`
}

export type SetupState = 'waiting' | 'running' | 'done' | 'failed'

export interface StepStatus {
  name: string
  state: SetupState
  reason?: string
}

export interface FileStatus {
  folder: string
  name: string
  state: SetupState
  bytes: number
  size: number
  reason?: string
}

export interface SetupStatus {
  /** false when the output ended before its last line (the connection dropped): the rest is unknown. */
  complete: boolean
  steps: StepStatus[]
  files: FileStatus[]
  installRunning: boolean
  downloadRunning: boolean
  comfyRunning: boolean
  /** The reason the ComfyUI supervisor gave up, when it did. */
  comfyGaveUp?: string
  /** Seconds since the busy file was touched; null when it never was. */
  busyAgeSeconds: number | null
  diskFreeBytes: number | null
}

const STATES: SetupState[] = ['waiting', 'running', 'done', 'failed']
const asState = (s: string): SetupState => (STATES as string[]).includes(s) ? (s as SetupState) : 'waiting'
const num = (s: string | undefined): number => {
  const n = Number(s)
  return Number.isFinite(n) && n >= 0 ? n : 0
}

/** Reads the output of setupStatusScript. Lines that are not ours (a login banner) are ignored. */
export function parseStatus(output: string): SetupStatus {
  const st: SetupStatus = {
    complete: false,
    steps: [],
    files: [],
    installRunning: false,
    downloadRunning: false,
    comfyRunning: false,
    busyAgeSeconds: null,
    diskFreeBytes: null
  }
  for (const raw of output.split(/\r?\n/)) {
    if (!raw.startsWith('RZS\t')) continue
    const f = raw.slice(4).split('\t')
    switch (f[0]) {
      case 'step':
        st.steps.push({ name: f[1] ?? '', state: asState(f[2] ?? ''), ...(f[3]?.trim() ? { reason: f[3].trim() } : {}) })
        break
      case 'file':
        st.files.push({
          folder: f[1] ?? '',
          name: f[2] ?? '',
          state: asState(f[3] ?? ''),
          bytes: num(f[4]),
          size: num(f[5]),
          ...(f[6]?.trim() ? { reason: f[6].trim() } : {})
        })
        break
      case 'worker':
        if (f[1] === 'install') st.installRunning = f[2] === '1'
        else if (f[1] === 'download') st.downloadRunning = f[2] === '1'
        else if (f[1] === 'comfy') st.comfyRunning = f[2] === '1'
        break
      case 'comfy-gaveup':
        st.comfyGaveUp = (f[1] ?? '').trim()
        break
      case 'busy': {
        const n = Number(f[1])
        st.busyAgeSeconds = Number.isFinite(n) && n >= 0 ? n : null
        break
      }
      case 'disk': {
        const n = Number(f[1])
        st.diskFreeBytes = Number.isFinite(n) && n >= 0 ? n : null
        break
      }
      case 'end':
        st.complete = true
        break
    }
  }
  return st
}

/** Whether every install step and every file is done. */
export function isSetupDone(st: SetupStatus): boolean {
  return st.complete && st.steps.length > 0 && st.steps.every((s) => s.state === 'done') && st.files.every((f) => f.state === 'done')
}

/** The first thing that failed, in plain words, or undefined. */
export function firstFailure(st: SetupStatus): string | undefined {
  const s = st.steps.find((x) => x.state === 'failed')
  if (s) return s.reason ?? `The step ${s.name} failed.`
  const f = st.files.find((x) => x.state === 'failed')
  if (f) return `${f.name}: ${f.reason ?? 'the download failed.'}`
  return undefined
}
