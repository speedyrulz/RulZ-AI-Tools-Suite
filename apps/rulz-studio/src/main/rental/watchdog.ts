// The watchdog on the rental and the small scripts around it: pure functions, text in, text out. The watchdog is what
// stops the bill when Studio, this PC or the network is gone: it runs on the rental itself and asks vast.ai to stop it.
// Ported from apps/rulz-llm-suite/src/main/remote/scripts.ts (last changed in f74a3056). Different from the source:
// - The cap is a point in time (an epoch second), always set, and kept in `limits` on the rental's disk. A restart never
//   moves it; only armScript, sent by Studio, does. Without a readable `limits` the values it was started with count, so a
//   damaged file never means "no cap".
// - "Busy" is work for ComfyUI (its queue is not empty) or a setup or upload that touched `busy` in the last 3 minutes.
//   Processes on the GPU do not count: ComfyUI itself sits there all the time and must not keep a forgotten rental alive.
// - Nothing on disk but a passed cap can stop the instance again after a restart, and that only 10 minutes later, which
//   gives Studio the time to set a new one. Idle time counts from the watchdog's start at the earliest.
// Scripts are sent on stdin to `bash -s` (see frameScript in ssh.ts) and report with `@rz KEY=VALUE` marker lines, so
// banners or noise printed by the image's shell cannot be mistaken for an answer. Every value that comes from TypeScript
// goes through shq() or is checked to be a whole number.
import { randomBytes } from 'node:crypto'
import { RENTAL_LABEL_PREFIX } from '@shared/rental'
import { COMFY_PORT, marker, markers } from './ssh'

/**
 * Tagged template for bash text: raw (backslashes stay as written) and `@{` stands for `${` so TypeScript does not
 * read bash parameter expansions as its own. Interpolated values must already be quoted or numeric.
 */
export function bash(strings: TemplateStringsArray, ...vals: Array<string | number>): string {
  // Only in the text itself: a value (a path, say) may hold the same two characters.
  return String.raw({ raw: strings.raw.map((s) => s.split('@{').join('${')) }, ...vals)
}

/** Drops comment lines, blank lines and indentation (the onstart script has a 4000 character limit). */
export function compactBash(text: string): string {
  return text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'))
    .join('\n')
}

/** vast.ai refuses a longer onstart script. */
export const ONSTART_LIMIT = 4000
/** A setup or upload counts as working for this long after it last touched `busy`. */
export const BUSY_SECONDS = 180
/** Quiet looks in a row before an idle stop: 10 looks, 30 s apart. */
const QUIET_LOOKS = 10
/** How long after its start the watchdog leaves a rental alone whose cap had already passed. */
export const CAP_GRACE_SECONDS = 600

/** A new label for a rental: the prefix and 8 random hex digits. */
export const newRentalLabel = (): string => RENTAL_LABEL_PREFIX + randomBytes(4).toString('hex')
export const isRentalLabel = (label: string): boolean => label.startsWith(RENTAL_LABEL_PREFIX) && /^[0-9a-f]{8}$/.test(label.slice(RENTAL_LABEL_PREFIX.length))

/** Sets R: /workspace/rulz-studio, or /root/rulz-studio without a /workspace that can be written. The same rule as in setupScript.ts: both must use one folder. RZ_ROOT is for tests. */
const ROOT = bash`
R=@{RZ_ROOT:-}
[ -n "$R" ] || { R=/workspace/rulz-studio; [ -d /workspace ] && [ -w /workspace ] || R=/root/rulz-studio; }
mkdir -p "$R"
`

/** The start of every script sent over ssh: emit (marker lines) and R, the folder of Studio on the rental. */
export const PRELUDE = bash`
emit(){ printf '@rz %s=%s\n' "$1" "$2"; }
${ROOT}
r=$(cd "$R" 2>/dev/null && pwd -P) && [ -n "$r" ] && R=$r
`

/**
 * ev: a variable from the environment, /etc/environment or /proc/1/environ (vast writes the container's variables to all
 * three). vapi: asks vast.ai, and up to 6 times when it refuses: seen live on 2026-12-16, it answered 401 to 3 of 4 equal
 * requests with the rental's own valid key.
 */
const ENV_FN = bash`
ev(){ local v=@{!1:-}; [ -n "$v" ] || v=$(sed -n "s/^\(export \)\{0,1\}$1=//p" /etc/environment 2>/dev/null | head -1 | tr -d "\"'"); [ -n "$v" ] || v=$(tr '\0' '\n' </proc/1/environ 2>/dev/null | sed -n "s/^$1=//p" | head -1); printf '%s' "$v"; }
vid(){ local i; i=$(ev CONTAINER_ID); i=@{i#C.}; case "$i" in ''|*[!0-9]*) i=$(ev VAST_CONTAINERLABEL); i=@{i#C.};; esac; case "$i" in ''|*[!0-9]*) return 1;; esac; printf '%s' "$i"; }
vapi(){ local k i c t x=(); k=$(ev CONTAINER_API_KEY); i=$(vid) || { echo none; return; }; [ -n "$k" ] || { echo nokey; return; }
[ "$1" = PUT ] && x=(-X PUT -H 'Content-Type: application/json' -d '{"state":"stopped"}')
for t in 1 2 3 4 5 6; do [ $t = 1 ] || sleep "@{RZ_PAUSE:-3}"
c=$(printf 'header = "Authorization: Bearer %s"\n' "$k" | curl -sS -m 30 --config - "@{x[@]}" -o /dev/null -w '%{http_code}' "https://console.vast.ai/api/v0/instances/$i/" 2>/dev/null)
case "$c" in 401|403|429|5??) ;; *) break;; esac; done; printf '%s' "$c"; }
`

/**
 * wdp <pid>: succeeds when that process is this folder's watchdog. The pid file outlives a restart and pids repeat from
 * boot to boot, so the second word of the command line must be the program itself; text that only mentions it (the
 * onstart shell) is not enough.
 */
const IS_WATCHDOG_FN = bash`
wdp(){ case "$({ tr '\0' '\n' <"/proc/$1/cmdline" | sed -n 2p; } 2>/dev/null)" in *"/@{R##*/}/watchdog.sh") return 0;; esac; return 1; }
`

/** lim idle / lim cap: the whole number in `limits`, nothing when the file or the line is missing or damaged. */
const LIMIT_FN = bash`
lim(){ sed -n "s/^$1=\(0\|[1-9][0-9]\{0,9\}\)$/\1/p" "$R/limits" 2>/dev/null | tail -1; }
`

/**
 * Succeeds when there is work: a `busy` file touched in the last 3 minutes, or a ComfyUI queue that runs or waits.
 * Only an answer of ComfyUI that shows an empty queue, or no answer at all, is "no work": ComfyUI down or hung must not
 * keep the rental running. Any other answer is taken as work (the cap still holds).
 */
const BUSY_FN = bash`
busy(){ local b q
b=$(stat -c %Y "$R/busy" 2>/dev/null) && [ $(($(date +%s)-b)) -lt ${BUSY_SECONDS} ] && return 0
q=$(curl -s -m 10 http://127.0.0.1:${COMFY_PORT}/queue 2>/dev/null </dev/null | tr -d ' \r\n\t' | head -c 99)
case "$q" in ''|*'"queue_running":[],"queue_pending":[]'*|*'"queue_pending":[],"queue_running":[]'*) return 1;; esac; }
`

/**
 * `watchdog.sh <idle minutes> <cap>`: stops the instance through vast.ai's API when a limit is reached. The limits are
 * read from `$R/limits` at every look, the arguments count until that file gives a value. Cap: the second it must be
 * stopped, whatever runs. Idle: keepalive (touched by Studio while it is connected) is older than the limit, and 10 looks
 * in a row found no work. A cap that had passed before the watchdog started acts 10 minutes after the start, so that a
 * rental started again on purpose can be given a new one. Asks again once a minute while the instance still runs. The key is only in a curl config on
 * stdin and never logged. RZ_TICK, RZ_RETRY, RZ_GRACE and RZ_N exist for tests.
 */
const WATCHDOG_BODY = bash`
${ROOT}
exec >>"$R/watchdog.log" 2>&1
${IS_WATCHDOG_FN}
pf=$R/watchdog.pid
o=$(cat "$pf" 2>/dev/null)
[ -n "$o" ] && [ "$o" != $$ ] && wdp "$o" && exit 0
echo $$ >"$pf"
${ENV_FN}
${LIMIT_FN}
${BUSY_FN}
say(){ echo "$(date -u +%FT%TZ) $*"; }
idle=@{1:-0}; cap=@{2:-0}
t0=$(date +%s); quiet=0; n=0; ls=0
while :; do
v=$(lim idle); idle=@{v:-$idle}
v=$(lim cap); [ "0$v" -gt 0 ] && cap=$v
if busy; then quiet=0; else quiet=$((quiet+1)); fi
now=$(date +%s)
ka=$(stat -c %Y "$R/keepalive" 2>/dev/null)
[ "@{ka:-0}" -gt "$t0" ] || ka=$t0
why=
if [ "$cap" -gt 0 ] && [ "$now" -ge "$cap" ] && { [ "$cap" -gt "$t0" ] || [ $((now-t0)) -ge "@{RZ_GRACE:-${CAP_GRACE_SECONDS}}" ]; }; then why=cap
elif [ "$idle" -gt 0 ] && [ $((now-ka)) -gt $((idle*60)) ] && [ "$quiet" -ge ${QUIET_LOOKS} ]; then why=idle; fi
if [ -n "$why" ] && [ $((now-ls)) -ge "@{RZ_RETRY:-60}" ]; then
ls=$now
say "stopping the instance ($why limit)"; say "stop request: http $(vapi PUT)"
fi
n=$((n+1)); [ -n "@{RZ_N:-}" ] && [ "$n" -ge "$RZ_N" ] && exit 0
sleep "@{RZ_TICK:-30}"
done
`

/** The watchdog program as installed (compact). */
export const WATCHDOG_PROGRAM: string = compactBash(WATCHDOG_BODY)

const intIn = (n: number, min: number, max: number, what: string): number => {
  if (!Number.isInteger(n) || n < min || n > max) throw new Error(`${what} is out of range.`)
  return n
}

export interface WatchdogLimits {
  /** Minutes without Studio and without work before it stops; 0 = no idle stop. */
  idleMinutes: number
  /** The epoch SECOND at which it stops whatever runs. There is always one. */
  capAt: number
}

/** The two numbers, checked. The lower bound of the cap (the year 2020) refuses hours, the upper one milliseconds. */
function checked(l: WatchdogLimits): { idle: number; cap: number } {
  return { idle: intIn(l.idleMinutes, 0, 10080, 'Idle minutes'), cap: intIn(l.capAt, 1_577_836_800, 4_102_444_800, 'The time limit') }
}

/** wd: succeeds when the watchdog runs. */
const RUNNING_FN = bash`
${IS_WATCHDOG_FN}
wd(){ local o; o=$(cat "$R/watchdog.pid" 2>/dev/null); [ -n "$o" ] && wdp "$o"; }
`

/**
 * Writes the limits (the only way to move the cap) and touches keepalive, installs the watchdog when its text is new and
 * starts it when it does not run, then asks vast.ai for its own instance to see that it could stop it. See parseArm.
 */
export function armScript(limits: WatchdogLimits): string {
  const { idle, cap } = checked(limits)
  return bash`
${PRELUDE}
${ENV_FN}
${LIMIT_FN}
${RUNNING_FN}
printf 'idle=%s\ncap=%s\n' ${idle} ${cap} >"$R/limits.new" && mv -f "$R/limits.new" "$R/limits"
touch "$R/keepalive"
cat >"$R/watchdog.sh.new" <<'RZWDOG'
${WATCHDOG_PROGRAM}
RZWDOG
if ! cmp -s "$R/watchdog.sh.new" "$R/watchdog.sh" 2>/dev/null; then
o=$(cat "$R/watchdog.pid" 2>/dev/null); [ -n "$o" ] && wdp "$o" && { kill "$o" 2>/dev/null; sleep 1; }
mv -f "$R/watchdog.sh.new" "$R/watchdog.sh"
else rm -f "$R/watchdog.sh.new"; fi
wd || { setsid nohup bash "$R/watchdog.sh" ${idle} ${cap} >/dev/null 2>&1 </dev/null & sleep 1; }
emit NOW "$(date +%s)"
emit CAP "$(lim cap)"
emit IDLE "$(lim idle)"
c=$(vapi GET)
emit VERIFY "$c"
m=
case "$c" in 200) ;; none) m="The rental does not know its own number, so it cannot stop itself.";; nokey) m="The rental has no key of its own, so it cannot stop itself.";; 401|403) m="vast.ai refused the rental's own key (http $c), so it cannot stop itself.";; *) m="The rental could not reach vast.ai (http $c), so it cannot stop itself now.";; esac
wd || m="The watchdog on the rental did not start."
[ "$(lim cap)" = ${cap} ] && [ "$(lim idle)" = ${idle} ] || m="The limits could not be saved on the rental. Its disk may be full."
if [ -z "$m" ]; then printf 'ok' >"$R/watchdog.state"; emit ARMED 1
else printf 'error: %s' "$m" >"$R/watchdog.state"; emit ERR "$m"; emit ARMED 0; fi
`
}

export interface ArmResult {
  armed: boolean
  /** A sentence for the user; null when armed. */
  error: string | null
  /** The cap that holds on the rental now (epoch second); null = not reported. */
  capAt: number | null
  /** The rental's clock when it answered (epoch second): the cap is compared with this clock, not with the PC's. */
  clock: number | null
}

const whole = (v: string | undefined): number | null => (v !== undefined && /^\d{1,15}$/.test(v.trim()) ? Number(v.trim()) : null)

export function parseArm(out: string): ArmResult {
  const armed = marker(out, 'ARMED') === '1'
  return { armed, error: armed ? null : (marker(out, 'ERR') ?? 'The rental did not confirm its limits.'), capAt: whole(marker(out, 'CAP')), clock: whole(marker(out, 'NOW')) }
}

/** Only the check that the instance can stop itself: VERIFY is the http answer, `none` or `nokey`. */
export function verifyScript(): string {
  return bash`
${PRELUDE}
${ENV_FN}
c=$(vapi GET); emit VERIFY "$c"
`
}

/** True when verifyScript's answer says that the rental can stop itself. */
export const parseVerify = (out: string): boolean => marker(out, 'VERIFY') === '200'

/**
 * The `onstart` script of a rental. It runs on every boot, also after a restart from vast.ai's site: writes the limits
 * the rental was made with only when there are none (so a restart never moves the cap), touches keepalive, writes the
 * watchdog (a full disk leaves the old one in place) and starts it. It never exits and never fails the image's own
 * startup. Under 4000 characters, watchdog included.
 */
export function onstartScript(limits: WatchdogLimits): string {
  const { idle, cap } = checked(limits)
  const text =
    compactBash(bash`
${ROOT}
${LIMIT_FN}
[ "0$(lim cap)" -gt 0 ] || { printf 'idle=%s\ncap=%s\n' ${idle} ${cap} >"$R/limits.new" && mv -f "$R/limits.new" "$R/limits"; }
touch "$R/keepalive"
cat >"$R/watchdog.sh.new" <<'RZW' && mv -f "$R/watchdog.sh.new" "$R/watchdog.sh"
${WATCHDOG_PROGRAM}
RZW
setsid nohup bash "$R/watchdog.sh" ${idle} ${cap} >/dev/null 2>&1 </dev/null &
`) + '\n'
  if (text.length >= ONSTART_LIMIT) throw new Error('The start script of the rental is too long.')
  return text
}

// ---------- Keepalive and busy ----------

/** What to write into keepaliveLoopScript's stdin: KEEP says Studio is there, WORK also that a setup or upload runs. */
export const KEEP_LINE = '\n'
export const WORK_LINE = 'work\n'

/** Held open over ssh: touches keepalive now and for every line read (and `busy` for WORK_LINE); EOF (the connection ends) ends the loop. */
export function keepaliveLoopScript(): string {
  return bash`
${PRELUDE}
touch "$R/keepalive"
while IFS= read -r l; do touch "$R/keepalive"; [ "$l" = work ] && touch "$R/busy"; done
exit 0
`
}

/** Once, now. `work` also marks a setup or upload as going on (it counts for 3 minutes). */
export function touchScript(work = false): string {
  return bash`
${PRELUDE}
touch "$R/keepalive"${work ? ' "$R/busy"' : ''}
`
}

// ---------- Probe ----------

/** GPU, disk, the container's own memory and CPU limits, and the watchdog. RZ_CGROUP is for tests. */
export function probeScript(): string {
  return bash`
${PRELUDE}
${LIMIT_FN}
${RUNNING_FN}
C=@{RZ_CGROUP:-/sys/fs/cgroup}
emit ROOT "$R"
emit NOW "$(date +%s)"
if command -v nvidia-smi >/dev/null 2>&1; then
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader,nounits 2>/dev/null | sed 's/ *, */|/g' | while IFS= read -r l; do emit GPU "$l"; done
fi
emit DISK_FREE "$(df -PB1 "$R" 2>/dev/null | awk 'NR==2{print $4}')"
emit DISK_TOTAL "$(df -PB1 "$R" 2>/dev/null | awk 'NR==2{print $2}')"
emit MEM_MAX "$(cat "$C/memory.max" 2>/dev/null)"
emit MEM_CURRENT "$(cat "$C/memory.current" 2>/dev/null)"
emit MEM_FILE "$(awk '$1=="file"{print $2}' "$C/memory.stat" 2>/dev/null)"
emit CPU_MAX "$(cat "$C/cpu.max" 2>/dev/null)"
if wd; then emit WATCHDOG_RUNNING 1; else emit WATCHDOG_RUNNING 0; fi
emit WATCHDOG_STATE "$(head -c 300 "$R/watchdog.state" 2>/dev/null | tr '\n' ' ')"
emit CAP "$(lim cap)"
emit IDLE "$(lim idle)"
exit 0
`
}

export interface RentalGpuState {
  index: number
  name: string
  totalMiB: number
  usedMiB: number
  /** Percent. */
  utilization: number
  driver: string
}

export interface RentalProbe {
  root: string
  /** The rental's clock, epoch seconds. */
  clock: number | null
  /** Empty when nvidia-smi is missing or fails. */
  gpus: RentalGpuState[]
  diskFreeBytes: number | null
  diskTotalBytes: number | null
  /** What the container may use, not what the machine has; null = no limit or not reported. */
  memoryLimitBytes: number | null
  /** In use now, file cache included. */
  memoryUsedBytes: number | null
  /** The part of it that is file cache. */
  memoryCacheBytes: number | null
  /** CPU cores the container may use (11.5 of 48, say); null = no limit or not reported. */
  cpuCores: number | null
  watchdog: {
    running: boolean
    /** 'ok', 'error: ...' as the last arm left it, or ''. */
    state: string
    capAt: number | null
    idleMinutes: number | null
  }
}

export function parseProbe(out: string): RentalProbe {
  const gpus: RentalGpuState[] = []
  for (const v of markers(out, 'GPU')) {
    const [i, name, total, used, util, driver] = v.split('|')
    const index = whole(i)
    if (index === null) continue
    gpus.push({ index, name: name ?? '', totalMiB: Number(total) || 0, usedMiB: Number(used) || 0, utilization: Number(util) || 0, driver: driver ?? '' })
  }
  // "1150000 100000" = 1150000 microseconds of CPU time in every 100000; "max 100000" = no limit.
  const cpu = /^(\d{1,15}) (\d{1,15})$/.exec((marker(out, 'CPU_MAX') ?? '').trim())
  return {
    root: marker(out, 'ROOT') ?? '',
    clock: whole(marker(out, 'NOW')),
    gpus,
    diskFreeBytes: whole(marker(out, 'DISK_FREE')),
    diskTotalBytes: whole(marker(out, 'DISK_TOTAL')),
    memoryLimitBytes: whole(marker(out, 'MEM_MAX')),
    memoryUsedBytes: whole(marker(out, 'MEM_CURRENT')),
    memoryCacheBytes: whole(marker(out, 'MEM_FILE')),
    cpuCores: cpu && Number(cpu[2]) > 0 ? Number(cpu[1]) / Number(cpu[2]) : null,
    watchdog: {
      running: marker(out, 'WATCHDOG_RUNNING') === '1',
      state: (marker(out, 'WATCHDOG_STATE') ?? '').trim(),
      capAt: whole(marker(out, 'CAP')),
      idleMinutes: whole(marker(out, 'IDLE'))
    }
  }
}
