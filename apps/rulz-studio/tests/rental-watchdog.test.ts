// The watchdog and the small scripts of src/main/rental/watchdog.ts: their text always, and their behaviour in real bash
// (WSL on Windows, bash elsewhere). Every command that could reach something real (curl, nvidia-smi) is a fake from the
// first line on: on the owner's PC the WSL distro runs a real ComfyUI on port 8188, which no test may ask anything.
// The bash tests skip when no bash is available.
import { spawnSync } from 'node:child_process'
import { describe, expect, it, vi } from 'vitest'
import { frameScript, marker, shq } from '../src/main/rental/ssh'
import {
  armScript,
  isRentalLabel,
  keepaliveLoopScript,
  newRentalLabel,
  ONSTART_LIMIT,
  onstartScript,
  parseArm,
  parseProbe,
  parseVerify,
  probeScript,
  touchScript,
  verifyScript,
  WATCHDOG_PROGRAM,
  WORK_LINE
} from '../src/main/rental/watchdog'

// Each shell call takes a moment and spawnSync blocks the timer, so the default is far too short.
vi.setConfig({ testTimeout: 240_000 })

/** Same convention as watchdog.ts: raw text, `@{` for `${`. */
function bash(strings: TemplateStringsArray, ...vals: Array<string | number>): string {
  return String.raw(strings, ...vals)
    .split('@{')
    .join('${')
}

const CAP = 1_900_000_000
const LIMITS = { idleMinutes: 30, capAt: CAP }

// ---------- Real bash, when there is one ----------

const distro = process.env.RULZ_WSL_DISTRO ?? 'Ubuntu-24.04'
function bashCmd(): { exe: string; args: string[] } {
  return process.platform === 'win32'
    ? { exe: 'wsl.exe', args: ['-d', distro, '--', 'bash', '--noprofile', '--norc', '-s'] }
    : { exe: 'bash', args: ['--noprofile', '--norc', '-s'] }
}
interface Out {
  code: number | null
  stdout: string
  stderr: string
}
/** Runs a script the way ssh does: framed, on stdin of `bash -s`. */
function rawRun(script: string, data = ''): Out {
  const { exe, args } = bashCmd()
  const r = spawnSync(exe, args, { input: frameScript(script) + data, encoding: 'utf8', timeout: 120_000, maxBuffer: 64 << 20 })
  return { code: r.status, stdout: (r.stdout ?? '').replace(/\0/g, ''), stderr: r.stderr ?? '' }
}
const hasBash = ((): boolean => {
  try {
    return rawRun('echo rz-ok').stdout.includes('rz-ok')
  } catch {
    return false
  }
})()

/** Plays ComfyUI's queue ($T/queue; no file = nothing listens) and vast.ai. Anything else is an error. */
const FAKE_CURL = bash`
#!/bin/bash
url=
for a in "$@"; do case "$a" in http*) url=$a;; esac; done
case "$url" in
http://127.0.0.1:8188/queue) [ -f "$T/queue" ] || exit 7; cat "$T/queue";;
https://console.vast.ai/*) printf '%s\n' "$@" >>"$T/vast.argv"; cat >>"$T/vast.stdin"
case "$*" in *"-X PUT"*) date +%s >>"$T/puts";; esac
if [ "$(grep -c '^https' "$T/vast.argv")" -le "@{CURL_REFUSALS:-0}" ]; then printf 401; else printf '%s' "@{CURL_CODE:-200}"; fi;;
*) echo "$url" >>"$T/unexpected"; exit 9;;
esac
`
const FAKE_NVIDIA = bash`
#!/bin/bash
echo "$*" >>"$T/nvidia.calls"
case "$*" in *index,name*) printf '0, NVIDIA GeForce RTX 5070 Ti, 16303, 412, 7, 600.10\n';; *compute-apps*) echo 4242;; *) echo 99;; esac
`
/** A clock of its own: sleep moves it on, then runs $T/ontick (what happens on the rental meanwhile). */
const FAKE_DATE = bash`
#!/bin/bash
c=$(cat "$T/clock"); [ "$*" = +%s ] && { echo "$c"; exit; }
exec /usr/bin/date -d "@$c" "$@"
`
const FAKE_SLEEP = bash`
#!/bin/bash
now=$(($(cat "$T/clock")+$1)); echo $now >"$T/clock"
[ -f "$T/ontick" ] && . "$T/ontick"
exit 0
`

const EMPTY_QUEUE = '{"queue_running": [], "queue_pending": []}'
const RUNNING = '{"queue_running": [[1, "abc", {"1": {"class_type": "KSampler"}}]], "queue_pending": []}'
const PENDING = '{"queue_running": [], "queue_pending": [[2, "def", {"1": {}}]]}'

/** Shell text that writes a file. */
const file = (path: string, content: string, exec = false): string => `cat >${path} <<'RZEOF'\n${content.trim()}\nRZEOF\n${exec ? `chmod +x ${path}\n` : ''}`

/**
 * A scratch folder in the shell's own file system with the fake commands in bin/. What belongs together goes to the shell
 * in one script: on Windows every start of the shell can take seconds.
 */
class Sandbox {
  readonly T: string
  constructor() {
    const t = rawRun(`T=$(mktemp -d) && mkdir -p "$T/bin" "$T/rulz-studio" || exit 1\n${file('"$T/bin/curl"', FAKE_CURL, true)}${file('"$T/bin/nvidia-smi"', FAKE_NVIDIA, true)}echo "$T"`).stdout.trim()
    if (!/^\/tmp\/tmp\.[A-Za-z0-9]+$/.test(t)) throw new Error(`unexpected temp folder ${t}`)
    this.T = t
  }
  put(path: string, content: string): void {
    const r = rawRun(file(`${this.T}/${path}`, content))
    if (r.code !== 0) throw new Error(`put ${path} failed: ${r.stderr}`)
  }
  /** Shell text: from here on date and sleep are the sandbox's own clock, which starts at the real time. */
  clock(): string {
    return `${file(`${this.T}/bin/date`, FAKE_DATE, true)}${file(`${this.T}/bin/sleep`, FAKE_SLEEP, true)}/usr/bin/date +%s >${this.T}/clock\n`
  }
  ownClock(): void {
    rawRun(this.clock())
  }
  run(script: string, opts: { env?: Record<string, string>; data?: string } = {}): Out {
    const env = { T: this.T, RZ_ROOT: `${this.T}/rulz-studio`, CONTAINER_ID: 'C.4242', CONTAINER_API_KEY: 'sekret-key-123', RZ_GRACE: '0', RZ_PAUSE: '0', ...opts.env }
    const exports = Object.entries(env)
      .map(([k, v]) => `${k}=${shq(v)}`)
      .join(' ')
    // Nothing runs unless curl is the fake.
    const guard = `[ "$(command -v curl)" = ${this.T}/bin/curl ] && [ "$(command -v nvidia-smi)" = ${this.T}/bin/nvidia-smi ] || exit 97`
    const r = rawRun(`export ${exports}\nexport PATH=${this.T}/bin:$PATH\n${guard}\n${script}`, opts.data)
    if (r.code === 97) throw new Error('the fake curl is not first on PATH')
    return r
  }
  sh(script: string): string {
    return this.run(script).stdout.trim()
  }
  /** Ends what still runs and removes the folder made by mktemp above. Returns the addresses the fake curl did not know. */
  cleanup(): string {
    return rawRun(`cat ${this.T}/unexpected 2>/dev/null; pkill -f '${this.T}/' 2>/dev/null; rm -rf ${this.T}`).stdout.trim()
  }
}

const inBox = (fn: (box: Sandbox) => void): void => {
  const box = new Sandbox()
  let unexpected = ''
  try {
    fn(box)
  } finally {
    unexpected = box.cleanup()
  }
  expect(unexpected).toBe('')
}

// ---------- Text ----------

const builders: Array<[string, string]> = [
  ['probe', probeScript()],
  ['arm', armScript(LIMITS)],
  ['verify', verifyScript()],
  ['onstart', onstartScript(LIMITS)],
  ['keepalive', keepaliveLoopScript()],
  ['touch', touchScript()],
  ['touch work', touchScript(true)],
  ['watchdog', WATCHDOG_PROGRAM]
]

describe('script text', () => {
  it('has LF endings only, no NUL and no template rest', () => {
    for (const [name, text] of builders) {
      expect(text, name).not.toContain('\r')
      expect(text, name).not.toContain('\0')
      expect(text, name).not.toContain('@{')
      expect(text, name).not.toContain('undefined')
    }
  })

  it('keeps the onstart script under 4000 characters, watchdog included', () => {
    const s = onstartScript({ idleMinutes: 10080, capAt: 4_102_444_800 })
    expect(s.length).toBeLessThan(ONSTART_LIMIT)
    expect(ONSTART_LIMIT).toBe(4000)
    expect(s).toContain(WATCHDOG_PROGRAM)
  })

  it('uses /workspace/rulz-studio, or /root/rulz-studio without /workspace, and does not break the start of the image', () => {
    for (const [name, text] of builders) expect(text, name).toContain('R=/workspace/rulz-studio; [ -d /workspace ] && [ -w /workspace ] || R=/root/rulz-studio')
    const s = onstartScript(LIMITS)
    // The watchdog text in the middle may exit (it is its own program); the parts around it must not.
    expect(s.slice(0, s.indexOf('<<'))).not.toMatch(/\bexit\b/)
    expect(s.slice(s.indexOf('\nRZW\n') + 5)).not.toMatch(/\bexit\b/)
    expect(s).not.toContain('set -e')
    expect(s).toContain('setsid nohup')
  })

  it('never puts the key on a command line and never looks at the GPU', () => {
    expect(WATCHDOG_PROGRAM).toContain('--config -')
    expect(WATCHDOG_PROGRAM).not.toMatch(/curl[^\n]*Bearer/)
    expect(WATCHDOG_PROGRAM).not.toContain('nvidia-smi')
  })

  it('holds the cap as it was given: nothing is computed from the time of the boot', () => {
    expect(onstartScript(LIMITS)).toContain(`"$R/watchdog.sh" 30 ${CAP} `)
    expect(onstartScript(LIMITS).replace(WATCHDOG_PROGRAM, '')).not.toContain('date')
  })

  it('refuses limits that make no sense: no cap, hours or milliseconds instead of an epoch second, fractions', () => {
    for (const capAt of [0, 4, -1, 1.5, Number.NaN, 1_900_000_000_000, Infinity]) {
      expect(() => armScript({ idleMinutes: 30, capAt }), String(capAt)).toThrow(/time limit/)
      expect(() => onstartScript({ idleMinutes: 30, capAt }), String(capAt)).toThrow(/time limit/)
    }
    for (const idleMinutes of [-1, 1.5, 10081, Number.NaN]) expect(() => armScript({ idleMinutes, capAt: CAP }), String(idleMinutes)).toThrow(/Idle minutes/)
  })

  it('makes labels that can be told from others', () => {
    const l = newRentalLabel()
    expect(l).toMatch(/^rulz-studio-[0-9a-f]{8}$/)
    expect(isRentalLabel(l)).toBe(true)
    for (const bad of ['', 'rulz-studio-', 'rulz-studio-test', 'rulz-llm-aabbccdd', `${l}x`]) expect(isRentalLabel(bad), bad).toBe(false)
  })

  it('reads the probe, with limits that are not there as null', () => {
    const out = [
      'Welcome',
      '@rz ROOT=/workspace/rulz-studio',
      '@rz NOW=1800000000',
      '@rz GPU=0|NVIDIA GeForce RTX 5090|32607|312|7|600.10',
      '@rz DISK_FREE=1234',
      '@rz DISK_TOTAL=',
      '@rz MEM_MAX=max',
      '@rz MEM_CURRENT=77',
      '@rz MEM_FILE=',
      '@rz CPU_MAX=max 100000',
      '@rz WATCHDOG_RUNNING=1',
      '@rz WATCHDOG_STATE=ok',
      `@rz CAP=${CAP}`,
      '@rz IDLE=30'
    ].join('\n')
    expect(parseProbe(out)).toEqual({
      root: '/workspace/rulz-studio',
      clock: 1_800_000_000,
      gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5090', totalMiB: 32607, usedMiB: 312, utilization: 7, driver: '600.10' }],
      diskFreeBytes: 1234,
      diskTotalBytes: null,
      memoryLimitBytes: null,
      memoryUsedBytes: 77,
      memoryCacheBytes: null,
      cpuCores: null,
      watchdog: { running: true, state: 'ok', capAt: CAP, idleMinutes: 30 }
    })
    expect(parseProbe('@rz CPU_MAX=1150000 100000').cpuCores).toBe(11.5)
    expect(parseProbe('').watchdog).toEqual({ running: false, state: '', capAt: null, idleMinutes: null })
  })

  it('an arm without an answer is not armed', () => {
    expect(parseArm('noise')).toEqual({ armed: false, error: 'The rental did not confirm its limits.', capAt: null, clock: null })
  })
})

// ---------- Real bash ----------

describe.skipIf(!hasBash)('bash: syntax', () => {
  it('passes bash -n for every script', () => {
    const checks = builders.map(([name, text]) => `bash --noprofile --norc -n <<'RZSYNTAX' && echo 'ok ${name}'\n${text}\nRZSYNTAX`)
    const r = rawRun(checks.join('\n'))
    expect(r.stdout.trim().split('\n'), r.stderr).toEqual(builders.map(([name]) => `ok ${name}`))
  })
  it('that check does find an error', () => {
    expect(rawRun("bash -n <<'RZSYNTAX' && echo ok\nif true; then\nRZSYNTAX").stdout).not.toContain('ok')
  })
})

describe.skipIf(!hasBash)('bash: watchdog', () => {
  interface Setup {
    idle?: number
    /** Seconds from the start; default: far away. */
    capIn?: number
    looks: number
    queue?: string
    /** Runs after every look, with `s` = seconds since the start and `now`. */
    tick?: string
    /** false = no limits file. */
    limits?: string | false
    env?: Record<string, string>
  }
  interface Result {
    /** Seconds after the start at which vast.ai was asked to stop the instance. */
    puts: number[]
    log: string
  }
  /** Runs the watchdog on the sandbox's own clock: hours pass in a moment. Keepalive is ten hours old at the start. */
  const watch = (box: Sandbox, o: Setup): Result => {
    const idle = o.idle ?? 30
    const { T } = box
    const script = [
      box.clock(),
      `t0=$(cat "$T/clock"); cap=$((t0+${o.capIn ?? 1_000_000}))`,
      o.queue === undefined ? '' : file(`${T}/queue`, o.queue),
      file(`${T}/rulz-studio/watchdog.sh`, WATCHDOG_PROGRAM),
      `echo "s=\\$((now-$t0))" >"$T/ontick.head"`,
      file(`${T}/ontick.tail`, o.tick ?? ':'),
      'cat "$T/ontick.head" "$T/ontick.tail" >"$T/ontick"',
      o.limits === false ? '' : o.limits === undefined ? `printf 'idle=%s\\ncap=%s\\n' ${idle} "$cap" >"$RZ_ROOT/limits"` : file(`${T}/rulz-studio/limits`, o.limits),
      'touch -d "@$((t0-36000))" "$RZ_ROOT/keepalive"',
      `bash "$RZ_ROOT/watchdog.sh" ${idle} "$cap" >&2; c=$?`,
      'echo "t0 $t0"; sed "s/^/put /" "$T/puts" 2>/dev/null; echo "--- log"; cat "$RZ_ROOT/watchdog.log"; exit $c'
    ].join('\n')
    const r = box.run(script, { env: { RZ_N: String(o.looks), ...o.env } })
    expect(r.code, r.stderr).toBe(0)
    const [head, log] = r.stdout.split('--- log\n')
    const t0 = Number(/^t0 (\d+)$/m.exec(head)?.[1])
    expect(t0).toBeGreaterThan(0)
    return { puts: [...head.matchAll(/^put (\d+)$/gm)].map((m) => Number(m[1]) - t0), log: log ?? '' }
  }

  it('stops an idle rental after the idle limit, and an old keepalive does not shorten it: time counts from the start', () =>
    inBox((box) => {
      const r = watch(box, { looks: 70, queue: EMPTY_QUEUE })
      expect(r.puts[0]).toBeGreaterThan(1800)
      expect(r.puts[0]).toBeLessThanOrEqual(1860)
      expect(r.log).toContain('stopping the instance (idle limit)')
      expect(r.log).toContain('stop request: http 200')
      const argv = box.sh('cat "$T/vast.argv"')
      expect(argv).toContain('https://console.vast.ai/api/v0/instances/4242/')
      expect(argv).toContain('{"state":"stopped"}')
      // ComfyUI's process on the GPU was never even looked at.
      expect(box.sh('cat "$T/nvidia.calls" 2>/dev/null')).toBe('')
    }))

  it('keeps the key out of argv, the log and every file; only the curl config on stdin has it', () =>
    inBox((box) => {
      const r = watch(box, { looks: 1, capIn: -5 })
      expect(r.puts).toHaveLength(1)
      expect(box.sh('cat "$T/vast.stdin"')).toContain('header = "Authorization: Bearer sekret-key-123"')
      expect(box.sh('grep -rl sekret-key-123 "$T" | grep -v vast.stdin | wc -l')).toBe('0')
    }))

  it('counts the idle time from the last keepalive', () =>
    inBox((box) => {
      const r = watch(box, { looks: 90, queue: EMPTY_QUEUE, tick: '[ $s -le 600 ] && touch -d "@$now" "$RZ_ROOT/keepalive"' })
      expect(r.puts[0]).toBeGreaterThan(2400)
      expect(r.puts[0]).toBeLessThanOrEqual(2460)
    }))

  it('never stops while ComfyUI works, and stops after ten quiet looks once its queue is empty', () => {
    for (const queue of [RUNNING, PENDING]) {
      inBox((box) => {
        const r = watch(box, { looks: 130, queue, tick: `[ $s = 3000 ] && echo '${EMPTY_QUEUE}' >"$T/queue"` })
        expect(r.puts[0]).toBeGreaterThanOrEqual(3000 + 9 * 30)
        expect(r.puts[0]).toBeLessThanOrEqual(3000 + 11 * 30)
      })
    }
  })

  it('one look with work starts the count of quiet looks again', () =>
    inBox((box) => {
      const tick = `if [ $((s%270)) = 0 ]; then echo '${RUNNING}' >"$T/queue"; else echo '${EMPTY_QUEUE}' >"$T/queue"; fi`
      expect(watch(box, { looks: 120, queue: EMPTY_QUEUE, tick }).puts).toEqual([])
    }))

  it('a ComfyUI that does not answer does not keep it running; an answer that cannot be read does', () => {
    inBox((box) => expect(watch(box, { looks: 70 }).puts[0]).toBeLessThanOrEqual(1860))
    inBox((box) => expect(watch(box, { looks: 70, queue: '<html>502</html>' }).puts).toEqual([]))
    inBox((box) => expect(watch(box, { looks: 70, queue: '{"queue_pending":[],"queue_running":[]}' }).puts[0]).toBeLessThanOrEqual(1860))
  })

  it('a setup or upload that touches busy keeps it running, for three minutes after the last touch', () =>
    inBox((box) => {
      const r = watch(box, { looks: 130, tick: '[ $s -le 3000 ] && [ $((s%120)) = 0 ] && touch -d "@$now" "$RZ_ROOT/busy"' })
      expect(r.puts[0]).toBeGreaterThanOrEqual(3000 + 180 + 9 * 30)
      expect(r.puts[0]).toBeLessThanOrEqual(3000 + 180 + 11 * 30)
    }))

  it('stops at the cap and not before, with work going on and Studio connected', () =>
    inBox((box) => {
      const r = watch(box, { looks: 130, capIn: 3600, queue: RUNNING, tick: 'touch -d "@$now" "$RZ_ROOT/keepalive" "$RZ_ROOT/busy"' })
      expect(r.puts[0]).toBe(3600)
      expect(r.log).toContain('stopping the instance (cap limit)')
    }))

  it('follows a cap that was moved while it runs, and an idle limit of 0 is off', () =>
    inBox((box) => {
      const r = watch(box, { looks: 225, idle: 0, capIn: 3600, queue: EMPTY_QUEUE, tick: '[ $s = 3000 ] && printf "idle=0\\ncap=%s\\n" $((now+3600)) >"$RZ_ROOT/limits"' })
      expect(r.puts[0]).toBe(6600)
    }))

  it('a missing, damaged or zero limits file never means no cap: the values it was started with hold', () => {
    for (const limits of [false, '', 'garbage', 'idle=0\ncap=0', 'idle=x\ncap=12h', 'cap=-1', 'cap=$(touch "$T/pwned")'] as const) {
      inBox((box) => {
        expect(watch(box, { looks: 25, capIn: 600, queue: RUNNING, limits }).puts[0], String(limits)).toBe(600)
        expect(box.sh('ls "$T/pwned" 2>/dev/null')).toBe('')
      })
    }
  })

  it('a limits file that is damaged later leaves the last good cap in force', () =>
    inBox((box) => {
      const tick = '[ $s = 300 ] && printf "idle=0\\ncap=%s\\n" $((now+900)) >"$RZ_ROOT/limits"; [ $s = 600 ] && : >"$RZ_ROOT/limits"; :'
      expect(watch(box, { looks: 50, capIn: 600_000, queue: RUNNING, tick }).puts[0]).toBe(1200)
    }))

  it('asks again once a minute while vast.ai refuses, and logs no key', () =>
    inBox((box) => {
      const r = watch(box, { looks: 7, capIn: 0, env: { CURL_CODE: '401' } })
      expect([...new Set(r.puts)]).toEqual([0, 60, 120, 180])
      expect(r.puts).toHaveLength(4 * 6)
      expect(r.log.match(/stop request: http 401/g)).toHaveLength(4)
      expect(r.log).not.toContain('sekret')
    }))

  it('a valid key that vast.ai refuses now and then: tried again within seconds', () =>
    inBox((box) => {
      const r = watch(box, { looks: 1, capIn: 0, env: { CURL_REFUSALS: '4', RZ_PAUSE: '3' } })
      expect(r.puts).toEqual([0, 3, 6, 9, 12])
      expect(r.log).toContain('stop request: http 200')
    }))

  it('a refused check of the key is made again before the rental counts as unable to stop itself', () =>
    inBox((box) => {
      expect(parseArm(box.run(armScript({ idleMinutes: 20, capAt: CAP }), { env: { RZ_TICK: '1', CURL_REFUSALS: '3' } }).stdout)).toMatchObject({ armed: true, error: null })
      box.run('kill "$(cat "$RZ_ROOT/watchdog.pid")"')
    }))

  it('reads the instance number from CONTAINER_ID or the label', () =>
    inBox((box) => {
      watch(box, { looks: 1, capIn: 0, env: { CONTAINER_ID: '', VAST_CONTAINERLABEL: 'C.999' } })
      expect(box.sh('cat "$T/vast.argv"')).toContain('/instances/999/')
    }))

  it('runs once: a second start ends at once while the first is alive', () =>
    inBox((box) => {
      box.put('rulz-studio/watchdog.sh', WATCHDOG_PROGRAM)
      const r = box.run(
        `W="$RZ_ROOT/watchdog.sh"; (RZ_TICK=1 bash "$W" 0 ${CAP} &) ; sleep 1; a=$(cat "$RZ_ROOT/watchdog.pid"); RZ_N=3 bash "$W" 0 1; echo "second $?"; [ "$a" = "$(cat "$RZ_ROOT/watchdog.pid")" ] && echo same-pid; kill "$a"`
      )
      expect(r.stdout).toContain('second 0')
      expect(r.stdout).toContain('same-pid')
      expect(box.sh('cat "$T/puts" 2>/dev/null')).toBe('')
    }))

  it('a pid file from before a restart does not keep it from starting: not its own pid, not a shell that only mentions it', () => {
    inBox((box) => {
      box.put('rulz-studio/watchdog.sh', WATCHDOG_PROGRAM)
      box.run(`cd "$RZ_ROOT"; bash -c 'echo $$ >watchdog.pid; exec bash "$RZ_ROOT/watchdog.sh" 0 1'`, { env: { RZ_N: '1' } })
      expect(box.sh('wc -l <"$T/puts"')).toBe('1')
    })
    inBox((box) => {
      box.put('rulz-studio/watchdog.sh', WATCHDOG_PROGRAM)
      box.run(`cd "$RZ_ROOT"; bash -c 'sleep 60; : /x/rulz-studio/watchdog.sh' & o=$!; echo $o >watchdog.pid; sleep 0.3; bash "$RZ_ROOT/watchdog.sh" 0 1; kill $o`, { env: { RZ_N: '1' } })
      expect(box.sh('wc -l <"$T/puts"')).toBe('1')
    })
  })
})

describe.skipIf(!hasBash)('bash: onstart and restarts', () => {
  /** Boots: the exact onstart text, then waits until the watchdog has made its looks. */
  const boot = (box: Sandbox, looks: number, limits = LIMITS, env: Record<string, string> = {}): void => {
    const wait = 'for i in $(seq 1 600); do /usr/bin/sleep 0.2; pgrep -f "$RZ_ROOT/watchdog.sh" >/dev/null || break; done'
    const r = box.run(`${onstartScript(limits)}\n${wait}`, { env: { RZ_N: String(looks), ...env } })
    expect(r.code, r.stderr).toBe(0)
  }
  const puts = (box: Sandbox): number => Number(box.sh('cat "$T/puts" 2>/dev/null | wc -l'))

  it('the first boot writes the limits, touches keepalive, and installs and starts the watchdog', () =>
    inBox((box) => {
      box.ownClock()
      boot(box, 2)
      expect(box.sh('cat "$RZ_ROOT/limits"')).toBe(`idle=30\ncap=${CAP}`)
      expect(box.sh('cat "$RZ_ROOT/watchdog.sh"')).toBe(WATCHDOG_PROGRAM)
      expect(box.sh('ls "$RZ_ROOT"').split('\n').sort()).toEqual(['keepalive', 'limits', 'watchdog.log', 'watchdog.pid', 'watchdog.sh'])
      expect(puts(box)).toBe(0)
    }))

  it('a restart days later does not stop the rental again: old keepalive, busy, pid, state and log mean nothing', () =>
    inBox((box) => {
      box.ownClock()
      boot(box, 1)
      box.sh(
        'cd "$RZ_ROOT"; touch -d "@$(($(cat "$T/clock")-259200))" keepalive busy limits; echo "error: x" >watchdog.state; echo "2026-01-01T00:00:00Z stopping the instance (idle limit)" >watchdog.log; echo 1 >watchdog.pid'
      )
      boot(box, 40)
      expect(puts(box)).toBe(0)
      // It still stops on its own later, when nobody comes back.
      boot(box, 70)
      expect(puts(box)).toBeGreaterThan(0)
    }))

  it('a restart keeps the cap to the second, also one that Studio moved, and a passed cap stops it again, ten minutes after the start', () =>
    inBox((box) => {
      box.ownClock()
      const t0 = Number(box.sh('cat "$T/clock"'))
      const made = { idleMinutes: 30, capAt: t0 + 3600 }
      boot(box, 1, made)
      box.sh(`echo ${t0 + 1800} >"$T/clock"`)
      boot(box, 1, made)
      expect(box.sh('cat "$RZ_ROOT/limits"')).toBe(`idle=30\ncap=${t0 + 3600}`)
      // Studio moves it by two hours; the next boot, with the onstart text of the rent, keeps that.
      expect(parseArm(box.run(armScript({ idleMinutes: 20, capAt: t0 + 10_800 }), { env: { RZ_N: '1' } }).stdout).capAt).toBe(t0 + 10_800)
      box.sh(`echo ${t0 + 7200} >"$T/clock"`)
      boot(box, 3, made)
      expect(box.sh('cat "$RZ_ROOT/limits"')).toBe(`idle=20\ncap=${t0 + 10_800}`)
      expect(puts(box)).toBe(0)
      box.sh(`echo ${t0 + 10_801} >"$T/clock"`)
      // 20 looks are 9.5 minutes: time enough to give it a new cap. Nobody does, so the 21st stops it.
      boot(box, 20, made, { RZ_GRACE: '' })
      expect(puts(box)).toBe(0)
      boot(box, 21, made, { RZ_GRACE: '' })
      expect(puts(box)).toBe(1)
      expect(box.sh('tail -n 2 "$RZ_ROOT/watchdog.log"')).toContain('cap limit')
    }))

  it('a disk that takes no new file leaves the old watchdog in place, and it starts', () =>
    inBox((box) => {
      box.ownClock()
      boot(box, 1)
      box.sh('cd "$RZ_ROOT"; rm -f limits; mkdir -p watchdog.sh.new limits.new/x')
      boot(box, 1, { idleMinutes: 30, capAt: 1_600_000_000 })
      expect(box.sh('cat "$RZ_ROOT/watchdog.sh"')).toBe(WATCHDOG_PROGRAM)
      expect(puts(box)).toBe(1)
    }))
})

describe.skipIf(!hasBash)('bash: arm and verify', () => {
  const end = 'kill "$(cat "$RZ_ROOT/watchdog.pid")"'

  it('writes the limits, starts the watchdog and asks vast.ai with a GET only', () =>
    inBox((box) => {
      const out = box.run(armScript({ idleMinutes: 20, capAt: CAP }), { env: { RZ_TICK: '1' } }).stdout
      const r = parseArm(out)
      expect(r).toMatchObject({ armed: true, error: null, capAt: CAP })
      expect(Math.abs((r.clock ?? 0) - Date.now() / 1000)).toBeLessThan(600)
      expect(marker(out, 'IDLE')).toBe('20')
      expect(box.sh('cat "$RZ_ROOT/limits"')).toBe(`idle=20\ncap=${CAP}`)
      expect(box.sh('cat "$RZ_ROOT/watchdog.state"')).toBe('ok')
      expect(box.sh('cat "$T/vast.argv"')).not.toContain('PUT')
      const a = box.sh('cat "$RZ_ROOT/watchdog.pid"')
      // The same text again: the running one stays and follows the new limits.
      box.run(armScript({ idleMinutes: 5, capAt: CAP + 60 }), { env: { RZ_TICK: '1' } })
      expect(box.sh('cat "$RZ_ROOT/watchdog.pid"')).toBe(a)
      expect(box.sh('cat "$RZ_ROOT/limits"')).toBe(`idle=5\ncap=${CAP + 60}`)
      box.sh(end)
    }))

  it('replaces a running watchdog whose text is older', () =>
    inBox((box) => {
      box.put('rulz-studio/watchdog.sh', `${WATCHDOG_PROGRAM}\n# older`)
      box.run(`setsid nohup bash "$RZ_ROOT/watchdog.sh" 30 ${CAP} >/dev/null 2>&1 </dev/null & sleep 1`)
      const a = box.sh('cat "$RZ_ROOT/watchdog.pid"')
      expect(parseArm(box.run(armScript(LIMITS)).stdout).armed).toBe(true)
      expect(box.sh('cat "$RZ_ROOT/watchdog.pid"')).not.toBe(a)
      expect(box.sh(`kill -0 ${a} 2>&1 | grep -c "No such"`)).toBe('1')
      expect(box.sh('cat "$RZ_ROOT/watchdog.sh"')).toBe(WATCHDOG_PROGRAM)
      box.sh(end)
    }))

  it('reports in a sentence why it is not armed: refused, not reachable, limits not saved', () => {
    const cases: Array<[Record<string, string>, string, RegExp]> = [
      [{ CURL_CODE: '401' }, '', /refused.*401/],
      [{ CURL_CODE: '000' }, '', /could not reach vast\.ai/],
      [{}, 'mkdir -p "$RZ_ROOT/limits.new/x"', /could not be saved/]
    ]
    for (const [env, pre, want] of cases) {
      inBox((box) => {
        const r = parseArm(box.run(`${pre}\n${armScript(LIMITS)}`, { env }).stdout)
        expect(r.armed).toBe(false)
        expect(r.error).toMatch(want)
        expect(r.error).not.toContain('sekret')
        expect(box.sh('cat "$RZ_ROOT/watchdog.state"')).toContain('error:')
        box.sh(end)
      })
    }
  })

  it('verify only looks', () =>
    inBox((box) => {
      expect(parseVerify(box.run(verifyScript()).stdout)).toBe(true)
      expect(parseVerify(box.run(verifyScript(), { env: { CURL_CODE: '403' } }).stdout)).toBe(false)
      expect(box.sh('ls "$RZ_ROOT"')).toBe('')
    }))

  it('without a key or a number it says so, and no request goes out', () =>
    inBox((box) => {
      expect(marker(box.run(verifyScript(), { env: { CONTAINER_API_KEY: '' } }).stdout, 'VERIFY')).toBe('nokey')
      expect(marker(box.run(verifyScript(), { env: { CONTAINER_ID: 'x' } }).stdout, 'VERIFY')).toBe('none')
      const r = parseArm(box.run(armScript(LIMITS), { env: { CONTAINER_API_KEY: '' } }).stdout)
      expect(r.error).toMatch(/no key of its own/)
      expect(box.sh('cat "$T/vast.argv" 2>/dev/null')).toBe('')
      box.sh(end)
    }))
})

describe.skipIf(!hasBash)('bash: probe, keepalive and busy', () => {
  it('reads the GPU, the disk, the limits of the container and the watchdog', () =>
    inBox((box) => {
      box.run(armScript(LIMITS))
      box.sh(
        'mkdir "$T/cg"; echo 139264000000 >"$T/cg/memory.max"; echo 41000000000 >"$T/cg/memory.current"; printf "anon 5\\nfile 30000000000\\n" >"$T/cg/memory.stat"; echo "1150000 100000" >"$T/cg/cpu.max"'
      )
      const p = parseProbe(box.run(probeScript(), { env: { RZ_CGROUP: `${box.T}/cg` } }).stdout)
      expect(p.gpus).toEqual([{ index: 0, name: 'NVIDIA GeForce RTX 5070 Ti', totalMiB: 16303, usedMiB: 412, utilization: 7, driver: '600.10' }])
      expect(p.root).toMatch(/\/rulz-studio$/)
      expect(p.diskFreeBytes).toBeGreaterThan(0)
      expect(p.diskTotalBytes).toBeGreaterThanOrEqual(p.diskFreeBytes ?? Infinity)
      expect(p).toMatchObject({ memoryLimitBytes: 139_264_000_000, memoryUsedBytes: 41_000_000_000, memoryCacheBytes: 30_000_000_000, cpuCores: 11.5 })
      expect(p.watchdog).toEqual({ running: true, state: 'ok', capAt: CAP, idleMinutes: 30 })
      box.sh('kill "$(cat "$RZ_ROOT/watchdog.pid")"')
      const gone = parseProbe(box.run(probeScript(), { env: { RZ_CGROUP: `${box.T}/none` } }).stdout)
      expect(gone).toMatchObject({ memoryLimitBytes: null, cpuCores: null })
      expect(gone.watchdog.running).toBe(false)
    }))

  it('touches keepalive for every line, busy only for a work line, and ends with the connection', () =>
    inBox((box) => {
      const age = (f: string): number => Number(box.sh(`echo $(( $(date +%s) - $(stat -c %Y "$RZ_ROOT/${f}" 2>/dev/null || echo 0) ))`))
      const old = 'touch -d "3 hours ago" "$RZ_ROOT/keepalive" "$RZ_ROOT/busy"'
      box.sh(old)
      expect(box.run(keepaliveLoopScript(), { data: '\n\n' }).code).toBe(0)
      expect(age('keepalive')).toBeLessThan(60)
      expect(age('busy')).toBeGreaterThan(10_000)
      expect(box.run(keepaliveLoopScript(), { data: `\n${WORK_LINE}` }).code).toBe(0)
      expect(age('busy')).toBeLessThan(60)
      box.sh(old)
      box.run(touchScript())
      expect([age('keepalive') < 60, age('busy') < 60]).toEqual([true, false])
      box.run(touchScript(true))
      expect(age('busy')).toBeLessThan(60)
    }))
})
