import { ending } from '@shared/flow/contract'
import type { Options, Result } from '@shared/flow/window'
import type { ActItem, ActOutcome } from '@shared/running'
import { startCommand, type CommandSpec, type Running } from '../runner/command'
import { endTree, listAll, type Proc } from '../runner/processes'
import { actOnProcesses } from './process'

// `options` of an app's job command (docs/job-contract.md): what the user saved in the app and may pick, such as prompts
// and training configs. By the contract it loads no model, uses no GPU and no network. Started as the runner starts a
// command (src/runner/command.ts), for at most a minute.

/** How an app's job command is started, as Flow.jobApp gives it. */
export interface JobCommand {
  name: string
  dir: string
  program: string
  /** What comes before the verb: `-m <module>`. */
  args: string[]
}

export interface OptionsTools {
  start(spec: CommandSpec): Running
  list(marks: string[]): Promise<Proc[] | null>
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  sleep(ms: number): Promise<void>
  now(): number
}

const realTools: OptionsTools = {
  start: startCommand,
  list: listAll,
  act: actOnProcesses,
  sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
  now: Date.now
}

export const OPTIONS_MS = 60_000
/** All lists of one answer together, as JSON. More is refused: it is not a list to pick from any more. */
const OPTIONS_MAX = 32 * 1024 * 1024

/** Runs `<program> <args> options --kind <kind>` and joins the lists it prints. A sentence when it cannot. */
export async function runOptions(app: JobCommand, kind: string, tools: OptionsTools = realTools, timeoutMs = OPTIONS_MS): Promise<Result<Options>> {
  const lists = new Map<string, { name: string; value: unknown }[]>()
  let size = 0
  let tooMuch = false
  const c = tools.start({
    program: app.program,
    args: [...app.args, 'options', '--kind', kind],
    cwd: app.dir,
    onLine: () => undefined,
    onEvent: (e) => {
      if (e.event !== 'options' || tooMuch) return
      for (const [name, list] of Object.entries(e.lists as Record<string, { name: string; value: unknown }[]>)) {
        size += JSON.stringify(list).length
        lists.set(name, [...(lists.get(name) ?? []), ...list])
      }
      if (size > OPTIONS_MAX) {
        tooMuch = true
        lists.clear()
      }
    }
  })
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const late = new Promise<null>((r) => (timer = setTimeout(() => r(null), timeoutMs)))
    const end = await Promise.race([c.ended, late])
    if (!end) {
      // (`kill` alone would leave the real Python behind the starter of a Python environment)
      const root = { pid: c.pid ?? 0, startedAt: c.startedAt, startedBy: c.startedBy, program: app.program, endedAt: null, own: true }
      const { clean } = await endTree([root], ['options', '--kind', kind], () => 'none', tools)
      if (!clean) c.kill()
      return { error: `${app.name} did not answer in time when it was asked for its saved choices.` }
    }
    if (end.notStarted !== undefined) return { error: `${app.name} could not be started. Repair it first.` }
    const means = ending('options', end.code ?? -1, end.last?.event ?? null, false)
    if (means === 'failed' && end.last) return { error: String(end.last.message) }
    if (means !== 'done') return { error: `${app.name} could not list its saved choices.` }
    if (tooMuch) return { error: `${app.name} listed more saved choices than can be shown.` }
    return { ok: Object.fromEntries(lists) }
  } finally {
    clearTimeout(timer)
    c.letGo()
  }
}
