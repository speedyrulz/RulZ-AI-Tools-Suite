// PreToolUse hook: asks the owner before a command rents or starts a vast.ai or SaladCloud machine, or trains, renders or
// measures on a GPU. It sees only the commands Claude runs: not a rental started in an app's own window, nor what a script
// does inside.
import { answer, programs, pythonRun, readInput } from './shell.mjs'

// Module -> true, or the subcommands that use the GPU.
const MODULES = {
  mqo: ['run', 'measure', 'calibrate', 'verify', 'depth'],
  'kit.generate': true,
  'torch.distributed.run': true,
  'accelerate.commands.launch': true
}
for (const m of ['train', 'loratest', 'scorecli', 'score_folders', 'probeworker', 'renderhelper']) MODULES[`rulztrainer.${m}`] = true
for (const m of ['train', 'race', 'tryit', 'prepare', 'renderhelper', 'renderpool']) MODULES[`rulzmusic.${m}`] = true
for (const m of ['train', 'prepare', 'bench_lengths', 'taskscores', 'helper']) MODULES[`rulzllm.${m}`] = true

const RENT = 'rents or starts a vast.ai machine, which costs money'
const SALAD = 'starts a SaladCloud machine, which costs money'
const RUN = 'starts work on a GPU'
const QUEUE = 'starts a run on a rented GPU'

function pythonReason(run) {
  if (run.args.some((a) => ['--help', '-h', '--dry-run'].includes(a))) return ''
  if (run.code !== undefined) return apiReason(run.code)
  const words = run.args.filter((a) => !a.startsWith('-'))
  const path = (run.script ?? '').replace(/\\/g, '/')
  const file = path.split('/').pop()
  if (file === 'rulz_remote.py' || file === 'rulz_fleet.py') {
    const at = run.args.findIndex((a) => ['start', 'test-start', 'continue', 'queue', 'ssh'].includes(a))
    const [verb, action] = [run.args[at], run.args[at + 1]]
    if (verb === 'ssh') return reason(run.args.slice(at + 1).filter((a) => a !== '--').join(' '))
    return ['start', 'test-start', 'continue'].includes(verb) || (verb === 'queue' && ['add', 'resume'].includes(action)) ? QUEUE : ''
  }
  if (/^(.*\.)?salad_trial(\.py)?$/.test(run.module ?? file)) return run.args.some((a) => /^--s/.test(a)) ? SALAD : '' // (argparse takes --spend cut short)
  if (/(^|\/)(spikes\/gpu\/[^/]+|scripts\/bench\w*)\.py$/.test(path)) return RUN
  // Video Upscaler's engine. Without a WanGP folder it can only look at videos.
  if (file === 'service.py' && run.args.some((a) => /^--wangp(=|$)/.test(a))) return RUN
  // rulztrainer/train.py is the module rulztrainer.train
  const module = run.module ?? path.replace(/\.py$/, '').split('/').slice(-2).join('.')
  const uses = Object.hasOwn(MODULES, module) && MODULES[module]
  return uses === true || (uses && uses.includes(words[0])) ? RUN : ''
}

// A direct call: PUT /asks/ID/ rents an offer, PUT /instances/ID/ with "running" starts a stopped machine.
function apiReason(text) {
  if (/\/asks\/[^\s'"]/.test(text) && /vast\.ai/.test(text)) return RENT
  // SaladCloud: a start, but also a new group that starts by itself, and replicas raised from 0. So every change but a stop.
  if (/api\.salad\.com/.test(text) && (/\/(re)?start\b/.test(text) || !/\/stop\b/.test(text)) && /\b(POST|PUT|PATCH)\b|\s(-d|--data\S*|--json|-body)\b/i.test(text)) return SALAD
  if (/vast\.ai\S*\/instances\//.test(text) && /\bPUT\b/i.test(text) && /running/.test(text)) return RENT
  return ''
}

/** Why the command needs the owner's yes, or ''. */
export function reason(command, powershell = false) {
  for (const p of programs(command, powershell)) {
    let why = ''
    const help = p.args.some((a) => a === '--help' || a === '-h')
    if (help) continue
    if (p.name === 'vastai') {
      const line = p.args.join(' ')
      if (/(^| )(create (instances?|endpoint|workergroup|autogroup|cluster)|launch instances?|start instances?)( |$)/.test(line)) why = RENT
    } else if (['curl', 'wget', 'invoke-restmethod', 'invoke-webrequest', 'irm', 'iwr'].includes(p.name)) {
      const line = p.args.join(' ')
      why = apiReason(line)
      if (!why && /:\d+\/prompt\b/.test(line) && /(-d|--data\S*|--json|post)( |=|$)/i.test(line)) why = 'queues a ComfyUI render on a GPU'
    } else if (['torchrun', 'deepspeed'].includes(p.name) || (p.name === 'accelerate' && p.args[0] === 'launch')) why = RUN
    else {
      const run = pythonRun(p)
      if (run) why = pythonReason(run)
    }
    if (why) return why
  }
  return ''
}

if (process.argv[2] === '--hook') {
  try {
    const input = await readInput()
    const why = reason(input.tool_input?.command ?? '', input.tool_name === 'PowerShell')
    if (why) answer('ask', `This command ${why}. Approve it only if the cost and time are clear to you.`)
  } catch (e) {
    answer('ask', `The GPU approval hook could not read this command (${e.message}). Check that it does not rent a machine or use a GPU.`)
  }
}
