// The command line of a Basalt server, and what its output says when it does not start.
//
// Options are named as in Basalt's data/flags.toml. `basalt serve` takes the server's own ([server]) and passes the
// engine's ([engine]) on as typed; an option the model does not have, or a value out of range, stops the start, so this
// file leaves out what cannot work and says so in the log.
import { BASALT_ADAPTER_ARCHS, BASALT_DRAFTERS, basaltAdapterBlock, basaltEffort, canDecensor, hasControlVector, hasLookup, isBasalt, kvOf, type BasaltGpu } from '@shared/basalt'
import { splitArgs } from '@shared/engineOptions'
import type { LoadConfig, ModelEntry } from '@shared/types'
import type { BasaltLaunch } from './runtime'

/** The cards a load uses, by the app's numbers, and a log line for each chosen one that is left out. */
export interface BasaltCards {
  main: number
  more: number[]
  notes: string[]
}

export interface BasaltArgsInput {
  launch: Pick<BasaltLaunch, 'flags' | 'gpus' | 'version'>
  model: ModelEntry
  config: LoadConfig
  port: number | string
  alias: string
  /** Null = the engine's own default. */
  contextLength: number | null
  /** The cards of this load; left out = worked out here (basaltCards). */
  gpus?: Pick<BasaltCards, 'main' | 'more'>
  /** The adapters of the load settings that were found, with their strengths. One with strength 0 is off. */
  adapters?: { name: string; path: string; scale: number }[]
  /** The decensor's map file is gone, so the decensor is left out instead of ending the start. */
  mapMissing?: boolean
}

const REMOTE_ONLY = 'The app always starts Basalt with --image-remote-only, so that nobody can read files of this PC through the API server. It cannot be changed.'

/** The options the app sets itself, or that would break its connection to the server. */
const REFUSED = new Map<string, string>([
  ['host', 'The server only listens on this PC, so --host cannot be changed.'],
  ['port', 'The app picks the port, so --port cannot be set.'],
  ['listen-fd', 'The app picks the port, so --listen-fd cannot be set.'],
  ['model', 'The app starts the model you load, so --model cannot be set.'],
  ['config', 'The load settings take the place of a Basalt config file, so --config cannot be used.'],
  ['alias', 'The model name is set by the app, so --alias cannot be used.'],
  ['api-key', "The app talks to the server without a key, so --api-key cannot be set. Set a key for the app's own API server instead."],
  ['api-key-file', "The app talks to the server without a key, so --api-key-file cannot be set. Set a key for the app's own API server instead."],
  ['health-loading', 'The app reads the loading progress through --health-loading, so it cannot be changed.'],
  ['lazy', 'The app loads and unloads the models, so --lazy cannot be used.'],
  ['engine-bin', 'The app starts the Basalt that is set in Settings, so --engine-bin cannot be used.'],
  ['mock-engine', 'The mock engine runs no model, so --mock-engine cannot be used.'],
  ['gpu', 'Choose the GPUs in the load settings: --gpu cannot be used in the extra arguments, because the app plans the memory for the GPUs chosen there.'],
  ['gpu-mode', 'Choose how the GPUs share the work in the load settings: --gpu-mode cannot be used in the extra arguments.'],
  ['max-context', 'Set the context length in the load settings: --max-context cannot be used in the extra arguments, because the app plans the memory for the length set there.'],
  ['kv', 'Choose the KV cache format in the load settings: --kv cannot be used in the extra arguments, because the app plans the memory for the format chosen there.'],
  ['image-remote-only', REMOTE_ONLY],
  ['no-image-remote-only', REMOTE_ONLY],
  [
    'adapter',
    'Choose the adapters and the decensor in the load settings: --adapter cannot be used in the extra arguments, because Basalt adds up every adapter without a name and the app passes its own.'
  ]
])

/** The architectures without batch slots: they refuse --max-running. */
const ONE_SLOT = new Set(['ernie55', 'glm5next', 'glm5-next'])
/** The architectures whose image encoder always runs inside the engine: they refuse --vision with a GPU number or `cpu`. */
const VISION_INSIDE = new Set(['deepseek41', 'gemma4', 'hy4flash', 'hy_v4_flash', 'inkling2', 'mistral5', 'museglimmer'])
/** The architecture whose packs carry more than one drafter: only it takes --drafter. */
const DRAFTER_ARCH = 'qwen4exp'

/** The pack's image encoder can run beside the engine, as a program of its own. */
export const encoderBeside = (model: ModelEntry): boolean => !!model.basalt?.vision && !VISION_INSIDE.has(model.info?.architecture ?? '')

/** What an image encoder of its own takes on the main card. The engine's memory plan knows nothing of it. */
export const encoderBytes = (model: ModelEntry, config: LoadConfig): number => (config.basalt.vision === 'gpu' && encoderBeside(model) ? (model.basalt?.visionBytes ?? 0) : 0)

/**
 * The load a run with several tasks at once asks for. Its context is that of all tasks together, as llama-server takes
 * it and splits it between them. With Basalt every request can use the whole context, so a Basalt model gets that of one.
 */
export const loadForTasks = <T extends { parallel: number; contextLength: number } | null>(model: Pick<ModelEntry, 'engine'>, load: T): T =>
  load && isBasalt(model) ? { ...load, contextLength: Math.round(load.contextLength / load.parallel) } : load

const cardName = (g: Pick<BasaltGpu, 'index' | 'name'>): string => `GPU${g.index} (${g.name})`

/**
 * The cards a load uses. The main card is the chosen one, else the first Basalt can run on, never simply GPU 0. Throws a
 * sentence when there is none, or when the chosen one cannot be the main card.
 */
export function basaltCards(gpus: readonly BasaltGpu[], config: LoadConfig): BasaltCards {
  const chosen = config.basalt.gpu
  const usable = gpus.find((g) => g.main)
  let main: number
  if (chosen !== null) {
    const card = gpus.find((g) => g.index === chosen)
    if (gpus.length && !card) throw new Error(`GPU${chosen}, the main GPU in the load settings, is not there. Choose another one.`)
    if (card && !card.main) {
      throw new Error(
        `${cardName(card)} cannot be the main GPU of a Basalt model: Basalt needs an RTX 50-series (Blackwell) card there. ` +
          (usable ? `Choose ${cardName(usable)} in the load settings.` : 'It found none in this PC.')
      )
    }
    main = chosen
  } else {
    if (!usable) throw new Error('Basalt found no GPU it can run on. It needs an RTX 50-series (Blackwell) card.')
    main = usable.index
  }
  const notes: string[] = []
  const more: number[] = []
  for (const index of new Set(config.basalt.moreGpus)) {
    if (index === main) continue
    if (gpus.length && !gpus.some((g) => g.index === index)) notes.push(`[option skipped] GPU${index} as a helper: it is not there`)
    else more.push(index)
  }
  return { main, more, notes }
}

/** Throws the sentence for the first extra argument the app does not allow. */
function checkExtraArgs(text: string): void {
  for (const token of splitArgs(text)) {
    if (!token.startsWith('--')) continue
    const why = REFUSED.get(token.slice(2).split('=')[0])
    if (why) throw new Error(why)
  }
}

const finite = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)

/** The extra arguments name this option themselves (they come last, so theirs would count). */
const extraHas = (text: string, flag: string): boolean => splitArgs(text).some((t) => t === `--${flag}` || t.startsWith(`--${flag}=`))

/**
 * What a load passes to `basalt serve`, and the log lines about what was left out or changed. Throws a sentence for
 * settings that cannot work: a main card Basalt cannot run on, adapters it cannot load, refused extra arguments.
 */
export function buildBasaltArgs({ launch, model, config, port, alias, contextLength, gpus, adapters = [], mapMissing = false }: BasaltArgsInput): { args: string[]; notes: string[] } {
  const c = config.basalt
  const arch = model.info?.architecture
  const cards = gpus ? { ...gpus, notes: [] } : basaltCards(launch.gpus, config)
  checkExtraArgs(config.extraArgs)
  const notes = [...cards.notes]
  const args = ['serve', '--model', model.path, '--alias', alias, '--host', '127.0.0.1', '--port', String(port)]
  const skip = (what: string, why: string): void => void notes.push(`[option skipped] ${what}: ${why}`)
  const has = (flag: string): boolean => launch.flags === null || launch.flags.has(flag)
  const add = (flag: string, value?: string | number): void => {
    if (has(flag)) args.push(`--${flag}`, ...(value === undefined ? [] : [String(value)]))
    else skip(`--${flag}`, `Basalt ${launch.version ?? 'of this version'} does not have it`)
  }

  args.push('--gpu', [cards.main, ...cards.more].join(','))
  // A mode with one card is refused, and so are several cards without one.
  if (cards.more.length) args.push('--gpu-mode', c.gpuMode)
  if (contextLength !== null) add('max-context', Math.max(1, Math.round(contextLength)))
  const kv = kvOf(arch, c.kv)
  if (kv) add('kv', kv)
  const parallel = Math.max(1, Math.round(config.parallel || 1))
  if (parallel > 1) {
    if (arch && ONE_SLOT.has(arch)) skip('Parallel requests', 'Basalt answers one request at a time with this model')
    else add('max-running', Math.min(64, parallel))
  }

  if (c.drafter === 'off') {
    // 0 = no speculation; without the option the pack's drafter runs.
    add('spec', 0)
  } else {
    if (c.drafter !== 'auto') {
      const what = `Drafter ${BASALT_DRAFTERS[c.drafter]}`
      if (arch !== DRAFTER_ARCH) skip(what, "this model has one drafter, so the pack's own is used")
      else if (model.basalt && !model.basalt.drafters.includes(c.drafter)) skip(what, "this pack does not have it, so the pack's best is used")
      else add('drafter', c.drafter)
    }
    if (finite(c.draftWindow)) add('spec', Math.min(32, Math.max(2, Math.round(c.draftWindow))))
    // Faster repeated text is Basalt's prompt lookup, on unless --suffix-draft 0. A model without it has nothing to turn off.
    if (!c.suffixDraft && hasLookup(arch)) {
      const what = 'Faster repeated text'
      if (extraHas(config.extraArgs, 'suffix-draft')) skip(what, 'the extra argument --suffix-draft decides')
      else if (!has('suffix-draft')) skip(what, `Basalt ${launch.version ?? 'of this version'} cannot turn it off`)
      else args.push('--suffix-draft', '0')
    }
  }

  if (model.basalt?.vision) {
    if ((c.vision === 'gpu' || c.vision === 'cpu') && !encoderBeside(model)) {
      skip(`Image encoder ${c.vision === 'cpu' ? 'on the CPU' : 'always on the GPU'}`, 'this model reads images inside the engine, on the GPU and only while there is one to read')
      add('vision', 'dynamic')
    } else if (c.vision === 'gpu') {
      // Unlike --gpu, which counts the cards in the app's order, this is nvidia-smi's number of the card.
      add('vision', launch.gpus.find((g) => g.index === cards.main)?.smi ?? cards.main)
    } else add('vision', c.vision)
  }

  if (finite(c.vramReserveMiB)) add('vram-reserve-mib', Math.max(0, Math.round(c.vramReserveMiB)))
  if (finite(c.ramReserveMiB)) add('ram-reserve-mib', Math.max(0, Math.round(c.ramReserveMiB)))
  if (finite(c.expertRamGiB) && c.expertRamGiB > 0) add('resident-budget-gib', c.expertRamGiB)
  if (c.conversationCacheMiB > 0) add('conversation-cache-mib', Math.round(c.conversationCacheMiB))

  // What stops every kind of adapter, a control vector included, in Basalt's own load path: the KV format, the context,
  // how the GPUs share the work, and a couple of extra arguments.
  const adapterBlock = basaltAdapterBlock(arch, { gpuMode: c.gpuMode, moreGpus: cards.more.length, kv, contextLength, extraArgs: config.extraArgs })

  const adaptersOn = adapters.filter((a) => a.scale !== 0)
  if (adaptersOn.length) {
    const off = `Switch ${adaptersOn.length > 1 ? 'the adapters' : 'the adapter'} off in the load settings`
    if (!has('adapter')) throw new Error(`Basalt ${launch.version ?? 'of this version'} cannot load LoRA adapters. ${off}.`)
    if (!arch || !BASALT_ADAPTER_ARCHS.includes(arch)) throw new Error(`Basalt cannot load LoRA adapters for this kind of model${arch ? ` (${arch})` : ''}. ${off}.`)
    if (adapterBlock) throw new Error(`${adapterBlock}. ${off}, or change that setting.`)
    // Without a name an adapter applies to every request, and several without one are added up.
    for (const a of adaptersOn) args.push('--adapter', `${a.path},scale=${a.scale}`)
  }

  // The decensor. A refusal map is a llama.cpp control vector, and Basalt removes a control vector's direction from the
  // residual stream with mode=project: the same thing llama.cpp's --decensor does. It has no name, so it is always on.
  // Basalt works no map out itself, so only a map file made for this model works here, not 'auto'.
  if (config.decensor !== 'off') {
    const what = 'Decensor'
    const file = (config.decensorFile ?? '').trim()
    if (!has('adapter')) skip(what, `Basalt ${launch.version ?? 'of this version'} cannot load control vectors`)
    else if (!hasControlVector(arch)) skip(what, `Basalt has no control vector for this kind of model${arch ? ` (${arch})` : ''}`)
    // Basalt steers it, but every map is made by llama.cpp, which cannot read this model at all.
    else if (!canDecensor(arch)) skip(what, `no llama.cpp build can make a refusal map for this kind of model${arch ? ` (${arch})` : ''}`)
    else if (adapterBlock) skip(what, adapterBlock.replace(/^Basalt loads none/, 'Basalt loads no control vector'))
    else if (config.decensor === 'auto') skip(what, 'Basalt cannot work a map out itself, so choose a map file made for this model')
    else if (!file) skip(what, 'no map file is chosen')
    else if (!/\.gguf$/i.test(file)) skip(what, 'the map file is not a .gguf file')
    else if (mapMissing) skip(what, 'the map file was not found')
    else args.push('--adapter', `${file},mode=project,scale=${config.decensorStrength}`)
  }

  // What makes it a server for this app: 503 while it loads, llama-server's max_tokens rule, the samplers and grammars the
  // app's requests may use, and no file with token counts.
  add('health-loading', '503')
  add('fit-max-tokens')
  add('more-samplers', 'on')
  add('gbnf-grammar', 'on')
  add('totals-file', 'none')
  // Basalt reads files and web pages that a request names for programs on this PC, and through the app's API server a
  // request of another computer or of a web page looks like one of those. With this only `data:` URLs are read.
  if (!has('image-remote-only')) {
    throw new Error(`Basalt ${launch.version ?? 'of this version'} is too old: requests could read files of this PC through it. Update Basalt, then load the model again.`)
  }
  args.push('--image-remote-only')

  if (config.thinking === 'off' || config.thinkingBudget === 0) {
    // A budget of 0 is "no thinking" in the app and "no limit" in Basalt.
    add('reasoning-effort', 'none')
  } else {
    // Thinking 'on' needs nothing: Basalt's models think unless they are told not to.
    const effort = basaltEffort(config.reasoningEffort)
    if (effort) add('reasoning-effort', effort)
    if (finite(config.thinkingBudget) && config.thinkingBudget > 0) add('reasoning-budget-tokens', Math.round(config.thinkingBudget))
  }

  // The model's sampling defaults, for API requests that leave a value out. Basalt does not start with one out of its range.
  const s = config.sampling
  const sampling = (flag: string, v: number | null, ok: (v: number) => boolean, takes: string): void => {
    if (!finite(v)) return
    if (ok(v)) add(flag, v)
    else skip(`--${flag} ${v}`, `Basalt takes ${takes}`)
  }
  const share = (v: number): boolean => v >= 0 && v <= 1
  const xtc = finite(s.xtcProbability) && s.xtcProbability > 0 && !(finite(s.xtcThreshold) && s.xtcThreshold > 0.5)
  let topK = finite(s.topK) ? Math.round(s.topK) : null
  if (xtc && topK !== null && (topK < 1 || topK > 64)) {
    topK = 64
    notes.push('[option changed] --top-k 64: with XTC on, Basalt looks at the 64 likeliest tokens at most')
  }
  sampling('temperature', s.temperature, (v) => v >= 0, '0 or more')
  sampling('top-k', topK, (v) => v >= -1, '0 (off) or more')
  sampling('top-p', s.topP, (v) => v > 0 && v <= 1, 'more than 0, up to 1')
  sampling('min-p', s.minP, share, '0 to 1')
  sampling('repetition-penalty', s.repeatPenalty, (v) => v > 0, 'more than 0')
  sampling('presence-penalty', s.presencePenalty, () => true, 'any number')
  // A threshold above 0.5 switches XTC off in llama.cpp; Basalt has no such value, so then nothing is passed.
  if (xtc) {
    sampling('xtc-probability', s.xtcProbability, share, '0 to 1')
    sampling('xtc-threshold', s.xtcThreshold, (v) => v >= 0, '0 to 0.5')
  }
  if (finite(s.dryMultiplier) && s.dryMultiplier > 0) skip('DRY', 'Basalt does not have it')
  // A negative seed means a random one.
  if (finite(config.seed) && config.seed >= 0) add('seed', Math.round(config.seed))

  args.push(...splitArgs(config.extraArgs))
  return { args, notes }
}

// ---------- Why it did not start ----------

/** "MM-DD HH:MM:SS " before the lines of Basalt's own log file, which its error lines can quote. */
const STAMP = /^\d\d-\d\d \d\d:\d\d:\d\d /
const SERVER_ERROR = /^\[server\] error: (.+)$/
const DID_NOT_LOAD = /^\[server\] error: .*? did not load: (.+)$/
const NONE_PASSED = /^no model passed its checks/
/** The checks before the start ("basalt serve: error: ...") and refused options ("server.py: error: ..."). */
const CHECK_ERROR = /^(?:basalt serve|basalt|server\.py): error: (.+)$/
/** Lines of the engine itself: "basalt load: error: ...". */
const ENGINE_ERROR = /^basalt [\w .-]+: error: (.+)$/

/** What helps, by what the reason says. The first that matches counts, so the special ones come first. */
const ADVICE: [RegExp, string][] = [
  [/commit charge|page file/i, 'Windows is short of memory it can promise: make the page file larger (at least the size of the GPU memory) or close other programs.'],
  [/host refused an allocation|not enough RAM|RAM floor|page-locked|--ram-reserve-mib/i, 'There is not enough free RAM: close other programs, or lower the RAM for the experts in the load settings.'],
  [
    /out of (?:device )?memory|not enough (?:free )?(?:device memory|VRAM)|too little free VRAM|(?:do|does) not fit|its KV leaves|expert[- ]cache.*(?:no room|slots)|--vram-reserve-mib/i,
    'There is not enough free GPU memory: set a shorter context length, a smaller KV cache format or fewer parallel requests, or unload other models and close programs that use the GPU.'
  ],
  [/port \d+\b.*(?:in use|not free)/i, 'Another program took the port. Load the model again.'],
  [/file not found|no such file/i, 'Check that the model file is still there, and scan the models folder again.'],
  [/\.basalt version|this build reads versions/i, 'The pack was made for another version of Basalt. Update Basalt in Settings, or download the pack again.'],
  [/cublas|uv sync|Python environment|Python \(/i, 'Press Set up in Settings, under Basalt.'],
  [/NVIDIA driver/i, 'Update the NVIDIA driver.'],
  [/main card must be|no Blackwell GPU|no GPU is visible/i, 'Choose an RTX 50-series (Blackwell) card as the main GPU in the load settings.'],
  [/is not an engine flag|unrecognized arguments|^argument --|is for [\w, ]+, which this engine build left out/i, 'Check the extra arguments in the load settings.'],
  // Basalt checks some of these itself only once the pack is open, so the app cannot leave the adapter out beforehand.
  [/^--adapter\b|takes? no adapter\b/i, 'Switch the decensor and the adapters off in the load settings, or change the setting this line names, then load the model again.']
]

const all = (lines: readonly string[], re: RegExp): string[] => [...new Set(lines.flatMap((l) => re.exec(l)?.[1]?.trim() ?? []))]

/** A reason in Basalt's words, with what to do about it where that is known. */
export function withAdvice(reason: string): string {
  const advice = ADVICE.find(([re]) => re.test(reason))?.[1]
  return advice ? `${reason}\n${advice}` : reason
}

/** The reason in Basalt's own words, or null when its output names none. */
export function basaltReason(log: readonly string[]): string | null {
  const lines = log.map((l) => l.trim().replace(STAMP, ''))
  // The load's own failure says most; then why the pack or the settings were refused; then the checks before the start.
  const loads = all(lines, DID_NOT_LOAD)
  if (loads.length) return loads.at(-1)!
  const server = all(lines, SERVER_ERROR)
  const named = server.filter((l) => !NONE_PASSED.test(l))
  if (named.length) return named.join('\n')
  const checks = all(lines, CHECK_ERROR)
  if (checks.length) return checks.join('\n')
  const engine = all(lines, ENGINE_ERROR)
  if (engine.length) return engine.slice(-3).join('\n')
  return server[0] ?? null
}

/** Explains the exit codes of Windows that come with no output. */
function basaltExitCode(code: number | null): string | null {
  switch (code === null ? null : code >>> 0) {
    case 0xc0000135:
      return 'A file Basalt needs could not be found (Windows error 0xC0000135). Press Set up in Settings, under Basalt.'
    case 0xc0000139:
      return 'A DLL loaded by Basalt is the wrong version (Windows error 0xC0000139).'
    case 0xc000007b:
      return 'A DLL loaded by Basalt is the wrong architecture (Windows error 0xC000007B).'
    case 0xc0000005:
      return 'Basalt crashed (access violation, 0xC0000005).'
    default:
      return null
  }
}

/** Why a Basalt server ended before the model was loaded, with what to do about it where that is known. */
export function basaltFailure(log: readonly string[], exitCode: number | null, name: string): string {
  const reason = basaltReason(log)
  if (reason) return `Basalt could not load ${name}: ${withAdvice(reason)}`
  const code = exitCode === null ? '' : ` (code ${exitCode})`
  // The command line and the app's own notes are no output of Basalt.
  const tail = log.filter((l) => !/^\$ |^\[(?:option|adapter|process|memory)\b/.test(l)).slice(-6)
  const detail = basaltExitCode(exitCode) ?? (tail.length ? tail.join('\n') : 'It said nothing about why.')
  return `Basalt ended while loading ${name}${code}.\n${detail}`
}
