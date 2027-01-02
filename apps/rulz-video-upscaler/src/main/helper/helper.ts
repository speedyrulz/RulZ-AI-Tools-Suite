// The helper (docs/helper.md): a talk with a language model the person chose, which works the app through Commands.run and nothing else.
// What is sent, to whom, and what needs a click is decided here and never by the model.
import { join } from 'node:path'
import { COMMANDS, type CommandArgs, type CommandName, type FacesView, type ProjectView, type StatusView } from '@shared/commands'
import { HELPER_MOST, type HelperCard, type HelperEntry, type HelperSetup, type HelperState } from '@shared/helper'
import type { Answer, AppState, Job, Mode } from '@shared/types'
import { downloadText, NO_TAOMATE_HERE, type Commands } from '../commands'
import type { EngineControl } from '../engine/control'
import { answer, sentence, UserError } from '../errors'
import type { AppStore } from '../store'
import { Ended, HelperClient, TooLong, TooMany, type Answered, type ClientLimits, type Target } from './client'
import { HelperKey, type SafeStorage } from './key'
import { messagesFor, type ToolCall, type Turn } from './memory'
import { cloudOf } from './place'
import { OTHER_FILE, PROMPT } from './prompt'
import { addressOf, change, checkPatch, HelperSetupFile, NAMES, NOT_SET } from './setup'
import { readCall, TOOLS } from './tools'
import { forModel, MOST, refusalForModel } from './view'

export interface HelperLimits extends ClientLimits {
  /** Requests to the model, and commands, for one message of the person. */
  rounds: number
  commands: number
  /** Words go to the window at most this often. */
  writeMs: number
  /** Before a server that wants a break is asked again, when it does not say how long. */
  breakMs: number
}
const LIMITS = { rounds: 12, commands: 40, writeMs: 150, breakMs: 5000 }

export interface HelperDeps {
  store: AppStore
  dataDir: string
  commands: Pick<Commands, 'run' | 'closing'>
  engine: Pick<EngineControl, 'release'>
  /** Throws a sentence when a render could not start now. */
  checkStart: () => void
  /** A render is there or about to end. */
  rendering: () => boolean
  stopFollowing: () => void
  /** For a server on this PC or in the own network: past every proxy. */
  near: typeof fetch
  online: typeof fetch
  safeStorage: SafeStorage
  limits?: Partial<HelperLimits>
}

/** Letters of the talk that go along with a message, and how many when that was too much for the model. */
const ROOM = { near: 9000, online: 30_000, less: 4000 }
/** A context that the rules, the tools, a talk and an answer fit into, in tokens. */
const GOOD_CONTEXT = 8192
/** Of a smaller one this much is for the rules, the tools and the answer. A token of the talk has about 2.5 letters. */
const FIXED = 3400
/** A break longer than this is for the person to decide. */
const LONGEST_BREAK = 30_000
const BREAKS = 2
/** Rounds in a row in which the model did nothing but write commands wrong. */
const WRONG_ROUNDS = 4
/** Letters a model may write beside its commands. What is longer are thoughts that were meant for nobody. */
const BESIDE = 400
const MAX_ENTRIES = 300
const MAX_ANSWER = 2000

const OVER: readonly Job['state'][] = ['done', 'stopped', 'error']
const isRendering = ({ job }: Pick<AppState, 'job'>): boolean => job !== null && !OVER.includes(job.state)
/** Real skin is made on the processor, so a model on the same PC is not in its way. */
const usesCard = (job: Job | null): boolean => job?.mode !== 'skin'
const turnOf = (now: AppState): number | null => now.source?.turn ?? null

const RENDERING = 'A render is running. The model would need the same graphics card, so the helper waits until it is finished.'
const OTHER = 'The file was closed or another one was opened, so the helper stopped. What it changed before stays.'
const NO_FILE = 'No video or picture is open. Only the person can open one, in the window.'
const STOPPED = 'You stopped the helper, so nothing was started.'
const WITHDRAWN = 'The helper was stopped before this, so it was not done.'
const NO_ANSWER = 'The model gave no answer. Try again, or choose another model.'
const NO_WORDS = 'The model said nothing more. What it changed stands above. Look whether that is all you wanted.'
const UNCHANGED = 'Nothing was changed.'
/** In place of words of the model, when its work is done. */
const DONE = 'Done.'
const CLOUD = {
  ollama: 'This model runs on the servers of Ollama on the internet, not on this PC. Choose another one, or choose Another server with https://ollama.com/v1, where you can agree to that.',
  openrouter: 'This model runs at OpenRouter on the internet, not on this PC. Choose another one, or choose OpenRouter as the server, where you can agree to that.'
}
/** For the model: the person pressed Stop, and whoever waited for the answer is gone. */
const CUT_OFF = '{"note":"The person pressed Stop while this was being done. Use show to see what became of it."}'
const CHANGED = 'The setup was changed after the question, so nothing was started.'
/** These say something without an open file. */
const WITHOUT_FILE: readonly CommandName[] = ['status', 'results', 'stop']
/** These change nothing, and their sentences do not say so. */
const LOOKS: readonly CommandName[] = ['show', 'status', 'faces', 'results']
/** What a model wanted and may not do. */
const NOT_FOR_IT: Partial<Record<CommandName, string>> = { open: 'open a file', close: 'close the file', 'box-photo': 'give a box a photo', 'save-project': 'save a project file', release: 'take the models out of the memory', quit: 'close the app' }
const MODES: Record<Mode, string> = { upscale: 'Upscale', objects: 'Refine objects', hdr: 'HDR', taomate: 'TaoMate', skin: 'Real skin' }

export const NO_HELPER: HelperState = { setup: NOT_SET, place: null, hasKey: false, models: null, looking: false, busy: null, talk: [], card: null, problem: null }

/** One message of the person, until its end. */
interface Work {
  stop: AbortController
  /** The file that was open when it was sent. */
  file: number | null
  turn: Turn
  commands: number
  /** What the person said no to. It is not asked again for the same message. */
  declined: Set<CommandName>
  /** A start is on its way: its own render and its own checks do not end the request. */
  starting: boolean
  /** Rounds in a row with wrong commands only. */
  wrong: number
  /** It is known how much the model takes in. The person can change that in Ollama between two messages. */
  measured: boolean
  /** It is known that the model does not run somewhere else than its server. */
  here: boolean
}

/** Omit for each kind of entry by itself. */
type Fresh<T = HelperEntry> = T extends HelperEntry ? Omit<T, 'id'> : never

interface Asked {
  card: number
  done: (yes: boolean) => void
}

export class Helper {
  private readonly setup: HelperSetupFile
  private readonly key: HelperKey
  private readonly client: HelperClient
  private readonly limits: typeof LIMITS
  /** What the model is reminded of. */
  private turns: Turn[] = []
  /** The file of the last message. undefined: there was none yet. */
  private lastFile: number | null | undefined
  private work: Work | null = null
  private asked: Asked | null = null
  private looking: AbortController | null = null
  private count = 0
  private closed = false
  /** How much the model in Ollama takes in at once. null: nobody knows yet. */
  private context: number | null = null
  /** The command that is carried out now was stopped, and the face it may still begin to follow is wanted by nobody. */
  private unwanted = false
  /** The person was told once that this is little. */
  private told = false
  /** Models that may still be in the graphics memory, because Ollama was asked with them. */
  private onCard: Pick<HelperSetup, 'server' | 'url' | 'model'>[] = []

  constructor(private readonly d: HelperDeps) {
    this.setup = new HelperSetupFile(join(d.dataDir, 'helper.json'))
    this.key = new HelperKey(join(d.dataDir, 'helper-key.json'), d.safeStorage)
    this.client = new HelperClient({ near: d.near, online: d.online, scrub: (text) => this.key.scrub(text), limits: d.limits })
    this.limits = { ...LIMITS, ...d.limits }
    d.store.follows = (now) => this.follow(now)
    this.showSetup()
  }

  // ---------- the state ----------

  private get state(): HelperState {
    return this.d.store.get().helper
  }

  private set(more: Partial<HelperState>): void {
    this.d.store.update({ helper: { ...this.state, ...more } })
  }

  private showSetup(more: Partial<HelperState> = {}): void {
    const setup = this.setup.get()
    const address = addressOf(setup)
    this.set({ setup, place: address?.place ?? null, hasKey: address !== null && this.key.for(address.origin) !== null, ...more })
  }

  /** Comes with every change of the app. */
  private follow(now: AppState): Partial<AppState> | null {
    const { work } = this
    if (this.unwanted && now.source?.following) queueMicrotask(() => this.unwanted && this.d.stopFollowing())
    if (work && !work.starting) {
      const why = turnOf(now) !== work.file ? OTHER : isRendering(now) && usesCard(now.job) && this.setup.get().sharesCard ? RENDERING : null
      // Not in the middle of somebody else's change.
      if (why) queueMicrotask(() => this.work === work && !work.starting && this.end(why, 'info'))
    }
    const problem = this.problem(isRendering(now) && usesCard(now.job))
    return JSON.stringify(problem) === JSON.stringify(now.helper.problem) ? null : { helper: { ...now.helper, problem } }
  }

  /** A render uses the graphics card, or is about to end. */
  private get cardTaken(): boolean {
    return this.d.rendering() && usesCard(this.d.store.get().job)
  }

  /** Why nothing can be sent now. `rendering`: with the graphics card. */
  private problem(rendering: boolean): HelperState['problem'] {
    const setup = this.setup.get()
    const address = addressOf(setup)
    if (!setup.server) return { text: 'Choose first which language model helps you. The app brings none.', fix: 'setup' }
    if (!address) return { text: 'Put in the address of the server first.', fix: 'setup' }
    if (address.place === 'online' && setup.agreed !== address.origin) return { text: `${new URL(address.url).host} is on the internet. Agree first that the app sends it your words and the setup of the file.`, fix: 'agree' }
    if (setup.server === 'openrouter' && !this.key.for(address.origin)) return { text: 'OpenRouter needs a key. Put yours in first.', fix: 'key' }
    if (!setup.model) return { text: 'Choose a model first.', fix: 'setup' }
    const cloud = address.place === 'online' ? null : cloudOf(setup.server, setup.model)
    if (cloud) return { text: CLOUD[cloud], fix: 'setup' }
    if (rendering && setup.sharesCard) return { text: RENDERING, fix: null }
    return null
  }

  private add(entry: Fresh): number {
    const id = ++this.count
    this.set({ talk: [...this.state.talk, { ...entry, id } as HelperEntry].slice(-MAX_ENTRIES) })
    return id
  }

  /** Nothing when the talk is gone meanwhile. */
  private alter(id: number, more: Partial<HelperEntry>): void {
    if (!this.state.talk.some((e) => e.id === id)) return
    this.set({ talk: this.state.talk.map((e) => (e.id === id ? ({ ...e, ...more } as HelperEntry) : e)) })
  }

  /** Since the newest message of the person no step stands in the talk that did something, or says why not. */
  private get onlyLooked(): boolean {
    const { talk } = this.state
    return talk.slice(talk.findLastIndex((e) => e.kind === 'person') + 1).every((e) => e.kind !== 'step' || LOOKS.includes(e.cmd))
  }

  private drop(id: number | null): void {
    if (id !== null) this.set({ talk: this.state.talk.filter((e) => e.id !== id) })
  }

  // ---------- the server ----------

  /** Where to send something, looked at anew before each request. Throws when it may not be sent. */
  private target({ server, url }: Pick<HelperSetup, 'server' | 'url'> = this.setup.get()): Target {
    const { agreed } = this.setup.get()
    const address = addressOf({ server, url })
    if (this.closed || this.d.commands.closing) throw new UserError('The app is closing.')
    if (!server || !address) throw new UserError('Choose a server first.')
    if (address.place === 'online' && (agreed !== address.origin || !address.url.startsWith('https://'))) throw new UserError(`Nothing was sent: you did not agree yet that the app sends something to ${new URL(address.url).host}.`)
    return { ...address, name: server === 'other' ? NAMES.other : NAMES[server], server, isOllama: server === 'ollama', isOpenRouter: server === 'openrouter', key: this.key.for(address.origin) }
  }

  async change(given: unknown): Promise<void> {
    const patch = checkPatch(given)
    if (!patch) throw new UserError('This call is not valid.')
    const before = this.setup.get()
    const next = change(before, patch, this.setup.kept)
    if (JSON.stringify(next) === JSON.stringify(before)) return
    const moved = addressOf(before)?.origin !== addressOf(next)?.origin || before.server !== next.server
    if (moved || next.url !== before.url || next.model !== before.model) this.end(null)
    if (moved || next.url !== before.url) this.looking?.abort()
    if (moved || next.model !== before.model) [this.context, this.told] = [null, false]
    const written = this.setup.set(next)
    // What was said to one server is not passed on to another one.
    if (moved && this.turns.length > 0) {
      this.forgetTurns()
      this.add({ kind: 'note', tone: 'info', text: 'Another server was chosen. It does not know what was said before.' })
    }
    this.showSetup(moved || next.url !== before.url ? { models: null, looking: false } : {})
    await written
  }

  async setKey(given: unknown): Promise<void> {
    if (given !== null && typeof given !== 'string') throw new UserError('This call is not valid.')
    const address = addressOf(this.setup.get())
    try {
      if (!address) throw new UserError('Choose a server first. A key belongs to one server.')
      if (given === null) await this.key.forget(address.origin)
      else await this.key.set(address.origin, given)
    } finally {
      this.showSetup()
    }
  }

  async agree(given: unknown): Promise<void> {
    const setup = this.setup.get()
    const address = addressOf(setup)
    if (typeof given !== 'string' || !address || address.place !== 'online' || address.origin !== given) throw new UserError('Another server is set by now. Look at it, then agree again.')
    const written = this.setup.set({ ...setup, agreed: address.origin })
    this.showSetup()
    await written
  }

  async look(): Promise<void> {
    const target = this.target()
    this.looking?.abort()
    const mine = new AbortController()
    this.looking = mine
    this.set({ looking: true })
    try {
      const models = await this.client.models(target, mine.signal)
      if (this.looking === mine) this.set({ models })
      if (this.looking === mine && models.length === 0) throw new UserError(`${target.name} has no model that can be used. Load or download one there, then look again.`)
    } catch (e) {
      if (!(e instanceof Ended)) throw e
    } finally {
      if (this.looking === mine) {
        this.looking = null
        this.set({ looking: false })
      }
    }
  }

  // ---------- the talk ----------

  send(given: unknown): void {
    const text = typeof given === 'string' ? given.trim() : ''
    if (!text) throw new UserError('Write first what you want.')
    if (text.length > HELPER_MOST) throw new UserError(`This is too long. The helper takes ${HELPER_MOST} letters at once.`)
    if (this.work) throw new UserError('The helper is still busy. Wait for it, or press Stop.')
    const problem = this.problem(this.cardTaken)
    if (problem) throw new UserError(problem.text)
    this.target()
    const words = this.key.scrub(text)
    const file = turnOf(this.d.store.get())
    const moved = this.lastFile !== undefined && this.lastFile !== file
    this.lastFile = file
    const turn: Turn = { asked: moved ? OTHER_FILE + words : words, rounds: [], answer: null }
    // Older ones would not go along any more.
    this.turns = [...this.turns, turn].slice(-50)
    const work: Work = { stop: new AbortController(), file, turn, commands: 0, declined: new Set(), starting: false, wrong: 0, measured: false, here: false }
    this.work = work
    this.add({ kind: 'person', text: words })
    this.set({ busy: 'thinking' })
    void this.carryOn(work).then(
      () => this.work === work && this.end(null),
      (e: unknown) => {
        if (this.work !== work || e instanceof Ended) return
        if (!(e instanceof UserError)) console.error('RulZ Video Upscaler: the helper:', this.key.scrub(e instanceof Error ? (e.stack ?? e.message) : String(e)))
        this.end(e instanceof UserError ? e.message : `Something unexpected went wrong. ${sentence(e)}`, 'error')
      }
    )
  }

  /** Ends the request that runs. What was changed stays. */
  private end(note: string | null, tone: 'info' | 'error' = 'info'): void {
    const { work } = this
    if (!work) return
    this.work = null
    this.asked = null
    work.stop.abort()
    this.set({ busy: null, card: null })
    if (note) this.add({ kind: 'note', tone, text: this.key.scrub(note) })
  }

  stop(): void {
    this.end(null)
  }

  /** Nothing of the talk is left. */
  fresh(): void {
    this.end(null)
    this.forgetTurns()
    this.set({ talk: [] })
  }

  private forgetTurns(): void {
    this.turns = []
    this.lastFile = undefined
  }

  click(card: unknown, yes: unknown): void {
    if (!Number.isSafeInteger(card) || typeof yes !== 'boolean') throw new UserError('This call is not valid.')
    const { asked } = this
    if (!asked || asked.card !== card) throw new UserError('This question is not open any more.')
    asked.done(yes)
  }

  /** Ends the request and waits for the files. */
  async close(): Promise<void> {
    this.closed = true
    this.end(null)
    this.looking?.abort()
    await Promise.all([this.setup.idle(), this.key.idle()])
  }

  // ---------- the rounds ----------

  private async carryOn(work: Work): Promise<void> {
    let silent = false
    for (let round = 0; ; round++) {
      if (round >= this.limits.rounds) return this.end(`The helper took ${this.limits.rounds} steps of thought for this message and waits now. Write "go on" when it should.`)
      this.set({ busy: 'thinking' })
      const { text, calls } = await this.think(work)
      const changed = (work.turn.changes?.length ?? 0) > 0
      // Small models think, or look at the setup, and then forget to answer. The next time they mostly do. After a change they may be done.
      if (calls.length === 0 && !text && !changed && !silent) {
        silent = true
        continue
      }
      if (calls.length === 0) {
        work.turn.answer = text.slice(0, MAX_ANSWER) || (changed ? DONE : null)
        if (!text) this.end(changed ? NO_WORDS : NO_ANSWER)
        // Models claim changes they did not make. Here no sentence of the app says it.
        else if (this.onlyLooked) this.end(UNCHANGED)
        return
      }
      silent = false
      this.set({ busy: 'working' })
      const answers: string[] = []
      work.turn.rounds.push({ text: text.slice(0, MAX_ANSWER), calls, answers })
      let wrong = 0
      for (const [i, call] of calls.entries()) {
        if (work.commands >= this.limits.commands) return this.end(`The helper used ${this.limits.commands} commands for this message and waits now. Write "go on" when it should.`)
        work.commands++
        const at = answers.push(CUT_OFF) - 1
        const { answer: said, over, isWrong } = await this.carryOut(work, call, calls.slice(0, i))
        answers[at] = said
        if (over) {
          // Without it the next message would say that this one was broken off.
          work.turn.answer = DONE
          return
        }
        if (isWrong) wrong++
      }
      work.wrong = wrong === calls.length ? work.wrong + 1 : 0
      // Nothing of this is seen in the talk, so it would look as if the helper hangs.
      if (work.wrong >= WRONG_ROUNDS) return this.end('The model wrote its commands wrong several times in a row, so the helper stopped. Say it in simpler words, or choose a larger model.')
    }
  }

  /** Whether the request still goes on. */
  private mustGoOn(work: Work): void {
    if (this.work !== work || work.stop.signal.aborted) throw new Ended()
    const now = this.d.store.get()
    if (turnOf(now) !== work.file) throw new UserError(OTHER)
    if (this.d.commands.closing) throw new UserError('The app is closing.')
  }

  private async think(work: Work): Promise<Answered> {
    const { signal } = work.stop
    for (let less = false, breaks = 0; ; ) {
      const { model, sharesCard } = this.setup.get()
      this.mustGoOn(work)
      if (sharesCard) await orEnded(this.freeCard(), signal)
      // The card was waited for.
      this.mustGoOn(work)
      if (sharesCard && this.cardTaken) throw new UserError(RENDERING)
      const target = this.target()
      if (target.place !== 'online' && !work.here) {
        // The name does not tell it: in Ollama a model can be copied under any name.
        if (await this.client.runsElsewhere(target, model, signal)) throw new UserError(CLOUD.ollama)
        this.mustGoOn(work)
        work.here = true
      }
      await this.lookAtContext(work, target, model, signal)
      const room = Math.min(less ? ROOM.less : target.place === 'online' ? ROOM.online : ROOM.near, this.context === null ? Infinity : Math.max(0, (this.context - FIXED) * 2.5))
      if (sharesCard && target.isOllama) this.putOnCard()
      const words = new Words((text) => this.write(work, words, text), this.limits.writeMs)
      try {
        const answered = await this.client.chat(target, model, [{ role: 'system', content: PROMPT }, ...messagesFor(this.turns, room)], TOOLS, (text) => words.put(text), signal)
        const all = this.key.scrub(answered.text)
        const text = answered.calls.length > 0 && all.length > BESIDE ? '' : all
        words.last(text)
        if (!text) this.drop(words.entry)
        // Only now it is loaded for sure.
        await this.lookAtContext(work, target, model, signal)
        return { text, calls: answered.calls }
      } catch (e) {
        words.last(null)
        if (e instanceof TooMany && breaks < BREAKS) {
          const ms = e.after === null ? this.limits.breakMs * ++breaks : (breaks++, e.after * 1000)
          if (ms > LONGEST_BREAK) throw e
          await orEnded(new Promise<void>((done) => setTimeout(done, ms)), signal)
        } else if (e instanceof TooLong && !less) less = true
        else throw e
      }
    }
  }

  /** Ollama cuts off what is too long without a word, so the app has to know how much that is. Nothing is sent with this question. */
  private async lookAtContext(work: Work, target: Target, model: string, signal: AbortSignal): Promise<void> {
    if (!target.isOllama || work.measured) return
    const context = await this.client.context(target, model, signal).catch((e: unknown) => {
      if (e instanceof Ended) throw e
      return null
    })
    if (context === null || signal.aborted) return
    this.context = context
    work.measured = true
    if (context >= GOOD_CONTEXT || this.told) return
    this.told = true
    this.add({ kind: 'note', tone: 'info', text: `Ollama lets this model keep only little in mind, so it can forget what it should do. Set the context length in the settings of Ollama to ${GOOD_CONTEXT} or more. It is ${context} now.` })
  }

  private write(work: Work, words: Words, text: string): void {
    if (this.work !== work || !text) return
    const clean = this.key.scrub(text)
    if (words.entry === null) words.entry = this.add({ kind: 'helper', text: clean })
    else this.alter(words.entry, { text: clean })
  }

  /** WanGP gives its graphics memory back, so that the model has room. */
  private async freeCard(): Promise<void> {
    const { engine } = this.d.store.get()
    // Somebody waits for the engine: then it is used and cannot give anything.
    if (engine.held && !engine.busy && !this.d.rendering()) await this.d.engine.release().catch(() => undefined)
  }

  // ---------- one command ----------

  /** over: no more rounds after this. */
  private async carryOut(work: Work, call: ToolCall, before: readonly ToolCall[]): Promise<{ answer: string; over: boolean; /** It was written wrong. */ isWrong?: boolean }> {
    this.mustGoOn(work)
    const given = readCall(call.name, call.args)
    if (!given.ok) {
      // A value that was written wrong is between the model and the app. That it wanted something it may not do is for the person too.
      if (given.cmd) this.add({ kind: 'step', cmd: given.cmd, state: 'refused', text: `The helper cannot ${NOT_FOR_IT[given.cmd] ?? 'do this'}. You can do it in the window.`, change: false })
      return { answer: JSON.stringify({ refused: given.message }), over: false, isWrong: true }
    }
    const { cmd, args } = given
    // It has not read the answer of faces yet, so these places are made up.
    if (cmd === 'add-box' && before.some((c) => c.name.trim() === 'faces')) return { answer: '{"refused":"Nothing was added: first read the answer of faces, then call add-box with its x, y and width."}', over: false, isWrong: true }
    if (work.file === null && !WITHOUT_FILE.includes(cmd)) return this.refused(cmd, NO_FILE)
    if (COMMANDS[cmd].helper !== 'ask') return this.runStep(work, cmd, args)
    if (work.declined.has(cmd)) return { answer: '{"refused":"The person said no to this already. Do not ask again."}', over: false }
    return cmd === 'start' ? this.start(work) : this.stopRender(work)
  }

  private refused(cmd: CommandName, message: string): { answer: string; over: boolean } {
    this.add({ kind: 'step', cmd, state: 'refused', text: message, change: false })
    return { answer: refusalForModel(message, this.d.store.get()), over: false }
  }

  /** The command as it goes to the app: only for the file that was open when the person wrote, and only while the request goes on. It can wait
   *  for minutes behind a command of somebody else. */
  private run(work: Work, cmd: CommandName, args: CommandArgs, agreed?: () => void, begins?: () => void): Promise<Answer<unknown>> {
    return this.d.commands.run({ cmd, args, only: work.file === null ? {} : { open: work.file } }, agreed, () => {
      if (work.stop.signal.aborted) throw new UserError(cmd === 'start' ? STOPPED : WITHDRAWN)
      begins?.()
    })
  }

  private async runStep(work: Work, cmd: CommandName, args: CommandArgs, agreed?: () => void): Promise<{ answer: string; over: boolean; given: Answer<unknown> }> {
    const id = this.add({ kind: 'step', cmd, state: 'running', text: doing(cmd), change: false })
    // Following a face takes minutes, and Stop is meant for it too. Everything else is done in a moment.
    const long = cmd === 'follow' || (cmd === 'add-box' && args.follow === true)
    const letGo = (): void => {
      this.unwanted = true
      this.d.stopFollowing()
    }
    // A face that is followed already is not the helper's, and then the window refuses this command.
    const begins = (): void => {
      if (long && !this.d.store.get().source?.following) work.stop.signal.addEventListener('abort', letGo, { once: true })
    }
    // The entry gets its end also when nobody waits for it any more, because the person wants to know what became of it.
    const mine = this.run(work, cmd, args, agreed, begins).then((given) => {
      work.stop.signal.removeEventListener('abort', letGo)
      // Only one of these is carried out at a time.
      if (long) this.unwanted = false
      const text = given.ok ? done(cmd, given.value) : given.message
      const changed = given.ok && COMMANDS[cmd].side === 'window' && !['show', 'undo', 'redo'].includes(cmd) && !text.startsWith('Nothing changed')
      const step = given.ok ? (given.value as ProjectView).step : null
      if (changed && typeof step === 'number') work.turn.changes = [...(work.turn.changes ?? []), step]
      this.alter(id, { state: given.ok ? 'done' : 'refused', text: this.key.scrub(text), change: changed })
      return given
    })
    const given = await orEnded(mine, work.stop.signal)
    const now = this.d.store.get()
    if (given.ok && cmd === 'undo') return { answer: this.undone(work, given.value as ProjectView, forModel(cmd, given.value, now, this.letters)), over: false, given }
    return { answer: given.ok ? forModel(cmd, given.value, now, this.letters) : refusalForModel(given.message, now), over: false, given }
  }

  private get letters(): number {
    return this.context !== null && this.context < GOOD_CONTEXT ? MOST / 2 : MOST
  }

  /** "Undo that" means all that the message before did, and a model stops after the first step. Only its own steps count: the person can have
   *  changed something since, or have taken some of it back already. */
  private undone(work: Work, { step }: ProjectView, answer: string): string {
    const made = work.turn.changes ? [] : (this.turns.at(-2)?.changes ?? [])
    let left = 0
    while (typeof step === 'number' && made.includes(step - left)) left++
    // With all of them still there it was the person's own step that went.
    if (left === 0 || left === made.length) return answer
    const back = made.length - left
    return JSON.stringify({ note: `Only ${back} of the ${made.length} changes of the last message ${back === 1 ? 'is' : 'are'} taken back. When the person means the whole message, call undo ${left === 1 ? 'once' : `${left} times`} more now.`, ...(JSON.parse(answer) as object) })
  }

  // ---------- what needs a click ----------

  private async ask(work: Work, card: Omit<HelperCard, 'id'>): Promise<boolean> {
    const id = ++this.count
    const answered = new Promise<boolean>((done) => (this.asked = { card: id, done }))
    this.set({ busy: 'asking', card: { ...card, lines: card.lines.map((line) => this.key.scrub(line)), id } })
    const yes = await orEnded(answered, work.stop.signal)
    this.asked = null
    this.set({ busy: 'working', card: null })
    return yes
  }

  private declined(work: Work, cmd: CommandName, text: string): { answer: string; over: boolean } {
    work.declined.add(cmd)
    this.add({ kind: 'step', cmd, state: 'declined', text, change: false })
    return { answer: '{"refused":"The person said no."}', over: false }
  }

  /** What the person says yes to: this setup of this file, with this download. */
  private whatStarts(): string {
    const { source, engine } = this.d.store.get()
    return JSON.stringify([source?.turn, source?.project, source && downloadText(engine, source.project.mode)])
  }

  private async start(work: Work): Promise<{ answer: string; over: boolean }> {
    for (let again: string | null = null; ; ) {
      // The window hands over what was changed last, and says what a render would be missing.
      const seen = await orEnded(this.run(work, 'show', {}), work.stop.signal)
      this.mustGoOn(work)
      const view = seen.ok ? (seen.value as ProjectView) : null
      const no = seen.ok ? (view?.problem ?? (await this.whyNot())) : seen.message
      if (no) return this.refused('start', no)
      const { engine, source } = this.d.store.get()
      const download = downloadText(engine, source!.project.mode)
      const wanted = this.whatStarts()
      if (!(await this.ask(work, this.startCard(view!, download, again)))) return this.declined(work, 'start', 'You said no, so nothing was started.')
      this.mustGoOn(work)
      // The person, or another program, can change something while the card is shown.
      const now = await orEnded(this.run(work, 'show', {}), work.stop.signal)
      if (now.ok && this.whatStarts() !== wanted) {
        again = 'The setup was changed meanwhile. This is how it is now.'
        continue
      }
      work.starting = true
      const sized = download !== null && download !== 'none'
      const agreed = (): void => {
        if (work.stop.signal.aborted) throw new UserError(STOPPED)
        const is = this.whatStarts()
        // Without a known size the app looks for the models first, and then only the answer to that is another.
        if (download === null ? !sameSetup(is, wanted) : is !== wanted) throw new UserError(CHANGED)
      }
      const r = await this.runStep(work, 'start', sized ? { download: true } : {}, agreed)
      if (r.given.ok) return { answer: r.answer, over: true }
      work.starting = false
      // Now the app knows how much there is to download, or what was changed. That is another question.
      if (r.given.message === CHANGED) again = 'The setup was changed meanwhile. This is how it is now.'
      else if (!sized && r.given.why === 'mode' && !['none', null].includes(this.downloadNow())) again = 'The app has looked for the models now.'
      else return r
      this.mustGoOn(work)
    }
  }

  private downloadNow(): string | null {
    const { engine, source } = this.d.store.get()
    return source && downloadText(engine, source.project.mode)
  }

  /** The app's own reason against a render, so that nobody is asked for nothing. */
  private async whyNot(): Promise<string | null> {
    const may = await answer(() => this.d.checkStart())
    if (!may.ok) return may.message
    const { engine, source } = this.d.store.get()
    return source?.project.mode === 'taomate' && engine.taomateFits === false ? NO_TAOMATE_HERE : null
  }

  private startCard(view: ProjectView, download: string | null, again: string | null): Omit<HelperCard, 'id'> {
    const { source } = this.d.store.get()
    const { info, project } = source!
    const { mode } = project
    const { sharesCard, server } = this.setup.get()
    const on = (view.shots ?? []).filter((s) => s.on)
    const boxes = mode === 'upscale' || mode === 'objects' ? (view.boxes ?? []).filter((b) => on.some((s) => s.number === b.shot)).length : 0
    const count = (n: number, one: string, more: string): string => `${n} ${n === 1 ? one : more}`
    const parts = [
      info.kind === 'image' ? 'The picture' : mode === 'hdr' ? 'The whole video' : on.length === (view.shots ?? []).length ? count(on.length, 'shot', 'shots') : `${on.length} of ${count(view.shots.length, 'shot', 'shots')}`,
      ...(mode === 'upscale' || mode === 'objects' ? [count(boxes, 'box', 'boxes').replace(/^0 /, 'no ')] : []),
      ...(mode !== 'skin' && mode !== 'hdr' && project.skin.on ? ['with Real skin'] : []),
      ...(mode === 'taomate' && project.taomate.photos.length > 0 ? [count(project.taomate.photos.length, 'photo', 'photos')] : [])
    ]
    const lines = [
      again,
      `${info.name}: ${MODES[mode]}${mode === 'upscale' ? `, ${project.speed}` : ''}.`,
      `${parts.join(', ')}.`,
      view.result && `The result is ${view.result.width} x ${view.result.height}${project.how === 'apart' && mode !== 'hdr' && info.kind === 'video' ? ', each shot as its own file' : ''}.`,
      download === null ? 'The app has to look first whether the models are here, which can take minutes. It asks you again before it downloads any.' : download !== 'none' && `Models are downloaded first: ${download}. Yes allows that for this time.`,
      mode === 'skin' ? 'The PC works on it until it is finished. Real skin does not use the graphics card.' : 'The render uses the graphics card until it is finished.',
      mode !== 'skin' && sharesCard && (server === 'ollama' ? 'Ollama is asked to take its model off the card before.' : `The language model stays on the card. When the render runs out of memory, unload the model in ${server === 'other' || !server ? 'its program' : NAMES[server]} first.`)
    ]
    return { cmd: 'start', title: 'Start the render?', lines: lines.filter((line): line is string => typeof line === 'string'), yes: download === null || download === 'none' ? 'Start' : 'Download and start', no: 'No' }
  }

  private putOnCard(): void {
    const { server, url, model } = this.setup.get()
    if (!this.onCard.some((m) => m.url === url && m.model === model)) this.onCard.push({ server, url, model })
  }

  /** A render begins, whoever started it: the models in Ollama are asked to leave the graphics card, also one that was chosen before. They stay
   *  there for minutes after an answer. */
  async leaveCard(mode: Mode, signal: AbortSignal): Promise<void> {
    const { sharesCard, server, model } = this.setup.get()
    if (mode === 'skin' || (server === 'ollama' && !sharesCard)) return
    if (server === 'ollama' && model) this.putOnCard()
    await Promise.all(
      this.onCard.map(async (m) => {
        try {
          await this.client.unload(this.target(m), m.model, signal)
          this.onCard = this.onCard.filter((other) => other !== m)
        } catch {
          // The render may still find room, and says so itself when it does not.
        }
      })
    )
  }

  private async stopRender(work: Work): Promise<{ answer: string; over: boolean }> {
    const looked = await this.run(work, 'status', {})
    if (!looked.ok) return this.refused('stop', looked.message)
    const { job, starting } = looked.value as StatusView
    const runs = (): string | null => {
      const { job: now } = this.d.store.get()
      return now && isRendering({ job: now }) ? now.id : null
    }
    const mine = runs()
    if (!mine && !starting) return this.refused('stop', 'No render is running.')
    const lines = [mine && job ? `${job.file} is at ${Math.round(job.percent)} percent.` : 'It is about to begin.', 'Finished parts are kept, and the next start goes on from there.']
    if (!(await this.ask(work, { cmd: 'stop', title: 'Stop the render?', lines, yes: 'Stop the render', no: 'Keep going' }))) return this.declined(work, 'stop', 'You said no, so the render goes on.')
    this.mustGoOn(work)
    // Another one may have begun since, which nobody was asked about.
    if (mine && runs() !== mine) return this.refused('stop', 'The render you were asked about is over already, so nothing was stopped.')
    return this.runStep(work, 'stop', {})
  }
}

/** The same but for the download, which comes last. */
const sameSetup = (a: string, b: string): boolean => JSON.stringify((JSON.parse(a) as unknown[]).slice(0, 2)) === JSON.stringify((JSON.parse(b) as unknown[]).slice(0, 2))

/** Nobody waits any more after Stop, whatever becomes of it. */
function orEnded<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((ok, failed) => {
    const end = (): void => failed(new Ended())
    if (signal.aborted) end()
    signal.addEventListener('abort', end, { once: true })
    void work.then(ok, failed).finally(() => signal.removeEventListener('abort', end))
  })
}

/** While it is being done. */
function doing(cmd: CommandName): string {
  const words: Partial<Record<CommandName, string>> = { show: 'Looks at the setup.', status: 'Looks what the app is doing.', faces: 'Looks for faces.', results: 'Looks at the results.', follow: 'Follows the face.', start: 'Starts the render.', stop: 'Stops the render.' }
  return words[cmd] ?? 'Changes the setup.'
}

/** The app's own sentence about it. */
function done(cmd: CommandName, value: unknown): string {
  const { said } = (value ?? {}) as { said?: string }
  if (said) return said
  if (cmd === 'faces') {
    const { faces, frame } = value as FacesView
    return faces.length === 0 ? `No face was found on frame ${frame}.` : `${faces.length === 1 ? 'One face was' : `${faces.length} faces were`} found on frame ${frame}.`
  }
  const words: Partial<Record<CommandName, string>> = { show: 'Looked at the setup.', status: 'Looked what the app is doing.', results: 'Looked at the results.' }
  return words[cmd] ?? 'Done.'
}

/** Lets words through at most every so often, and the last ones always. */
class Words {
  /** The entry they stand in, once there are any. */
  entry: number | null = null
  private newest = ''
  private timer: NodeJS.Timeout | null = null

  constructor(
    private readonly out: (text: string) => void,
    private readonly everyMs: number
  ) {}

  put(text: string): void {
    this.newest = text
    this.timer ??= setTimeout(() => {
      this.timer = null
      this.out(this.newest)
    }, this.everyMs)
  }

  /** null: what was written so far is all. */
  last(text: string | null): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.out(text ?? this.newest)
  }
}
