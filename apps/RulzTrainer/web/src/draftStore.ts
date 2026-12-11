// The Train page's one store for the settings draft (docs/new-ui-contract.md, "The settings draft" and the phase 3
// release 2 text). Network, timers and toasts come in through `Env`, so the rules are tested without a browser.
//
// What it promises:
// - a change goes out as PATCH on the draft's current `id` and `rev`; a switch, select or radio goes out at once, a
//   typed box 400 ms after the last key and when it loses focus (the page calls `flush`);
// - a box that holds what the draft holds sends nothing (numbers as numbers);
// - one PATCH at a time; changes made while one is out are sent after it, on the draft it brought back;
// - 409 `rev` brings the newer draft: it is taken and the pending change is sent again on it;
// - `skipped`, `overridden`, `notices` and `errors` of an answer are shown (marks under the control, else a toast).
import { ApiError } from './api'
import { sameValue } from './trainModel'
import { notifyPick, PICK_KEYS } from './pickEvents'
import type { Draft, Notice, PatchAnswer } from './trainTypes'

export interface Net {
  get<T>(path: string): Promise<T>
  send<T>(method: 'POST' | 'PATCH', path: string, body?: unknown): Promise<T>
}

export interface Env {
  net: Net
  setTimer(fn: () => void, ms: number): unknown
  clearTimer(h: unknown): void
  notify(text: string, tone: 'ok' | 'error' | 'info'): void
}

export interface Mark {
  kind: 'skipped' | 'overridden' | 'failed'
  text: string
}

/** The two row editors: an `overridden` answer for one of them makes the editor redraw its rows from the answer. */
export const ROW_KEYS = ['race_configs', 'merge_loras']

/** A notice is a warning: a draft's notice says `type`, Start's and a run action's say `level`. */
export function isWarning(n: Notice): boolean {
  return n.level === 'warning' || n.type === 'warning' || n.type === 'negative'
}

export interface DraftSnap {
  draft: Draft | null
  loaded: boolean
  /** GET failed (text), or null. */
  error: string | null
  /** 503: this server has no draft. */
  unavailable: boolean
  /** What the controls show: what is waiting or on its way, over the draft's values. */
  shown: Record<string, unknown>
  /** Something is waiting or on its way. */
  busy: boolean
  /** Answers' reasons, by control key. */
  marks: Record<string, Mark[]>
  /** Editors that hold text which was never sent: the setting's key and its label. Start and Add to queue wait for them. */
  unsent: Record<string, string>
  /** Per key: how many times it was reset. An editor that holds rows of its own takes the draft's rows when it changes. */
  epochs: Record<string, number>
  /** Keys whose reset waits or is out: their editors are switched off until the answer is taken. */
  resetting: Record<string, true>
}

export const TYPED_MS = 400
const MAX_REPLAYS = 5
const IS_REV = (e: unknown) => e instanceof ApiError && e.status === 409 && e.code === 'rev'

function noteText(reason: string): string {
  switch (reason) {
    case 'greyed out': return 'Not changed: this setting is greyed out right now.'
    case 'hidden': return 'Not changed: this setting is hidden for the settings you have.'
    case 'not a number': return 'Not changed: that is not a number.'
    default: return `Not changed: ${reason}.`
  }
}

export class DraftStore {
  private draft: Draft | null = null
  private loaded = false
  private error: string | null = null
  private unavailable = false
  private pending: Record<string, unknown> = {}
  private resets = new Set<string>()
  private sending: Record<string, unknown> = {}
  private marks: Record<string, Mark[]> = {}
  /** Typed keys still inside their 400 ms: the run loop leaves them for their own timer, blur or flush. */
  private typed = new Set<string>()
  private timers = new Map<string, unknown>()
  /** A logical clock: ticks when a request starts and when an answer is adopted. */
  private clock = 0
  private adoptedAt = 0
  private fetchingAt = 0
  /** How many changes could not be sent so far (settle tells its caller whether one failed while it waited). */
  private failures = 0
  /** The keys of the reset that is out: they count as out when a set of the same key comes. */
  private resetting = new Set<string>()
  /** The keys of the change that started the current run of 409s: the ones given up on when it keeps failing. */
  private streak = new Set<string>()
  private holds = new Map<string, { label: string; owners: Set<unknown> }>()
  private epochs: Record<string, number> = {}
  /** Rows an editor holds that were never sent (not valid yet), per key: they stay when the editor goes and come back with the next one. */
  private kept = new Map<string, { label: string; rows: unknown; owner: unknown; id: string | undefined; base: unknown }>()
  private pump: Promise<void> | null = null
  private fetching: Promise<void> | null = null
  private listeners = new Set<() => void>()
  /** A model key typed into a box: it counts as a pick when the box is committed (flush: blur or Enter), not per key. */
  private typedPicks = new Set<string>()
  private snapCache: DraftSnap | null = null

  constructor(private env: Env) {}

  // ----- reading

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): DraftSnap => {
    if (!this.snapCache) {
      this.snapCache = {
        draft: this.draft,
        loaded: this.loaded,
        error: this.error,
        unavailable: this.unavailable,
        shown: { ...this.sending, ...this.pending },
        busy: this.hasPending() || this.pump != null,
        marks: this.marks,
        unsent: Object.fromEntries([...[...this.kept].map(([k, h]) => [k, h.label]), ...[...this.holds].map(([k, h]) => [k, h.label])]),
        epochs: this.epochs,
        resetting: Object.fromEntries([...this.resets, ...this.resetting].map((k) => [k, true as const]))
      }
    }
    return this.snapCache
  }

  private emit(): void {
    this.snapCache = null
    this.listeners.forEach((l) => l())
  }

  private hasPending(): boolean {
    return Object.keys(this.pending).length > 0 || this.resets.size > 0
  }

  /** The value a control shows now. */
  valueOf(key: string): unknown {
    if (key in this.pending) return this.pending[key]
    if (key in this.sending) return this.sending[key]
    return this.draft?.values[key]
  }

  current(): Draft | null {
    return this.draft
  }

  // ----- the draft

  /**
   * Take a draft from the server. For the same draft id the rev alone decides: a higher one is taken, a lower one never.
   * An answer with another id is dropped when its request (`startedAt`, a tick of the clock) started before the newest
   * adoption: 'stale', and the caller asks again.
   */
  adopt(d: Draft, startedAt?: number): 'took' | 'older' | 'stale' {
    if (this.draft && d.id === this.draft.id) {
      if (d.rev < this.draft.rev) return 'older'
    } else if (startedAt !== undefined && startedAt < this.adoptedAt) return 'stale'
    this.adoptedAt = ++this.clock
    this.draft = { ...d, issues: d.issues ?? [], fields: d.fields ?? {}, values: d.values ?? {} }
    // a setting that is greyed out cannot be fixed: what an editor held for it is given up, mounted or not
    for (const key of new Set([...this.holds.keys(), ...this.kept.keys()])) {
      const f = this.draft.fields[key]
      // a setting that cannot be reached (greyed out, not shown) cannot be fixed: it is given up without a word
      if (f?.enabled === false || f?.visible === false) {
        this.dropHeld(key)
        continue
      }
      // kept rows were typed over one draft and one value of the key: when either is gone they are not meant any more
      const k = this.kept.get(key)
      if (k && (d.id !== k.id || !sameValue(k.base, this.draft.values[key]))) {
        this.dropHeld(key)
        this.env.notify(`${k.label}: your rows that were not saved yet were dropped, because the setting changed elsewhere.`, 'info')
      }
    }
    this.loaded = true
    this.error = null
    this.unavailable = false
    this.emit()
    return 'took'
  }

  /** A tick for a request about to start: its answer is taken with adoptFrom(d, tick). */
  startTick(): number {
    return ++this.clock
  }

  /** The one rule for every answer (GET, PATCH, a 409's draft, Start): a stale one is dropped and one fresh GET starts. */
  adoptFrom(d: Draft, startedAt: number): void {
    if (this.adopt(d, startedAt) === 'stale') void this.load()
  }

  /** GET the draft. Never throws: a failure is the state's `error`. */
  load(): Promise<void> {
    if (this.fetching && this.fetchingAt >= this.adoptedAt) return this.fetching
    const at = this.startTick()
    this.fetchingAt = at
    const p: Promise<void> = this.env.net
      .get<Draft>('/api/v1/draft')
      .then((d) => this.adoptFrom(d, at)) // a fresh GET only after a drop, so the page ends on what the server holds
      .catch((e: unknown) => {
        if (at < this.adoptedAt) return // started before the newest adoption: the page holds a newer draft than this failure knows
        this.loaded = true
        this.unavailable = e instanceof ApiError && e.status === 503
        this.error = e instanceof Error ? e.message : 'The draft could not be read'
        this.emit()
      })
      .finally(() => {
        if (this.fetching === p) this.fetching = null
      })
    this.fetching = p
    return p
  }

  /** A live `draft` event or the window getting the focus: fetch again when the pair is not the one held. */
  seen(pair: { id?: string; rev?: number } | null | undefined): void {
    if (!pair || typeof pair !== 'object') return
    const d = this.draft
    if (!d || pair.id !== d.id || pair.rev !== d.rev) void this.load()
  }

  // ----- changes

  /** A change from a control. `typed`: wait for more keys. A value equal to the draft's sends nothing. */
  set(key: string, value: unknown, typed = false): void {
    const held = this.draft?.values[key]
    this.resets.delete(key)
    this.streak.delete(key)
    delete this.marks[key]
    if (sameValue(held, value) && !(key in this.sending) && !this.resetting.has(key)) {
      this.unwait(key)
      if (key in this.pending) {
        delete this.pending[key]
        this.emit()
      }
      return
    }
    this.pending[key] = value
    this.emit()
    if (typed) this.later(key)
    else {
      this.unwait(key)
      this.start()
    }
    // (a person's change of the model; load, restore and replace never come through set)
    if (typed && PICK_KEYS.includes(key)) this.typedPicks.add(key)
    else notifyPick(key)
  }

  /** The key is no longer inside a typed wait. */
  private unwait(key: string): void {
    this.typed.delete(key)
    const t = this.timers.get(key)
    if (t != null) this.env.clearTimer(t)
    this.timers.delete(key)
  }

  /**
   * An editor reports that it holds text that was never sent (`on`), or no longer does. Owners are counted per key, so
   * several boxes of one setting can hold at once. Start and Add to queue wait while any hold is on.
   */
  hold(key: string, owner: unknown, on: boolean, label: string): void {
    const h = this.holds.get(key)
    if (on) {
      if (h?.owners.has(owner)) return
      this.holds.set(key, { label, owners: new Set([...(h?.owners ?? []), owner]) })
    } else {
      if (!h?.owners.has(owner)) return
      const rest = new Set(h.owners)
      rest.delete(owner)
      if (rest.size) this.holds.set(key, { label: h.label, owners: rest })
      else this.holds.delete(key)
    }
    this.emit()
  }

  /**
   * An editor's rows that were never sent (a row is not valid yet), or null when it has none. They are the hold too: they
   * stay when the editor unmounts, so Start keeps waiting and the next editor of the key starts from them.
   */
  keepRows(key: string, label: string, rows: unknown | null, owner?: unknown): void {
    const had = this.kept.get(key)
    if (rows == null) {
      if (!had) return
      // an editor clears only what it holds itself (a reset and a new draft clear regardless)
      if (owner !== undefined && had.owner !== undefined && had.owner !== owner) return
      this.kept.delete(key)
    } else {
      // the draft and the server's value the rows were typed over are noted once, when they are first held
      this.kept.set(key, had ? { ...had, label, rows, owner } : { label, rows, owner, id: this.draft?.id, base: this.valueOf(key) })
      if (had && had.label === label) return // the text changed, what Start waits for did not
    }
    this.emit()
  }

  /** The rows kept for a key, or undefined. */
  keptRows(key: string): unknown {
    return this.kept.get(key)?.rows
  }

  /** What an editor held for a key is given up (a reset, a greyed-out setting): its hold goes, and editors take the draft's rows. */
  private dropHeld(key: string): void {
    this.holds.delete(key)
    this.kept.delete(key)
    this.retake([key])
  }

  /** Editors of these keys take the server's rows. */
  private retake(keys: string[]): void {
    if (!keys.length) return
    const next = { ...this.epochs }
    for (const k of keys) next[k] = (next[k] ?? 0) + 1
    this.epochs = next
  }

  /** PATCH reset: the app's value again ("Follow rank again", the summary's resets). One request for all the keys. */
  reset(...keys: string[]): void {
    for (const key of keys) {
      delete this.pending[key]
      delete this.marks[key]
      this.streak.delete(key)
      this.unwait(key)
      this.resets.add(key)
      // what an editor holds (its unsent text) is given up; the editor takes the server's rows when the answer comes
      this.holds.delete(key)
      this.kept.delete(key)
    }
    this.emit()
    this.start()
  }

  /** A typed key goes out 400 ms after its own last key. */
  private later(key: string): void {
    this.unwait(key)
    this.typed.add(key)
    this.timers.set(key, this.env.setTimer(() => {
      this.timers.delete(key)
      this.typed.delete(key)
      this.start()
    }, TYPED_MS))
  }

  /** Send what waits, typed boxes too (a box that lost focus, a click on Start, leaving the page). */
  flush(): Promise<void> {
    for (const t of this.timers.values()) this.env.clearTimer(t)
    this.timers.clear()
    this.typed.clear()
    const picks = [...this.typedPicks]
    this.typedPicks.clear()
    picks.forEach(notifyPick)
    return this.start()
  }

  /** Send what is ready; a typed value still inside its wait stays. */
  private start(): Promise<void> {
    if (!this.pump) {
      this.pump = this.run().finally(() => {
        this.pump = null
        this.emit()
        // nothing that is ready to go is left behind when the pump ends
        if (this.ready()) void this.start()
      })
      this.emit()
    }
    return this.pump
  }

  /** Wait until nothing waits and nothing is out. False when a change could not be sent meanwhile. */
  async settle(): Promise<boolean> {
    const before = this.failures
    await this.flush()
    while (this.hasPending() && this.failures === before) await this.flush()
    return this.failures === before
  }

  /** Something that can go out now: not a typed value inside its wait, and not one the draft already holds. */
  private ready(): boolean {
    const d = this.draft
    if (!d) return false
    if (this.resets.size > 0) return true
    return Object.entries(this.pending).some(([k, v]) => !this.typed.has(k) && !sameValue(d.values[k], v))
  }

  private take(): { set: Record<string, unknown>; reset: string[] } | null {
    const d = this.draft
    if (!d) return null
    const set: Record<string, unknown> = {}
    const left: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(this.pending)) {
      if (this.typed.has(k)) left[k] = v
      else if (!sameValue(d.values[k], v)) set[k] = v
    }
    const reset = [...this.resets].filter((k) => !(k in set))
    this.pending = left
    this.resets.clear()
    if (!Object.keys(set).length && !reset.length) return null
    return { set, reset }
  }

  private async run(): Promise<void> {
    let replays = 0
    for (;;) {
      if (!this.draft) await this.load()
      if (!this.draft) {
        // still no draft: what waits cannot be sent; give it up as failed, so nothing loops
        if (this.hasPending()) {
          const keys = [...Object.keys(this.pending), ...this.resets]
          this.pending = {}
          this.retake([...this.resets])
          this.resets.clear()
          for (const k of [...this.typed]) this.unwait(k)
          this.failures++
          this.failed(keys, this.error ?? 'the settings could not be read.')
          this.env.notify(this.error ?? 'The settings could not be read, so the change was not sent.', 'error')
        }
        return
      }
      const body = this.take()
      if (!body) return
      if (replays === 0) this.streak = new Set([...Object.keys(body.set), ...body.reset])
      this.sending = body.set
      this.resetting = new Set(body.reset) // before the update: the reset counts as waiting until it counts as out
      this.emit()
      const payload: Record<string, unknown> = { id: this.draft!.id, rev: this.draft!.rev }
      if (Object.keys(body.set).length) payload.set = body.set
      if (body.reset.length) payload.reset = body.reset
      const at = this.startTick()
      try {
        const answer = await this.env.net.send<PatchAnswer>('PATCH', '/api/v1/draft', payload)
        this.sending = {}
        this.resetting = new Set()
        // a change that went through ends the "Not saved" of its keys
        this.clearFailed([...Object.keys(body.set), ...body.reset])
        // the reset's answer is in: an editor with rows of its own takes the server's rows now (with the draft, in one
        // update), not at the click
        this.retake(body.reset)
        this.adoptFrom(answer, at)
        this.answered(answer)
        replays = 0
      } catch (e) {
        const mine = this.sending
        this.sending = {}
        this.resetting = new Set()
        if (IS_REV(e)) {
          const newer = (e as ApiError).body as { draft?: Draft } | undefined
          if (newer?.draft) this.adoptFrom(newer.draft, at)
          else await this.load()
          if (++replays > MAX_REPLAYS) {
            // give up on the change that kept failing; what was added since goes on, with a fresh count
            const dropped = [...Object.keys(mine), ...body.reset].filter((k) => this.streak.has(k))
            this.retake(body.reset.filter((k) => this.streak.has(k))) // a reset that ends here: its editor shows the server's rows
            this.putBack(Object.fromEntries(Object.entries(mine).filter(([k]) => !this.streak.has(k))), body.reset.filter((k) => !this.streak.has(k)))
            if (dropped.length) {
              this.failures++
              this.failed(dropped, 'the settings kept changing. Try again.')
              this.env.notify(`The settings keep changing under you. Your change to ${dropped.join(', ')} was not sent.`, 'error')
            }
            replays = 0
            this.emit()
            continue
          }
          this.putBack(mine, body.reset)
          continue
        }
        this.failures++
        this.retake(body.reset) // the reset did not go through: its editor shows the draft's rows again and can be used
        const text = e instanceof Error ? e.message : 'The change could not be sent.'
        this.failed([...Object.keys(mine), ...body.reset], text)
        this.env.notify(text, 'error')
        await this.load()
        continue
      }
    }
  }

  /** A mark under each control whose change was not saved; it goes when the person changes the control again. */
  private failed(keys: string[], why: string): void {
    for (const k of keys) if (!(k in this.pending) && !this.resets.has(k)) this.marks = { ...this.marks, [k]: [{ kind: 'failed', text: `Not saved: ${why}` }] }
    this.emit()
  }

  private clearFailed(keys: string[]): void {
    let next = this.marks
    for (const k of keys) {
      const m = next[k]
      if (m?.some((x) => x.kind === 'failed')) {
        const rest = m.filter((x) => x.kind !== 'failed')
        const { [k]: _gone, ...others } = next
        next = rest.length ? { ...others, [k]: rest } : others
      }
    }
    if (next !== this.marks) this.marks = next
  }

  /** After a 409: the change goes out again on the newer draft, unless the person changed that key again meanwhile. */
  private putBack(sent: Record<string, unknown>, resets: string[]): void {
    for (const [k, v] of Object.entries(sent)) if (!(k in this.pending) && !this.resets.has(k)) this.pending[k] = v
    for (const k of resets) if (!(k in this.pending)) this.resets.add(k)
  }

  private answered(a: PatchAnswer): void {
    const marks: Record<string, Mark[]> = {}
    const add = (key: string, m: Mark) => (marks[key] = [...(marks[key] ?? []), m])
    const redraw: string[] = []
    for (const s of a.skipped ?? []) add(s.key, { kind: 'skipped', text: noteText(s.reason) })
    for (const k of a.overridden ?? []) {
      if (k in this.pending) continue
      if (ROW_KEYS.includes(k)) {
        // the control keeps other rows than were sent (a name, a rounded number, an expert): the editor redraws from the answer
        redraw.push(k)
        add(k, { kind: 'overridden', text: 'Some values were adjusted. The rows show what was saved.' })
      } else add(k, { kind: 'overridden', text: 'Another setting you chose set this to a different value.' })
    }
    // keep marks of keys this answer says nothing about; a key changed again loses its own in `set`
    this.marks = { ...this.marks, ...marks }
    this.retake(redraw)
    for (const n of a.notices ?? []) this.env.notify(n.message, isWarning(n) ? 'error' : 'info')
    for (const e of a.errors ?? []) this.env.notify(e, 'error')
    this.emit()
  }

  /** Drop the marks of a control (the person looked at it). */
  clearMarks(key: string): void {
    if (!this.marks[key]) return
    const { [key]: _gone, ...rest } = this.marks
    this.marks = rest
    this.emit()
  }
}
