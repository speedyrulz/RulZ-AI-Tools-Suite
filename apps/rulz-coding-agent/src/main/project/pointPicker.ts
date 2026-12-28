// "Point": the owner clicks a part of the page in the preview, and this reads what it is. It works through the DevTools
// protocol that is attached to the preview's window anyway, with the same mode as the arrow in the browser's own tools:
// the browser finds and marks the element, and the page sees neither the click nor the moves of the mouse.
//
// The page may be hostile. The element is read by small functions of ours in an isolated world: the page's own scripts
// can't reach it, and what they put over the DOM's functions is not there. (The protocol's own answers have no limit in
// size, and give an element's parents only by streaming the page's tree.) A form can still put its fields over its own
// properties, in every world, so only the getters of the prototypes are used. The answer is treated as hostile all the
// same, and everything has a time limit.
// What is typed into fields never leaves the page: it is not read, not even from the address it was sent to, and no
// picture is taken with a filled-in field in it.
import { cleanPointed, keptWhole, POINTED_LIMITS, pointedLabel, type PointedElement, type PointedPlace } from '@shared/pointed'

/** sessionId: '' for the page itself. */
type PickListener = (event: unknown, method: string, params: unknown, sessionId: string) => void

/** What is used of Electron's webContents.debugger. It must be attached. */
export interface PickDebugger {
  sendCommand(method: string, params?: Record<string, unknown>, sessionId?: string): Promise<unknown>
  on(event: 'detach', listener: (event: unknown, reason: string) => void): unknown
  on(event: 'message', listener: PickListener): unknown
  removeListener(event: 'detach', listener: (event: unknown, reason: string) => void): unknown
  removeListener(event: 'message', listener: PickListener): unknown
}

/** What is used of Electron's NativeImage. */
export interface PickImage {
  isEmpty(): boolean
  getSize(): { width: number; height: number }
  resize(options: { width: number; height: number; quality: 'good' }): PickImage
  toPNG(): Buffer
  toJPEG(quality: number): Buffer
}

/** In the window's own pixels (DIP) from the top left of the page's area: what webContents.capturePage() takes. */
export interface PickRect {
  x: number
  y: number
  width: number
  height: number
}

export interface PointedPicture {
  mime: 'image/png' | 'image/jpeg'
  data: Buffer
  width: number
  height: number
}

export type PickEnd = 'cancelled' | 'timeout' | 'navigated' | 'crashed' | 'closed' | 'failed' | 'busy'
export type PickResult = { ok: true; element: PointedElement; picture: PointedPicture | null } | { ok: false; why: PickEnd }
export type PickState = 'off' | 'starting' | 'picking' | 'reading' | 'ending'

export interface PickOptions {
  /** webContents.capturePage of the preview. Without it there are no pictures. */
  capture?: (rect: PickRect) => Promise<PickImage>
  /** The page's name for the owner (shownUrl of previewPolicy.ts). */
  pageName?: (url: string) => string
  /** For the button that shows that a click is awaited. */
  onState?: (state: PickState) => void
  /** How long the owner may take. */
  limitMs?: number
  /** How long the page may take to answer, and to give the element. */
  answerMs?: number
  readMs?: number
}

const LIMIT_MS = 120_000
const ANSWER_MS = 2_000
const READ_MS = 5_000
const CAPTURE_MS = 2_000
/** The mark on the element is still in the picture for a moment. */
const SETTLE_MS = 120
const SCROLL_MS = 40
/** Frames in processes of their own that are listened to; a page can make them without end. */
const MAX_SESSIONS = 30
const WORLD = 'rulz-point'

const MARK = {
  showInfo: false,
  showStyles: false,
  contentColor: { r: 237, g: 0, b: 13, a: 0.2 },
  paddingColor: { r: 237, g: 0, b: 13, a: 0.2 },
  borderColor: { r: 237, g: 0, b: 13, a: 0.9 }
}
const FRAMES_ONLY = { waitForDebuggerOnStart: false, flatten: true, filter: [{ type: 'iframe' }] }

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function within<T>(work: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([work, new Promise<never>((_r, fail) => (timer = setTimeout(() => fail(new Error('no answer')), ms)))])
  } finally {
    clearTimeout(timer)
  }
}

// ------------------------------------------------------------------------------------------------------------- picker

/** A frame that has a process of its own, and so a protocol session of its own. */
interface ChildSession {
  /** Undefined: the page's. */
  parent: string | undefined
  frame: string
}

interface Pick {
  state: PickState
  result: Promise<PickResult>
  settle: (r: PickResult) => void
  /** Rejects when the pick is over: what still works on it gives up, and its late answers go nowhere. */
  over: Promise<never>
  giveUp: (e: Error) => void
  timer?: ReturnType<typeof setTimeout>
}

/** One per preview window, for as long as its debugger is attached. */
export class PointPicker {
  private pick: Pick | null = null
  private readonly children = new Map<string, ChildSession>()
  /** The page may still be in the picking mode: it did not confirm that it left it. */
  private dirty = false
  /** Counts what changes the mode: a late answer to an older command says nothing. */
  private epoch = 0

  constructor(
    private readonly dbg: PickDebugger,
    private readonly options: PickOptions = {}
  ) {
    dbg.on('message', this.onMessage)
    dbg.on('detach', this.onDetach)
  }

  get state(): PickState {
    return this.pick?.state ?? 'off'
  }

  /**
   * Waits for a click on the page and gives the element. Never throws. One at a time: a second start is told 'busy',
   * unless the first one is just ending.
   */
  async start(): Promise<PickResult> {
    while (this.pick?.state === 'ending') await this.pick.result
    if (this.pick) return { ok: false, why: 'busy' }
    const pick = this.newPick()
    this.pick = pick
    this.tell()
    pick.timer = setTimeout(() => this.end(pick, { ok: false, why: 'timeout' }), this.options.limitMs ?? LIMIT_MS)
    this.epoch++
    this.dirty = true
    try {
      await Promise.race([within(this.arm(), this.options.answerMs ?? ANSWER_MS), pick.over])
      if (pick.state === 'starting') this.setState(pick, 'picking')
    } catch {
      this.end(pick, { ok: false, why: 'failed' })
    }
    return pick.result
  }

  /** Ends the pick, if there is one. The window calls it when it closes, loads another page or the page crashes. */
  cancel(why: Exclude<PickEnd, 'busy'> = 'cancelled'): void {
    if (this.pick) this.end(this.pick, { ok: false, why })
  }

  /** The window is gone. */
  dispose(): void {
    this.cancel('closed')
    this.dbg.removeListener('message', this.onMessage)
    this.dbg.removeListener('detach', this.onDetach)
  }

  private newPick(): Pick {
    let settle!: Pick['settle']
    let giveUp!: Pick['giveUp']
    const result = new Promise<PickResult>((r) => (settle = r))
    const over = new Promise<never>((_r, fail) => (giveUp = fail))
    over.catch(() => undefined)
    return { state: 'starting', result, settle, over, giveUp }
  }

  private tell(): void {
    try {
      this.options.onState?.(this.state)
    } catch {
      // the app's window may already be gone
    }
  }

  private setState(pick: Pick, state: PickState): void {
    pick.state = state
    this.tell()
  }

  private end(pick: Pick, result: PickResult): void {
    if (pick.state === 'ending' || this.pick !== pick) return
    clearTimeout(pick.timer)
    this.setState(pick, 'ending')
    pick.giveUp(new Error('over'))
    const gone = !result.ok && (result.why === 'closed' || result.why === 'crashed')
    const off = this.turnOff()
    // A page that hangs leaves the mode when it goes on; nobody waits for that.
    void within(off, gone ? 0 : (this.options.answerMs ?? ANSWER_MS) / 2)
      .catch(() => undefined)
      .then(() => {
        this.pick = null
        this.tell()
        pick.settle(result)
      })
  }

  // --------------------------------------------------------------------------------------------------------- the mode

  private async send(method: string, params: Record<string, unknown> = {}, session?: string): Promise<unknown> {
    // Electron does not take an empty session id.
    return session ? this.dbg.sendCommand(method, params, session) : this.dbg.sendCommand(method, params)
  }

  private async arm(session?: string): Promise<void> {
    await Promise.all([
      this.send('Page.enable', {}, session),
      this.send('DOM.enable', {}, session),
      this.send('Overlay.enable', {}, session),
      this.send('Overlay.setInspectMode', { mode: 'searchForNode', highlightConfig: MARK }, session),
      this.send('Target.setAutoAttach', { autoAttach: true, ...FRAMES_ONLY }, session)
    ])
  }

  /** Leaves the mode everywhere but stays connected, for reading the element. Waits for the frames only when asked to. */
  private async hush(everywhere: boolean): Promise<void> {
    const off = (session?: string): Promise<unknown> => this.send('Overlay.setInspectMode', { mode: 'none', highlightConfig: {} }, session)
    const children = [...this.children.keys()].map((s) => off(s).catch(() => undefined))
    await Promise.all([off(), ...(everywhere ? children : [])])
  }

  private async turnOff(): Promise<void> {
    const epoch = ++this.epoch
    const quiet = (sent: Promise<unknown>): Promise<unknown> => sent.catch(() => undefined)
    // Sent all at once, in this order: a page that hangs works through them when it goes on.
    // The answer of a frame that is let go below never comes.
    const hushed = quiet(this.hush(false))
    const done = this.send('Overlay.disable')
    const rest = quiet(this.send('DOM.disable'))
    // Lets go of the frames, which ends their mode too. The browser does this one, also when a frame hangs.
    const frames = quiet(this.send('Target.setAutoAttach', { autoAttach: false, waitForDebuggerOnStart: false, flatten: true }))
    this.children.clear()
    try {
      await done
      if (epoch === this.epoch) this.dirty = false
    } catch {
      // Tried again when the page is back: after a crash the browser puts the mode on the next page.
    }
    await Promise.all([hushed, rest, frames])
  }

  // ------------------------------------------------------------------------------------------------------------ events

  private readonly onDetach = (): void => {
    this.cancel('closed')
    // The mode went with the connection.
    this.epoch++
    this.dirty = false
  }

  private readonly onMessage = (_e: unknown, method: string, params: unknown, sessionId: string): void => {
    const p = (params ?? {}) as { sessionId?: string; targetInfo?: { type?: string; targetId?: string }; frame?: { parentId?: string }; backendNodeId?: unknown }
    const session = sessionId || undefined
    const pick = this.pick && this.pick.state !== 'ending' ? this.pick : null
    switch (method) {
      case 'Overlay.inspectNodeRequested':
        // Only one click, and only from a session of this pick.
        if (!pick || pick.state === 'reading' || typeof p.backendNodeId !== 'number' || (session && !this.children.has(session))) return
        return void this.take(pick, p.backendNodeId, session)
      case 'Overlay.inspectModeCanceled':
        // Escape
        if (pick && pick.state !== 'reading') this.cancel()
        return
      case 'Page.frameNavigated':
        if (session || p.frame?.parentId) return
        return pick ? this.cancel('navigated') : this.retry()
      case 'Inspector.targetCrashed':
        return session ? undefined : this.cancel('crashed')
      case 'Inspector.targetReloadedAfterCrash':
        return session ? undefined : this.retry()
      case 'Target.attachedToTarget': {
        const id = p.sessionId
        if (!pick || pick.state === 'reading' || !id || p.targetInfo?.type !== 'iframe' || !p.targetInfo.targetId || this.children.size >= MAX_SESSIONS) return
        this.children.set(id, { parent: session, frame: p.targetInfo.targetId })
        // A frame that does not answer is not a reason to give up on the page.
        return void this.arm(id).catch(() => undefined)
      }
      case 'Target.detachedFromTarget':
        if (p.sessionId) this.children.delete(p.sessionId)
    }
  }

  private retry(): void {
    if (this.dirty && (!this.pick || this.pick.state === 'ending')) void this.turnOff()
  }

  // ----------------------------------------------------------------------------------------------------------- reading

  private async take(pick: Pick, node: number, session: string | undefined): Promise<void> {
    this.setState(pick, 'reading')
    clearTimeout(pick.timer)
    try {
      const work = async (): Promise<PickResult> => {
        const hushed = this.hush(true).then(
          () => true,
          () => false
        )
        const look = (again: boolean): ReturnType<typeof this.read> => within(this.read(node, session, again), this.options.readMs ?? READ_MS)
        const { element, rect } = await look(false)
        // With the mark on it the picture would show the wrong colours.
        const clean = await Promise.race([hushed, sleep(ANSWER_MS).then(() => false)])
        return { ok: true, element, picture: rect && clean ? await this.picture(rect, () => look(true)) : null }
      }
      this.end(pick, await Promise.race([work(), pick.over]))
    } catch {
      this.end(pick, { ok: false, why: 'failed' })
    }
  }

  private async picture(rect: PickRect, look: () => Promise<{ rect: PickRect | null }>): Promise<PointedPicture | null> {
    if (!this.options.capture) return null
    await sleep(SETTLE_MS)
    const picture = await capturePointed(this.options.capture, rect)
    if (!picture) return null
    // The page may have scrolled in the meantime, and something typed with it. It hears of that a frame or two after the
    // window has shown it.
    await sleep(SCROLL_MS)
    const now = (await look().catch(() => null))?.rect
    return now && now.x === rect.x && now.y === rect.y && now.width === rect.width && now.height === rect.height ? picture : null
  }

  /**
   * From the frame that was clicked outwards, until the page itself: one more round for each frame of another origin.
   * again: only for the place, the element was read before.
   */
  private async read(node: number, session: string | undefined, again: boolean): Promise<{ element: PointedElement; rect: PickRect | null }> {
    const top = frameOf(await this.send('Page.getFrameTree'))
    const origin = originOf(top.url)
    const offset = { x: 0, y: 0, known: true }
    const roots: Root[] = []
    let found: { data: Rec; box: PickRect | null } | null = null
    let typed = false
    let at = { node, session }
    for (let round = 0; round <= POINTED_LIMITS.inside; round++) {
      const child = at.session === undefined ? undefined : this.children.get(at.session)
      if (at.session !== undefined && !child) throw new Error('the frame is gone')
      let owner: number | null = null
      let view: Promise<unknown> | undefined
      const object = await this.resolve(at.node, child?.frame ?? top.id, at.session)
      try {
        // The frame of a page from elsewhere stands for all of it: what is in it is not the project's to change.
        const el = objectOf(await this.call(LIFT, object, [origin, round === 0], at.session, false))
        // Asked together: a busy page answers only between two pieces of its own work, and here every question would wait
        // for its own turn. The page still answers them in this order.
        const reading = this.call(READ, el, [origin, top.url], at.session, true)
        const typing = this.options.capture && !typed ? this.call(TYPED, el, [found !== null], at.session, true) : Promise.resolve(false)
        const boxing: Promise<PickRect | null> | null = found ? null : this.boxOf(el, at.session)
        if (at.session === undefined) view = this.send('Page.getLayoutMetrics').catch(() => null)
        // For when the element can't be read or is not the project's: then nobody waits for this one.
        typing.catch(() => undefined)
        const data = rec(await reading)
        if (data.foreign === true) {
          found = null
          typed = false
          roots.length = 0
        } else {
          if ((await typing) !== false) typed = true
          const levels = rootsOf(data.roots)
          const picks = again ? null : await this.call(CHECK, el, [levels.map((r) => r.tries)], at.session, true)
          levels.forEach((r, i) => roots.push({ ...r, pick: Array.isArray(picks) ? picks[i] : undefined }))
          if (!found) {
            found = { data, box: await boxing }
            offset.x = offset.y = 0
            offset.known = true
          }
        }
        if (data.top !== true) owner = await this.ownerWithin(objectOf(await this.call(DOCUMENT, el, [], at.session, false)), at.session)
      } finally {
        this.send('Runtime.releaseObjectGroup', { objectGroup: WORLD }, at.session).catch(() => undefined)
      }
      if (owner !== null) {
        at = { node: owner, session: at.session }
        continue
      }
      if (!child) {
        if (!found) break
        const rect = typed || !found.box || !offset.known ? null : this.inWindow({ ...found.box, x: found.box.x + offset.x, y: found.box.y + offset.y }, await view)
        return { element: this.element(found.data, roots, top.url), rect }
      }
      owner = numberOf(rec(await this.send('DOM.getFrameOwner', { frameId: child.frame }, child.parent)).backendNodeId)
      const model = rec(rec(await this.send('DOM.getBoxModel', { backendNodeId: owner }, child.parent).catch(() => null)).model)
      const { content, border } = model
      // Moved only. When it is scaled or turned, a picture might show another part of the page.
      const same = (from: number, to: number, size: unknown): boolean => Array.isArray(border) && Math.abs(Number(border[to]) - Number(border[from]) - Number(size)) <= 1
      if (Array.isArray(content) && same(0, 2, model.width) && same(1, 7, model.height)) {
        offset.x += Number(content[0]) || 0
        offset.y += Number(content[1]) || 0
      } else offset.known = false
      at = { node: owner, session: child.parent }
    }
    throw new Error('not found')
  }

  /** The node as an object in an isolated world of ours, which must belong to a frame of the node's origin. */
  private async resolve(node: number, frame: string, session: string | undefined): Promise<string> {
    const inWorld = async (frameId: string): Promise<string> => {
      // (The name of the last parameter is misspelt in the protocol.) With it a frame can look at the page around it.
      const world = rec(await this.send('Page.createIsolatedWorld', { frameId, worldName: WORLD, grantUniveralAccess: true }, session))
      return objectOf(await this.send('DOM.resolveNode', { backendNodeId: node, executionContextId: numberOf(world.executionContextId), objectGroup: WORLD }, session))
    }
    try {
      return await inWorld(frame)
    } catch {
      // Mostly another port of this computer, whose frame has the page's own process.
    }
    for (const id of framesIn(await this.send('Page.getFrameTree', {}, session))) {
      try {
        return await inWorld(id)
      } catch {
        // not this one
      }
    }
    throw new Error('no such element')
  }

  /** The frame that shows this document, when it is one in the same process; null for the outermost there. */
  private async ownerWithin(document: string, session: string | undefined): Promise<number | null> {
    const id = rec(rec(await this.send('DOM.describeNode', { objectId: document }, session)).node).backendNodeId
    for (const frameId of framesIn(await this.send('Page.getFrameTree', {}, session))) {
      try {
        const owner = numberOf(rec(await this.send('DOM.getFrameOwner', { frameId }, session)).backendNodeId)
        const node = rec(rec(await this.send('DOM.describeNode', { backendNodeId: owner }, session)).node)
        if (rec(node.contentDocument).backendNodeId === id) return owner
      } catch {
        // it just went
      }
    }
    return null
  }

  private async call(code: string, objectId: string, args: unknown[], session: string | undefined, byValue: boolean): Promise<unknown> {
    const r = rec(
      await this.send(
        'Runtime.callFunctionOn',
        { functionDeclaration: code, objectId, arguments: args.map((value) => ({ value })), returnByValue: byValue, objectGroup: WORLD, silent: true },
        session
      )
    )
    if (r.exceptionDetails) throw new Error('the page gave no answer')
    return byValue ? rec(r.result).value : { object: r.result }
  }

  /** Around all the parts of an element: a link can go on in the next line. */
  private async boxOf(objectId: string, session: string | undefined): Promise<PickRect | null> {
    const answer = await this.send('DOM.getContentQuads', { objectId }, session).catch(() => null)
    const quads = rec(answer).quads
    if (!Array.isArray(quads)) return null
    const xs: number[] = []
    const ys: number[] = []
    for (const q of quads.slice(0, 200)) if (Array.isArray(q)) q.slice(0, 8).forEach((n, i) => (i % 2 ? ys : xs).push(Number(n)))
    if (!xs.length || ![...xs, ...ys].every(Number.isFinite)) return null
    const x = Math.min(...xs)
    const y = Math.min(...ys)
    return { x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y }
  }

  /** From the page's pixels to the window's, without what is scrolled out of it. */
  private inWindow(box: PickRect, metrics: unknown): PickRect | null {
    const view = rec(rec(metrics).cssVisualViewport)
    const zoom = Number(view.zoom)
    const width = Number(view.clientWidth)
    const height = Number(view.clientHeight)
    // Zoomed with two fingers, the window shows only a part of what the numbers are about.
    if (!(zoom > 0) || !(width > 0) || !(height > 0) || Math.abs(Number(view.scale) - 1) > 0.01) return null
    // Not more of the page than TYPED looks at, however small it is shown.
    const margin = 8 * Math.min(1, zoom)
    const left = Math.max(0, box.x * zoom)
    const top = Math.max(0, box.y * zoom)
    const right = Math.min(width * zoom, (box.x + box.width) * zoom)
    const bottom = Math.min(height * zoom, (box.y + box.height) * zoom)
    if (!(right - left >= 1) || !(bottom - top >= 1)) return null
    const x = Math.max(0, Math.floor(left - margin))
    const y = Math.max(0, Math.floor(top - margin))
    return { x, y, width: Math.min(Math.floor(width * zoom), Math.ceil(right + margin)) - x, height: Math.min(Math.floor(height * zoom), Math.ceil(bottom + margin)) - y }
  }

  private element(data: Rec, roots: Root[], frameTreeUrl: string): PointedElement {
    const [first, ...around] = roots
    if (!first) throw new Error('no place')
    const { selector, ambiguous } = chosen(first)
    // Innermost first: each root is held by the element that the next one is about.
    const inside = around.map((r, i): PointedPlace => {
      const held = roots[i]!
      const page = held.kind === 'frame' && !held.url.startsWith('about:') ? pathOf(held.url) : ''
      return { kind: held.kind, selector: chosen(r).selector, ...(page ? { page } : {}) }
    })
    const last = roots.at(-1)!.url
    const url = originOf(last) === originOf(frameTreeUrl) ? last : frameTreeUrl
    const text = strOf(data.text)
    const attrs = rec(data.attrs)
    const name = strOf(attrs['aria-label']) || strOf(data.caption) || text || strOf(attrs.alt) || strOf(attrs.placeholder) || strOf(attrs.title)
    const tag = strOf(data.tag).toLowerCase()
    const element = cleanPointed({
      page: this.nameOfPage(url),
      path: pathOf(url),
      tag,
      label: pointedLabel({ tag, type: strOf(attrs.type), role: strOf(attrs.role), name }),
      text,
      selector,
      ...(ambiguous ? { ambiguous: true } : {}),
      ...(inside.length ? { inside: inside.reverse() } : {}),
      html: strOf(data.html),
      size: data.size,
      position: data.position,
      hints: data.hints
    })
    if (!element) throw new Error('not usable')
    return element
  }

  private nameOfPage(url: string): string {
    try {
      const name = this.options.pageName?.(url.replace(/[?#][^]*$/, ''))
      if (name) return name
    } catch {
      // named by its address
    }
    return pathOf(url)
  }
}

// ------------------------------------------------------------------------------------------------------------ pictures

const MAX_SIDE = 800
const MAX_BYTES = 400_000

/** A picture of a part of the window, made small; null when there is none to be had. */
export async function capturePointed(capture: (rect: PickRect) => Promise<PickImage>, rect: PickRect): Promise<PointedPicture | null> {
  try {
    // A window that is minimized may never draw again.
    let image = await within(capture(rect), CAPTURE_MS)
    if (image.isEmpty()) return null
    // Real pixels: on a screen with 200% there are two for each of the window's.
    const { width, height } = image.getSize()
    const scale = MAX_SIDE / Math.max(width, height)
    if (scale < 1) image = image.resize({ width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)), quality: 'good' })
    const size = image.getSize()
    const png = image.toPNG()
    if (png.length && png.length <= MAX_BYTES) return { mime: 'image/png', data: png, ...size }
    for (const quality of [85, 60, 35]) {
      const jpeg = image.toJPEG(quality)
      if (jpeg.length && jpeg.length <= MAX_BYTES) return { mime: 'image/jpeg', data: jpeg, ...size }
    }
    return null
  } catch {
    return null
  }
}

// ------------------------------------------------------------------------------------------- answers that may be hostile

type Rec = Record<string, unknown>
const rec = (v: unknown): Rec => (typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Rec) : {})
const strOf = (v: unknown): string => (typeof v === 'string' ? v.slice(0, 4_000) : '')

function numberOf(v: unknown): number {
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new Error('not a number')
  return v
}

function objectOf(v: unknown): string {
  const id = rec(rec(v).object).objectId
  if (typeof id !== 'string' || !id) throw new Error('no such element')
  return id
}

function frameOf(v: unknown): { id: string; url: string } {
  const frame = rec(rec(rec(v).frameTree).frame)
  if (typeof frame.id !== 'string' || typeof frame.url !== 'string') throw new Error('no page')
  return { id: frame.id, url: frame.url }
}

/** The ids of the frames in a page's frame tree, without the page's own; not too many. */
function framesIn(tree: unknown): string[] {
  const out: string[] = []
  const queue = [rec(rec(tree).frameTree)]
  for (let t = queue.shift(); t && out.length < 50; t = queue.shift()) {
    for (const c of Array.isArray(t.childFrames) ? t.childFrames.slice(0, 50) : []) {
      const id = rec(rec(c).frame).id
      if (typeof id === 'string') out.push(id)
      queue.push(rec(c))
    }
  }
  return out.slice(0, 50)
}

/** scheme://host:port. Not URL.origin: that is "null" for the preview's own scheme. */
function originOf(url: string): string {
  try {
    const u = new URL(url)
    return u.host ? `${u.protocol}//${u.host}` : ''
  } catch {
    return ''
  }
}

/**
 * Path, query and #part. Of a query only the names: a form without a handler puts what was typed there. Of a plain #part
 * the values that look like keys are left out: the text goes into the project's saved messages.
 */
function pathOf(url: string): string {
  try {
    const u = new URL(url)
    if (!u.host) return url.slice(0, 40)
    let path = u.pathname
    try {
      path = decodeURIComponent(path)
    } catch {
      // shown as it is
    }
    const names = (query: string): string => query.replace(/([?&][^=&]*=)[^&]+/g, '$1…')
    const asked = u.hash.indexOf('?')
    const route = asked < 0 ? u.hash : u.hash.slice(0, asked)
    return path + names(u.search) + route.replace(/([&#][^=&#]*(?:token|key|secret|pass|pwd|code|auth|session|sig)[^=&#]*=)[^&#]+/gi, '$1…') + (asked < 0 ? '' : names(u.hash.slice(asked)))
  } catch {
    return ''
  }
}

// ----------------------------------------------------------------------------------------------------------- selectors

/** One element between the picked one and its root, as the page's side describes it. */
export interface Level {
  tag: string
  id: string
  classes: string[]
  /** Attributes that say what the element is. */
  attrs: Record<string, string>
  /** Its place among its siblings of the same kind (from 1); 0 when it is the only one, -1 when that is not known. */
  nth: number
}

interface Root {
  kind: 'shadow' | 'frame'
  url: string
  tries: string[]
  /** The index in `tries` of the first that finds only this element. */
  pick?: unknown
}

const NAMING = ['data-testid', 'data-test', 'data-cy', 'data-component', 'name', 'aria-label', 'alt', 'placeholder', 'href'] as const

function rootsOf(v: unknown): Root[] {
  if (!Array.isArray(v)) return []
  // One more than may be kept: cut here, a way that is too long would pass for a whole one.
  return v.slice(0, POINTED_LIMITS.inside + 2).map((r): Root => {
    const { kind, url, chain } = rec(r)
    const levels = (Array.isArray(chain) ? chain : []).slice(0, 60).map((l): Level => {
      const x = rec(l)
      const attrs = rec(x.attrs)
      return {
        tag: strOf(x.tag),
        id: strOf(x.id),
        classes: (Array.isArray(x.classes) ? x.classes : []).slice(0, 20).map(strOf),
        attrs: Object.fromEntries(NAMING.flatMap((k) => (typeof attrs[k] === 'string' && attrs[k] ? [[k, strOf(attrs[k])]] : []))),
        nth: typeof x.nth === 'number' && Number.isInteger(x.nth) ? x.nth : -1
      }
    })
    return { kind: kind === 'shadow' ? 'shadow' : 'frame', url: strOf(url), tries: selectorsFor(levels, kind === 'shadow') }
  })
}

function chosen(r: Root): { selector: string; ambiguous: boolean } {
  const i = r.pick
  const found = typeof i === 'number' && Number.isInteger(i) ? r.tries[i] : undefined
  // The last ones say exactly where the element is; the first one at least says what it is.
  return found ? { selector: found, ambiguous: false } : { selector: r.tries[0] ?? '', ambiguous: true }
}

/** Names a tool made up: they are different after the next build, or on every load, and are not in the source. */
export function looksGenerated(name: string): boolean {
  if (!/^-?[A-Za-z_][\w-]*$/.test(name) || name.length > 40) return true
  // Styled Components, Emotion, styled-jsx, Svelte, Angular, Vue, and the ids of widget libraries.
  if (/^(sc|css|jsx|svelte|emotion|jss|ng|v|radix|headlessui|react-select|react-aria|mui|mantine|chakra|el-id|rc|yui)[-_].*\d|^(ember|ext-gen|makeStyles)/i.test(name)) return true
  if (/^_?r_?[0-9a-z]{1,4}_?$/i.test(name) && /\d/.test(name)) return true
  if (/\d{4,}/.test(name)) return true
  // A piece of a hash: letters and digits mixed (CSS modules: Button_root__x7Gh2), or a long run of hexadecimal.
  return name.split(/[-_]+/).some((part) => (part.length >= 5 && /\d[a-z]+\d|[a-z]\d+[a-z]/i.test(part)) || /^(?=.*\d)[0-9a-f]{6,}$/i.test(part)) || /__[A-Za-z0-9+]*(?:[a-z][A-Z]|[A-Z]{2}|\d)[A-Za-z0-9]*$/.test(name)
}

/** What an element is now, or how it looks: not what it is called. */
const PASSING = /^(active|selected|current|open(ed)?|closed?|show(n|ing)?|hidden|hide|visible|disabled|enabled|focus(ed)?|hover(ed)?|loading|loaded|animate.*|fade.*|is-.*|has-.*|js-.*)$/i
/** Classes of Tailwind and the like: a known word with a measure or a colour. "top-4" is one, "top-bar" is a name. */
const MEASURE =
  '(\\d[\\w-]*|px|auto|full|screen|none|fit|min|max|xs|sm|base|md|lg|\\d?xl|center|left|right|top|bottom|start|end|between|around|evenly|stretch|baseline|col|row|wrap|nowrap|reverse|bold|semibold|medium|normal|light|thin|tight|white|black|transparent|current|inherit|(gray|grey|slate|zinc|red|orange|amber|yellow|green|teal|cyan|blue|indigo|violet|purple|pink|rose)-\\d+|primary|secondary|muted|success|danger|warning|pointer|hidden|visible|scroll|cover|contain)'
const LOOKS = new RegExp(
  `^-?([mp][xytrbl]?|w|h|min-[wh]|max-[wh]|gap(-[xy])?|space-[xy]|text|bg|border(-[xytrbl])?|rounded(-[trbl]{1,2})?|shadow|font|leading|tracking|flex|grid(-cols|-rows)?|col(-span)?|row(-span)?|items|justify|self|content|z|top|left|right|bottom|inset(-[xy])?|opacity|overflow(-[xy])?|transition|duration|ease|cursor|object|ring|outline|d|float|align|order|size)-${MEASURE}$` +
    '|^(flex|grid|row|col|block|inline|inline-block|inline-flex|contents|absolute|relative|fixed|sticky|static|container|border|rounded|shadow|transition|truncate|uppercase|lowercase|capitalize|italic|underline|antialiased|group|peer|clearfix)$'
)

const usefulClasses = (l: Level): string[] => l.classes.filter((c) => !looksGenerated(c) && !PASSING.test(c) && !LOOKS.test(c)).slice(0, 3)

/** Letters that need no escaping in CSS; a name with others is not used. */
const plainTag = (tag: string): string => (/^[A-Za-z][\w-]*$/.test(tag) ? tag : '*')

function names(l: Level): { strong: string[]; weak: string[] } {
  const tag = plainTag(l.tag)
  const strong: string[] = []
  const weak: string[] = []
  if (!looksGenerated(l.id)) strong.push(`#${l.id}`)
  // The name of a component says more than its classes.
  if (tag.includes('-')) strong.push(tag)
  const classes = usefulClasses(l)
  const byAttr = (k: string): void => {
    const v = l.attrs[k]
    // eslint-disable-next-line no-control-regex
    if (v && v.length <= 60 && !/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e]/.test(v) && !/\d{5,}/.test(v)) strong.push(`${tag}[${k}="${v.replace(/["\\]/g, '\\$&')}"]`)
  }
  for (const k of NAMING.slice(0, 4)) byAttr(k)
  for (const c of classes) strong.push(`${tag}.${c}`)
  if (classes.length > 1) strong.push(`${tag}.${classes.join('.')}`)
  for (const k of NAMING.slice(4)) byAttr(k)
  weak.push(tag)
  return { strong, weak }
}

const withPlace = (l: Level): string => {
  const { strong, weak } = names(l)
  const name = strong.find((s) => s.includes('.')) ?? weak[0]!
  return l.nth > 0 ? `${name}:nth-of-type(${l.nth})` : name
}

/**
 * Selectors to try for the first level, best first: a name of its own, then its name in the closest ancestor that has
 * one, then the exact path. Which of them finds only this element is for the page to say.
 */
export function selectorsFor(chain: readonly Level[], shadow = false): string[] {
  const [self, ...above] = chain
  if (!self) return []
  const mine = names(self)
  const out = [...mine.strong, ...mine.weak]
  const anchors = above.map((l, i) => ({ i, name: names(l).strong[0] })).filter((a) => a.name)
  for (const a of anchors.slice(0, 6)) for (const s of [...mine.strong.slice(0, 2), ...mine.weak]) out.push(`${a.name} ${s}`)
  // `count` levels from the picked one upwards, as a path.
  const path = (count: number): string => chain.slice(0, count).map(withPlace).reverse().join(' > ')
  for (const a of anchors.slice(0, 3)) {
    out.push(`${a.name} > ${path(a.i + 1)}`)
    if (a.i > 0) out.push(`${a.name} ${path(1)}`)
  }
  const top = chain.findIndex((l) => l.tag === 'body')
  out.push(shadow ? `:host > ${path(chain.length)}` : path(top < 0 ? chain.length : top + 1))
  return [...new Set(out)].filter((s) => s.length <= POINTED_LIMITS.selector && keptWhole(s)).slice(0, 60)
}

// ---------------------------------------------------------------------------------------------------- the page's side

/**
 * The start of each function below: the DOM's own getters, so that nothing of the page's is asked. `this` is the element.
 * They are text because a bundler may change functions (names, helpers) that have to work on their own.
 */
const DOM = `
  const get = (C, k) => { const f = Object.getOwnPropertyDescriptor(C.prototype, k).get; return (o) => f.call(o) }
  const parentOf = get(Node, 'parentNode'), docOf = get(Node, 'ownerDocument'), kindOf = get(Node, 'nodeType'), valueOf = get(Node, 'nodeValue')
  const firstOf = get(Node, 'firstChild'), nextOf = get(Node, 'nextSibling'), nameOf = get(Element, 'localName'), attrsOf = get(Element, 'attributes')
  const shadowOf = get(Element, 'shadowRoot'), hostOf = get(ShadowRoot, 'host'), viewOf = get(Document, 'defaultView'), urlOf = get(Document, 'URL')
  const attr = (e, k) => (Element.prototype.getAttribute.call(e, k) ?? '').slice(0, 400)
  const has = (e, k) => Element.prototype.hasAttribute.call(e, k)
  const rootOf = (e) => Node.prototype.getRootNode.call(e)
  const boxOf = (e) => Element.prototype.getBoundingClientRect.call(e)
  const upFrom = (e) => { const p = parentOf(e); if (!p) return null; const k = kindOf(p); if (k === 1) return p; if (k !== 11) return null; try { return hostOf(p) } catch { return null } }
  const frameOf = (d) => { const w = viewOf(d); try { return w ? w.frameElement : null } catch { return null } }
  // Frames without an address of their own were filled by the page around them.
  const isOwn = (url, origin) => /^(about|data|blob):/i.test(url) || (!!origin && url.startsWith(origin + '/'))
`

/** Gives the element that was meant. origin: the app's own. climb: from a part of a button to the button. */
const LIFT = `function (origin, climb) {${DOM}
  let e = this
  // An icon that a style sheet draws
  try { e = get(CSSPseudoElement, 'element')(e) } catch {}
  if (kindOf(e) === 9) e = get(Document, 'documentElement')(e)
  while (e && kindOf(e) !== 1) e = kindOf(e) === 11 ? hostOf(e) : parentOf(e)
  const picked = e
  for (let d = docOf(e), i = 0; d && i < 20; i++) {
    const owner = frameOf(d)
    if (!owner) break
    if (!isOwn(urlOf(d), origin)) e = owner
    d = docOf(owner)
  }
  if (!climb || e !== picked) return e
  const large = (x) => { const b = boxOf(x); return Math.min(b.width, b.height) > 48 }
  // Not instanceof: an element of another frame has another SVGElement.
  const drawn = (x) => { try { get(SVGElement, 'ownerSVGElement')(x); return true } catch { return false } }
  let svg = null
  for (let x = e, i = 0; x && i < 50 && drawn(x); x = upFrom(x), i++) if (nameOf(x) === 'svg') svg = x
  if (svg && !large(svg)) e = svg
  if (nameOf(e) === 'option' || nameOf(e) === 'optgroup') for (let x = e, i = 0; x && i < 3; x = upFrom(x), i++) if (nameOf(x) === 'select') return x
  // A picture in a link is mostly meant itself; an icon is not.
  if ((svg || /^(img|picture|video|canvas)$/.test(nameOf(e))) && large(svg || e)) return e
  const press = (x) => { const n = nameOf(x); return n === 'button' || n === 'summary' || (n === 'a' && has(x, 'href')) || /^(button|link|tab|menuitem|menuitemcheckbox|menuitemradio|checkbox|switch|radio)$/.test(attr(x, 'role')) }
  for (let x = e, i = 0; x && i < 12; x = upFrom(x), i++) {
    if (!press(x)) continue
    // A card that can be clicked as a whole is not a button: its heading is a heading.
    return x === e || Element.prototype.querySelector.call(x, 'h1,h2,h3,h4,h5,h6,p,ul,ol,dl,table,article,section,figure,blockquote,form,video,iframe') ? e : x
  }
  return e
}`

/**
 * Describes the element. Every loop has an end and every text is cut: the page can be as large as it likes.
 * address: the page's own, which a frame of another process can't see.
 */
const READ = `function (origin, address) {${DOM}
  const e = this
  // A form without a handler puts what was typed into the address, and pages repeat their address in links and forms.
  const plain = (v) => { let s = v.replace(/\\+/g, ' '); for (let i = 0; i < 3; i++) try { s = decodeURIComponent(s) } catch { break } return s.trim().toLowerCase() }
  const QUERY = /([?&#][^=?&#\\s"'<>]*=)([^&#\\s"'<>]+)/g
  const sent = new Set()
  const note = (url) => {
    const [before, ...part] = url.slice(0, 4000).split('#')
    for (const s of [before, part.join('#')]) if (s.includes('?')) for (const m of s.slice(s.indexOf('?')).matchAll(QUERY)) { const v = plain(m[2]); if (v) sent.add(v) }
  }
  note(address)
  for (let d = docOf(e), i = 0; d && i < 20; i++) { note(urlOf(d)); const f = frameOf(d); d = f && docOf(f) }
  const isSent = (v) => { const p = plain(v); if (sent.has(p)) return true; for (const s of sent) if (s.length > 2 && p.includes(s)) return true; return false }
  const unsent = (text) => sent.size ? text.replace(QUERY, (all, name, v) => isSent(v) ? name + '…' : all) : text
  const typing = (x) => { const n = nameOf(x); if (n === 'input') return !/^(button|submit|reset|image|checkbox|radio)$/i.test(attr(x, 'type')); return n === 'textarea' }
  const edited = (x) => { try { return get(HTMLElement, 'isContentEditable')(x) } catch { return false } }
  // (selectedcontent: the browser copies the choice of a drop-down list there.)
  const quiet = (x) => /^(script|style|noscript|template|head|iframe|object|textarea|selectedcontent)$/.test(nameOf(x))
  const listOf = (x, max) => {
    const all = attrsOf(x), n = Math.min(get(NamedNodeMap, 'length')(all), max), out = []
    for (let i = 0; i < n; i++) { const a = NamedNodeMap.prototype.item.call(all, i); out.push([get(Attr, 'name')(a).slice(0, 60), unsent(get(Attr, 'value')(a).slice(0, 2000)).slice(0, 400)]) }
    return out
  }
  // Scripts copy what is typed to attributes too, so a field only shows the ones that say what it is.
  const may = (x, k) => typing(x) || edited(x)
    ? /^(id|class|name|type|placeholder|autocomplete|aria-label|aria-labelledby|role|required|minlength|maxlength|min|max|step|pattern|rows|cols|for|data-(testid|test|cy|component)|contenteditable)$/i.test(k)
    : !/valu/i.test(k) || /^(input|button|option|li)$/.test(nameOf(x))
  const inline = /^(a|abbr|b|bdi|bdo|cite|code|em|font|i|kbd|label|mark|q|s|small|span|strong|sub|sup|time|u|var|wbr)$/

  const textOf = (from, max) => {
    let out = '', seen = 0
    const walk = (x, depth) => {
      if (!x || out.length >= max || ++seen > 2000 || depth > 60) return
      const k = kindOf(x)
      if (k === 3) { const t = unsent(valueOf(x).slice(0, max * 4)).replace(/\\s+/g, ' '); out += / $/.test(out) ? t.trimStart() : t; return }
      if (k !== 1 && k !== 11) return
      const gap = k === 1 && !inline.test(nameOf(x))
      if (k === 1) {
        if (quiet(x) || edited(x)) return
        if (x !== from && Element.prototype.checkVisibility && !Element.prototype.checkVisibility.call(x)) return
        if (gap && !/ $/.test(out)) out += ' '
        const inner = shadowOf(x)
        if (inner) walk(inner, depth + 1)
      }
      for (let c = firstOf(x); c && out.length < max && seen <= 2000; c = nextOf(c)) walk(c, depth + 1)
      if (gap && !/ $/.test(out)) out += ' '
    }
    walk(from, 0)
    return out.replace(/\\s+/g, ' ').trim().slice(0, max)
  }

  const htmlOf = (from, max) => {
    let out = '', seen = 0
    const full = () => out.length >= max || seen > 300
    const walk = (x, depth) => {
      if (full() || depth > 30) return
      seen++
      const k = kindOf(x)
      if (k === 3) { out += unsent(valueOf(x).slice(0, 2000)).slice(0, 300).replace(/^\\s*\\n\\s*$/, '').replace(/\\s+/g, ' ').replace(/&/g, '&amp;').replace(/</g, '&lt;'); return }
      if (k !== 1) return
      const n = nameOf(x)
      out += '<' + n.slice(0, 60)
      for (const [a, v] of listOf(x, 24)) {
        if (!may(x, a)) continue
        const most = /^(d|points|srcdoc|srcset|integrity)$/.test(a) || /^data:/i.test(v) ? 24 : 120
        out += ' ' + a + (v ? '="' + (v.length > most ? v.slice(0, most) + '…' : v).replace(/&/g, '&amp;').replace(/"/g, '&quot;') + '"' : '')
        if (full()) return
      }
      out += '>'
      if (/^(area|br|col|embed|hr|img|input|link|meta|source|track|wbr)$/.test(n)) return
      if (firstOf(x) && (quiet(x) || edited(x))) out += '…'
      else for (let c = firstOf(x); c && !full(); c = nextOf(c)) walk(c, depth + 1)
      if (!full()) out += '</' + n.slice(0, 60) + '>'
    }
    walk(from, 0)
    return full() ? out.slice(0, max) + '…' : out
  }

  const describe = (x) => {
    const attrs = {}
    for (const k of ['data-testid', 'data-test', 'data-cy', 'data-component', 'name', 'aria-label', 'alt', 'placeholder', 'href']) if (has(x, k) && may(x, k)) {
      const v = attr(x, k)
      // Without the value the selector would find nothing: another one is used.
      if (unsent(v) === v) attrs[k] = v
    }
    const n = nameOf(x)
    const before = get(Element, 'previousElementSibling'), after = get(Element, 'nextElementSibling')
    let nth = 1, more = false, steps = 0
    for (let s = before(x); s && steps <= 3000; s = before(s), steps++) if (nameOf(s) === n) nth++
    if (nth === 1) for (let s = after(x); s && !more && steps <= 3000; s = after(s), steps++) more = nameOf(s) === n
    return { tag: n.slice(0, 60), id: attr(x, 'id'), classes: attr(x, 'class').split(/\\s+/).filter(Boolean).slice(0, 20), attrs, nth: steps > 3000 ? -1 : nth === 1 && !more ? 0 : nth }
  }

  const roots = []
  let foreign = false, top = false
  for (let x = e; x && roots.length < 10; ) {
    const chain = []
    let last = x
    for (let y = x; y && kindOf(y) === 1; y = parentOf(y)) { last = y; if (chain.length < 60) chain.push(describe(y)) }
    const root = parentOf(last)
    if (root && kindOf(root) === 11) { roots.push({ kind: 'shadow', url: '', chain }); x = hostOf(root); continue }
    const d = docOf(x), url = urlOf(d).slice(0, 2000)
    roots.push({ kind: 'frame', url, chain })
    x = frameOf(d)
    if (!x) {
      const w = viewOf(d)
      foreign = !isOwn(url, origin)
      top = !!w && w.parent === w
    }
  }

  const attrs = {}
  for (const k of ['type', 'role', 'alt', 'aria-label', 'title', 'placeholder']) if (has(e, k) && may(e, k)) attrs[k] = unsent(attr(e, k))
  let caption = ''
  for (const C of [HTMLInputElement, HTMLSelectElement, HTMLTextAreaElement]) {
    try { const l = get(C, 'labels')(e); if (l && l.length) caption = textOf(NodeList.prototype.item.call(l, 0), 100); break } catch {}
  }
  const n = nameOf(e)
  let text = n === 'select' ? '' : textOf(e, 400)
  if (n === 'input' && /^(button|submit|reset)$/i.test(attr(e, 'type'))) text = unsent(attr(e, 'value'))
  const data = {}
  for (const [k, v] of listOf(e, 60)) if (/^data-/.test(k) && v && may(e, k) && Object.keys(data).length < 4) data[k] = v
  const box = boxOf(e), view = viewOf(docOf(e))
  return {
    tag: n, text, caption, attrs, html: htmlOf(e, 640), roots, foreign, top,
    size: { width: box.width, height: box.height },
    position: { x: box.left + view.scrollX, y: box.top + view.scrollY },
    hints: { id: attr(e, 'id'), classes: attr(e, 'class').split(/\\s+/).filter(Boolean).slice(0, 6), data }
  }
}`

/**
 * Whether something that was typed is where the picture would be, or may be. A field with a value counts, whoever filled
 * it in: scripts copy what is typed to the attribute of the first value. came: `this` is the frame that was looked into.
 * (What a page hides from everyone, in a closed shadow root below the element, is not found.)
 */
const TYPED = `function (came) {${DOM}
  const end = Date.now() + 500
  const isFrame = (n) => /^(iframe|frame|object|embed)$/.test(n)
  const inside = (x, n) => { try { return get({ iframe: HTMLIFrameElement, frame: HTMLFrameElement, object: HTMLObjectElement }[n], 'contentDocument')(x) } catch { return null } }
  // Whether it is not the choice the page came with.
  const chose = (x) => {
    const all = get(HTMLSelectElement, 'options')(x), n = get(HTMLCollection, 'length')(all), several = get(HTMLSelectElement, 'multiple')(x) || get(HTMLSelectElement, 'size')(x) > 1
    let first = -1, usual = -1
    for (let i = 0; i < n; i++) {
      if (Date.now() > end) return true
      const o = HTMLCollection.prototype.item.call(all, i), d = get(HTMLOptionElement, 'defaultSelected')(o)
      if (several && get(HTMLOptionElement, 'selected')(o) !== d) return true
      if (d) usual = i
      const p = parentOf(o)
      if (first < 0 && !has(o, 'disabled') && !(nameOf(p) === 'optgroup' && has(p, 'disabled'))) first = i
    }
    return !several && get(HTMLSelectElement, 'selectedIndex')(x) !== (usual < 0 ? first : usual)
  }
  const filled = (x, n) => {
    if (n === 'input') return !/^(button|submit|reset|image|checkbox|radio|range|color|hidden)$/i.test(attr(x, 'type')) && (!!get(HTMLInputElement, 'value')(x) || get(ValidityState, 'badInput')(get(HTMLInputElement, 'validity')(x)))
    if (n === 'textarea') return !!get(HTMLTextAreaElement, 'value')(x)
    if (n === 'select') return chose(x)
    try { return get(HTMLElement, 'isContentEditable')(x) && /\\S/.test(get(Node, 'textContent')(x)) } catch { return false }
  }
  // Fields keep to their box, but text that is edited in place can run out of it.
  const spread = (x) => {
    const b = boxOf(x), s = getComputedStyle(x)
    if (s.overflowX !== 'visible' && s.overflowY !== 'visible') return b
    const r = Document.prototype.createRange.call(docOf(x))
    Range.prototype.selectNodeContents.call(r, x)
    const t = Range.prototype.getBoundingClientRect.call(r)
    if (!(t.width > 0 && t.height > 0)) return b
    if (!(b.width > 0 && b.height > 0)) return t
    const left = Math.min(b.left, t.left), top = Math.min(b.top, t.top), right = Math.max(b.right, t.right), bottom = Math.max(b.bottom, t.bottom)
    return { left, top, right, bottom, width: right - left, height: bottom - top }
  }
  // A little more than the picture shows, in the pixels of this document: a frame may be shown smaller than it is.
  const marginIn = (d) => {
    let shown = 1
    for (let f = frameOf(d), i = 0; f && i < 20; f = frameOf(docOf(f)), i++) { const b = boxOf(f); shown *= Math.min(1, b.width / get(HTMLElement, 'offsetWidth')(f), b.height / get(HTMLElement, 'offsetHeight')(f)) }
    return shown > 0 ? 24 / shown : Infinity
  }
  let margin = 24
  // box: null for all of it
  const near = (b, box) => b.width > 0 && b.height > 0 && (!box || (b.left < box.right + margin && b.right > box.left - margin && b.top < box.bottom + margin && b.bottom > box.top - margin))
  const some = (from, box, skip) => {
    for (let c = firstOf(from); c; c = nextOf(c)) {
      if (Date.now() > end) return true
      if (kindOf(c) !== 1 || c === skip) continue
      const n = nameOf(c), shadow = shadowOf(c)
      if (isFrame(n)) { if (near(boxOf(c), box)) { const d = inside(c, n); if (!d || some(d, null, null)) return true } }
      else if (filled(c, n) && near(spread(c), box)) return true
      if ((shadow && some(shadow, box, skip)) || some(c, box, skip)) return true
    }
    return false
  }
  try {
    let box = boxOf(this)
    for (let x = this, skip = came ? this : null, i = 0; x && i < 20; i++) {
      const root = rootOf(x)
      margin = marginIn(docOf(x))
      if (some(root, box, skip)) return true
      if (kindOf(root) === 11) { x = hostOf(root); continue }
      x = skip = frameOf(root)
      // With CSS zoom on a frame the protocol gives a wrong place for what is in it.
      if (x && get(Element, 'currentCSSZoom')(x) !== 1) return true
      if (x) box = boxOf(x)
    }
    return false
  } catch { return true }
}`

/** The document of the element, or of the outermost frame around it that can be seen from there. */
const DOCUMENT = `function () {${DOM}
  let d = docOf(this)
  for (let i = 0, f = frameOf(d); f && i < 20; i++, f = frameOf(d)) d = docOf(f)
  return d
}`

/** For each root, the index of the first selector that finds this element and nothing else in it. */
const CHECK = `function (lists) {${DOM}
  const end = Date.now() + 500, out = []
  let x = this
  for (const tries of lists) {
    if (!x) break
    const root = rootOf(x), shadow = kindOf(root) === 11
    const find = shadow ? DocumentFragment.prototype.querySelectorAll : Document.prototype.querySelectorAll
    let found = -1
    for (let i = 0; i < tries.length && Date.now() < end; i++) {
      try { const all = find.call(root, tries[i]); if (get(NodeList, 'length')(all) === 1 && NodeList.prototype.item.call(all, 0) === x) { found = i; break } } catch {}
    }
    out.push(found)
    x = shadow ? hostOf(root) : frameOf(root)
  }
  return out
}`
