// Just enough of a DOM for react-dom to run a component in the node environment (the app has no jsdom): elements, text,
// attributes, the focused element, and events that go down and up the tree as in a browser. No layout and no styles.
import { vi } from 'vitest'

interface MiniEvent {
  type: string
  target: MiniNode
  defaultPrevented: boolean
  [key: string]: unknown
}
type Listener = (e: MiniEvent) => void

let active: MiniNode | null = null

/** A backslash in a selector starts an escape, as in a browser: `\a` is a line break, `\m` is an m. */
const unescaped = (text: string): string =>
  text.replace(/\\([0-9a-f]{1,6})\s?|\\(.)/gi, (_all, hex: string | undefined, char: string) => (hex ? String.fromCodePoint(parseInt(hex, 16)) : char))

/** One selector without a comma, such as `.a [b="c"]` or `button`. */
function fits(node: MiniNode, selector: string): boolean {
  const parts = selector.trim().split(/\s+(?![^[]*\])/)
  const last = parts.pop()!
  const own = (last.match(/^[a-z][\w-]*|[.#][\w-]+|\[[^\]]+\]/gi) ?? []).every((p) => {
    if (p[0] === '.') return (node.getAttribute('class') ?? '').split(' ').includes(p.slice(1))
    if (p[0] === '#') return node.getAttribute('id') === p.slice(1)
    if (p[0] !== '[') return node.nodeName === p.toUpperCase()
    const [name, value] = p.slice(1, -1).split('=')
    return value === undefined ? node.hasAttribute(name!) : node.getAttribute(name!) === unescaped(value.replace(/^"|"$/g, ''))
  })
  if (!own || (last.includes(':not(:disabled)') && node.hasAttribute('disabled'))) return false
  if (parts.length === 0) return true
  for (let up = node.parentNode; up; up = up.parentNode) if (up.nodeType === 1 && fits(up, parts.join(' '))) return true
  return false
}

export class MiniNode {
  parentNode: MiniNode | null = null
  childNodes: MiniNode[] = []
  attributes: Record<string, string> = {}
  style: Record<string, unknown> = { setProperty: () => undefined }
  dataset: Record<string, string> = {}
  namespaceURI = 'http://www.w3.org/1999/xhtml'
  nodeValue: string | null = null
  scrollTop = 0
  scrollHeight = 0
  clientHeight = 600
  clientWidth = 800
  clientLeft = 0
  clientTop = 0
  tagName: string
  private listeners: { type: string; fn: Listener; capture: boolean }[] = []
  constructor(readonly nodeType: number, readonly nodeName: string, readonly ownerDocument: MiniNode | null) {
    this.tagName = nodeName
  }
  get firstChild(): MiniNode | null {
    return this.childNodes[0] ?? null
  }
  get lastChild(): MiniNode | null {
    return this.childNodes.at(-1) ?? null
  }
  get nextSibling(): MiniNode | null {
    const all = this.parentNode?.childNodes ?? []
    return all[all.indexOf(this) + 1] ?? null
  }
  get parentElement(): MiniNode | null {
    return this.parentNode?.nodeType === 1 ? this.parentNode : null
  }
  get children(): MiniNode[] {
    return this.childNodes.filter((c) => c.nodeType === 1)
  }
  get isConnected(): boolean {
    let top: MiniNode = this
    while (top.parentNode) top = top.parentNode
    return top.nodeType === 9
  }
  get textContent(): string {
    return this.nodeValue ?? this.childNodes.map((c) => c.textContent).join('')
  }
  set textContent(text: string) {
    if (this.nodeType === 3) this.nodeValue = text
    else {
      for (const c of [...this.childNodes]) this.removeChild(c)
      if (text) this.appendChild(textNode(text, this.ownerDocument))
    }
  }
  insertBefore(child: MiniNode, before: MiniNode | null): MiniNode {
    child.parentNode?.removeChild(child)
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, child)
    child.parentNode = this
    return child
  }
  appendChild(child: MiniNode): MiniNode {
    return this.insertBefore(child, null)
  }
  removeChild(child: MiniNode): MiniNode {
    // As in a browser, the focus goes with the element that had it.
    if (active && child.contains(active)) active = null
    this.childNodes.splice(this.childNodes.indexOf(child), 1)
    child.parentNode = null
    return child
  }
  contains(other: MiniNode | null): boolean {
    for (let n = other; n; n = n.parentNode) if (n === this) return true
    return false
  }
  setAttribute(name: string, value: unknown): void {
    this.attributes[name] = String(value)
    if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-(.)/g, (_all, c: string) => c.toUpperCase())] = String(value)
  }
  removeAttribute(name: string): void {
    delete this.attributes[name]
  }
  getAttribute(name: string): string | null {
    return this.attributes[name] ?? null
  }
  hasAttribute(name: string): boolean {
    return name in this.attributes
  }
  matches(selector: string): boolean {
    return selector.split(',').some((s) => fits(this, s))
  }
  closest(selector: string): MiniNode | null {
    for (let n: MiniNode | null = this; n; n = n.parentElement) if (n.matches(selector)) return n
    return null
  }
  /** Every element below this one, in document order. */
  all(): MiniNode[] {
    return this.children.flatMap((c) => [c, ...c.all()])
  }
  querySelectorAll(selector: string): MiniNode[] {
    return this.all().filter((n) => n.matches(selector))
  }
  querySelector(selector: string): MiniNode | null {
    return this.querySelectorAll(selector)[0] ?? null
  }
  getElementById(id: string): MiniNode | null {
    return this.all().find((n) => n.getAttribute('id') === id) ?? null
  }
  get id(): string {
    return this.getAttribute('id') ?? ''
  }
  get options(): MiniNode[] {
    return this.querySelectorAll('option')
  }
  getBoundingClientRect(): object {
    return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 }
  }
  addEventListener(type: string, fn: Listener, o?: boolean | { capture?: boolean }): void {
    this.listeners.push({ type, fn, capture: typeof o === 'object' ? !!o.capture : !!o })
  }
  removeEventListener(type: string, fn: Listener): void {
    this.listeners = this.listeners.filter((l) => l.type !== type || l.fn !== fn)
  }
  /** Sends an event as the browser does: down to this element, then back up, the window last. */
  fire(type: string, extra: object = {}): MiniEvent {
    let stopped = false
    const e: MiniEvent = {
      type, target: this, defaultPrevented: false, bubbles: true, cancelable: true, timeStamp: Date.now(),
      preventDefault: () => (e.defaultPrevented = true), stopPropagation: () => (stopped = true), ...extra
    }
    const path: MiniNode[] = []
    for (let n: MiniNode | null = this; n; n = n.parentNode) path.push(n)
    const run = (n: MiniNode, capture: boolean): void => {
      if (!stopped) for (const l of [...n.listeners]) if (l.type === type && l.capture === capture) l.fn(e)
    }
    for (const n of [...path].reverse()) run(n, true)
    for (const n of path) run(n, false)
    if (!stopped) for (const fn of windowListeners[type] ?? []) fn(e)
    return e
  }
  focus(): void {
    if (this.hasAttribute('disabled') || this.closest('[inert]')) return
    active = this
    this.fire('focusin')
  }
  blur(): void {
    if (active === this) active = null
  }
  select(): void {}
  scrollIntoView(): void {}
  /** A click, on a control that can be pressed. */
  click(): void {
    if (this.hasAttribute('disabled')) throw new Error(`disabled: ${this.textContent}`)
    const box = this as unknown as { type?: string; checked?: boolean }
    if (box.type === 'checkbox') box.checked = !box.checked // as a browser does before anyone hears of it
    this.fire('click', { button: 0 })
  }
  key(key: string, extra: object = {}): MiniEvent {
    return this.fire('keydown', { key, ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, ...extra })
  }
  fill(text: string): void {
    ;(this as unknown as { value: string }).value = text
    this.fire('input')
  }
  /** The control with this name: its label, else its text. */
  named(name: string): MiniNode | undefined {
    return this.querySelectorAll('button, input, select, textarea').find((n) => (n.getAttribute('aria-label') ?? n.textContent.trim()) === name)
  }
}

let windowListeners: Record<string, Listener[]> = {}

function textNode(text: string, doc: MiniNode | null): MiniNode {
  const n = new MiniNode(3, '#text', doc)
  n.nodeValue = text
  return n
}

export const focused = (): MiniNode | null => active

/** Makes `document` and `window` for react-dom and gives an element to mount in. Call it before react-dom/client is imported. */
export function miniDom(win: object = {}): MiniNode {
  active = null
  windowListeners = {}
  const doc = new MiniNode(9, '#document', null)
  const make = (tag: string): MiniNode => Object.assign(new MiniNode(1, tag.toUpperCase(), doc), tag === 'input' ? { type: 'text' } : {})
  const html = doc.appendChild(make('html'))
  const body = html.appendChild(make('body'))
  const window = {
    document: doc,
    HTMLIFrameElement: class {},
    getSelection: () => ({}),
    matchMedia: () => ({ matches: false, addEventListener: () => undefined, removeEventListener: () => undefined }),
    addEventListener: (type: string, fn: Listener) => void (windowListeners[type] ??= []).push(fn),
    removeEventListener: (type: string, fn: Listener) => void (windowListeners[type] = (windowListeners[type] ?? []).filter((f) => f !== fn)),
    dispatchEvent: (e: MiniEvent) => (windowListeners[e.type] ?? []).forEach((fn) => fn(e)),
    ...win
  }
  Object.assign(html, { classList: { toggle: () => undefined } })
  Object.assign(doc, {
    body,
    hasFocus: () => true,
    compatMode: 'CSS1Compat',
    oninput: null, // tells React that input events work here
    documentElement: html,
    createElement: make,
    createElementNS: (_ns: string, tag: string) => make(tag),
    createTextNode: (text: string) => textNode(text, doc),
    defaultView: window
  })
  Object.defineProperty(doc, 'activeElement', { get: () => active ?? body })
  vi.stubGlobal('window', window)
  vi.stubGlobal('document', doc)
  vi.stubGlobal('HTMLInputElement', class {})
  vi.stubGlobal('HTMLTextAreaElement', class {})
  vi.stubGlobal('HTMLFormElement', class {})
  vi.stubGlobal('ResizeObserver', class { observe(): void {} disconnect(): void {} })
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  return body.appendChild(make('div'))
}
