/// <reference lib="dom" />
// Just enough of a DOM for react-dom to mount a component in the node environment (the app has no jsdom): elements, text,
// attributes and the focused element. No layout and no events: `click` and `press` call the handlers React has.
import { vi } from 'vitest'

export class MiniNode {
  body?: MiniNode
  parentNode: MiniNode | null = null
  childNodes: MiniNode[] = []
  attributes: Record<string, string> = {}
  style: Record<string, unknown> = { setProperty: () => undefined }
  namespaceURI = 'http://www.w3.org/1999/xhtml'
  nodeValue: string | null = null
  tagName: string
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
    const at = before ? this.childNodes.indexOf(before) : this.childNodes.length
    this.childNodes.splice(at, 0, child)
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
    if (name === 'disabled' && active === this) active = null
  }
  removeAttribute(name: string): void {
    delete this.attributes[name]
  }
  getAttribute(name: string): string | null {
    return this.attributes[name] ?? null
  }
  addEventListener(): void {}
  removeEventListener(): void {}
  focus(): void {
    if (!('disabled' in this.attributes)) active = this
  }
  all(test: (n: MiniNode) => boolean): MiniNode[] {
    return this.childNodes.flatMap((c) => [...(test(c) ? [c] : []), ...c.all(test)])
  }
  /** Of a <select>: React marks the chosen one. */
  get options(): MiniNode[] {
    return this.all((n) => n.nodeName === 'OPTION')
  }
  get isConnected(): boolean {
    return this.parentNode ? this.parentNode.isConnected : this === this.ownerDocument?.body
  }
  hasAttribute(name: string): boolean {
    return name in this.attributes
  }
  /** Only a tag name, [name="value"] and :disabled. */
  matches(selector: string): boolean {
    if (selector === ':disabled') return 'disabled' in this.attributes
    const [, name, value] = /^\[([\w-]+)="(.*)"\]$/.exec(selector) ?? []
    return name ? this.attributes[name] === value : this.nodeName === selector.toUpperCase()
  }
  closest(selector: string): MiniNode | null {
    return this.matches(selector) ? this : (this.parentNode?.closest(selector) ?? null)
  }
  querySelectorAll(selector: string): MiniNode[] {
    return this.all((n) => n.matches(selector))
  }
  /** What React was given for this element. */
  get props(): Record<string, (e: unknown) => void> {
    const key = Object.keys(this).find((k) => k.startsWith('__reactProps$'))
    return key ? (this as unknown as Record<string, Record<string, (e: unknown) => void>>)[key] : {}
  }
  /** A key press on this element, on its way up. True when a handler prevented what the key does by itself. */
  press(key: string): boolean {
    let prevented = false
    let stopped = false
    for (let n: MiniNode | null = this; n && !stopped; n = n.parentNode)
      n.props.onKeyDown?.({ key, target: this, currentTarget: n, preventDefault: () => (prevented = true), stopPropagation: () => (stopped = true) })
    return prevented
  }
  /** The button with this label or text. */
  button(label: string): MiniNode | undefined {
    return this.all((n) => n.nodeName === 'BUTTON' && (n.getAttribute('aria-label') === label || n.textContent === label))[0]
  }
  /** What a click does; nothing on a disabled button. */
  click(): void {
    if ('disabled' in this.attributes) return
    this.props.onClick?.({ preventDefault: () => undefined, defaultPrevented: false })
  }
}

let active: MiniNode | null = null
export const focused = (): MiniNode | null => active

function textNode(text: string, doc: MiniNode | null): MiniNode {
  const n = new MiniNode(3, '#text', doc)
  n.nodeValue = text
  return n
}

/** Makes `document` for react-dom and gives an element to mount in. Call it before react-dom/client is imported. */
export function miniDom(): MiniNode {
  active = null
  const doc = new MiniNode(9, '#document', null)
  const make = (tag: string): MiniNode => new MiniNode(1, tag.toUpperCase(), doc)
  const body = make('body')
  Object.assign(doc, {
    body,
    compatMode: 'CSS1Compat',
    documentElement: body,
    createElement: make,
    createElementNS: (_ns: string, tag: string) => make(tag),
    createTextNode: (text: string) => textNode(text, doc),
    defaultView: globalThis.window
  })
  Object.defineProperty(doc, 'activeElement', { get: () => active ?? body })
  vi.stubGlobal('document', doc)
  // React looks for the focus inside frames.
  Object.assign(globalThis.window, { HTMLIFrameElement: class {}, document: doc })
  return body.appendChild(make('div'))
}
