// Just enough of a page for React to draw into, for tests of what a component does after its first draw (effects, a click, a
// key). There is no layout: a test sets the heights it needs. Handlers are called through the props React keeps on a node.
import { vi } from 'vitest'

type Listener = (e: unknown) => void

export class TinyNode extends EventTarget {
  childNodes: TinyNode[] = []
  parentNode: TinyNode | null = null
  data = ''
  constructor(readonly nodeType: number, readonly nodeName: string, readonly ownerDocument: unknown) {
    super()
  }
  get parentElement(): TinyNode | null {
    return this.parentNode
  }
  get firstChild(): TinyNode | null {
    return this.childNodes[0] ?? null
  }
  get lastChild(): TinyNode | null {
    return this.childNodes.at(-1) ?? null
  }
  get nextSibling(): TinyNode | null {
    const all = this.parentNode?.childNodes ?? []
    return all[all.indexOf(this) + 1] ?? null
  }
  get nodeValue(): string {
    return this.data
  }
  set nodeValue(text: string) {
    this.data = text
  }
  get textContent(): string {
    return this.nodeType === 3 ? this.data : this.childNodes.map((c) => c.textContent).join('')
  }
  set textContent(text: string) {
    this.childNodes = []
    if (text) this.appendChild(Object.assign(new TinyNode(3, '#text', this.ownerDocument), { data: text }))
  }
  appendChild(child: TinyNode): TinyNode {
    return this.insertBefore(child, null)
  }
  insertBefore(child: TinyNode, before: TinyNode | null): TinyNode {
    child.parentNode?.removeChild(child)
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, child)
    child.parentNode = this
    return child
  }
  removeChild(child: TinyNode): TinyNode {
    this.childNodes = this.childNodes.filter((c) => c !== child)
    child.parentNode = null
    return child
  }
  contains(other: TinyNode | null): boolean {
    return !!other && (other === this || this.contains(other.parentNode))
  }
}

export class TinyElement extends TinyNode {
  readonly tagName = this.nodeName
  readonly style: Record<string, unknown> = { setProperty: () => undefined }
  readonly attributes: Record<string, string> = {}
  scrollTop = 0
  clientHeight = 0
  value = ''
  /** How high the content of every element is. (There is no layout: the test says it.) */
  static contentHeight = 0
  focused = 0
  get scrollHeight(): number {
    return TinyElement.contentHeight
  }
  setAttribute(name: string, value: unknown): void {
    this.attributes[name] = String(value)
  }
  removeAttribute(name: string): void {
    delete this.attributes[name]
  }
  scrollIntoView(): void {
    // (as the browser does it for something at the end of the box around it)
    for (let box = this.parentNode; box; box = box.parentNode) {
      if (box instanceof TinyElement && box.clientHeight > 0) return void (box.scrollTop = box.scrollHeight - box.clientHeight)
    }
  }
  scrollTo(): void {
    this.scrollTop = 0
  }
  focus(): void {
    this.focused++
  }
  setSelectionRange(): void {}
  all(tag: string): TinyElement[] {
    return this.childNodes.flatMap((c) => (c instanceof TinyElement ? [...(c.tagName === tag.toUpperCase() ? [c] : []), ...c.all(tag)] : []))
  }
  /** The first element in the page's order that a list such as `[data-autofocus], input` names (only tags and attributes). */
  querySelector(list: string): TinyElement | null {
    const wanted = list.split(',').map((s) => s.trim())
    const fits = (e: TinyElement): boolean => wanted.some((w) => (w.startsWith('[') ? w.slice(1, -1) in e.attributes : e.tagName === w.toUpperCase()))
    for (const c of this.childNodes) {
      if (!(c instanceof TinyElement)) continue
      const found = fits(c) ? c : c.querySelector(list)
      if (found) return found
    }
    return null
  }
  matches(tag: string): boolean {
    return this.tagName === tag.toUpperCase()
  }
  /** The button with this text, or this `aria-label` or `title`. */
  button(name: string): TinyElement {
    const found = this.all('button').find((b) => [b.textContent, b.attributes['aria-label'], b.attributes.title].some((x) => x === name))
    if (!found) throw new Error(`There is no button ${name}.`)
    return found
  }
  /** Calls the handler the component gave this element. */
  handle(name: 'onClick' | 'onChange' | 'onKeyDown' | 'onMouseMove', event: Record<string, unknown> = {}): void {
    const key = Object.keys(this).find((k) => k.startsWith('__reactProps$'))!
    const props = (this as unknown as Record<string, Record<string, Listener>>)[key]
    props[name]({ stopPropagation: () => undefined, preventDefault: () => undefined, target: this, ...event })
  }
}

/** Makes `window` and `document`, and returns what draws into them. Call `vi.unstubAllGlobals()` afterwards. */
export async function tinyPage(rulz: unknown): Promise<{ body: TinyElement; act: (f: () => unknown) => Promise<void>; draw: (what: unknown) => Promise<() => Promise<void>> }> {
  const document = Object.assign(new TinyNode(9, '#document', null), {
    visibilityState: 'visible',
    activeElement: null,
    documentElement: { classList: { toggle: () => undefined }, style: {} },
    querySelector: () => null,
    getElementById: (id: string): TinyElement | null => {
      const find = (n: TinyNode): TinyElement | null => {
        for (const c of n.childNodes) {
          const found = c instanceof TinyElement && c.attributes.id === id ? c : find(c)
          if (found) return found
        }
        return null
      }
      return find(document)
    },
    createElement: (tag: string) => new TinyElement(1, tag.toUpperCase(), document),
    createElementNS: (_: string, tag: string) => new TinyElement(1, tag.toUpperCase(), document),
    createTextNode: (text: string) => Object.assign(new TinyNode(3, '#text', document), { data: text })
  }) as TinyNode & { createElement: (tag: string) => TinyElement; defaultView?: unknown }
  const kept = new Map<string, string>()
  const localStorage = { get length() { return kept.size }, key: (i: number) => [...kept.keys()][i] ?? null, getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v), removeItem: (k: string) => void kept.delete(k) }
  const window = Object.assign(new EventTarget(), { document, rulz, setTimeout, clearTimeout, localStorage, location: { search: '', hash: '' }, HTMLIFrameElement: class {}, HTMLElement: TinyElement, getSelection: () => null, matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })
  document.defaultView = window
  vi.stubGlobal('window', window)
  vi.stubGlobal('document', document)
  vi.stubGlobal('location', { search: '', hash: '' })
  vi.stubGlobal('HTMLElement', TinyElement)
  vi.stubGlobal('localStorage', localStorage)
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  const { act } = await import('react')
  // (a name the type check does not follow: this file is checked without the browser's types)
  const file: string = 'react-dom/client'
  const { createRoot } = await import(file)
  const body = document.createElement('body')
  document.appendChild(body)
  const doing = (f: () => unknown): Promise<void> => act(async () => void (await f()))
  return {
    body,
    act: doing,
    draw: async (what) => {
      const root = createRoot(body)
      await doing(() => root.render(what))
      return () => doing(() => root.unmount())
    }
  }
}
