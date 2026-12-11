// A small strict XML reader for tests: throws when the text is not well-formed (tags, quotes, entities, namespace
// prefixes, illegal characters, one root) and returns a tree to query. Not a validator of any schema.

export interface XmlNode {
  name: string
  attrs: Record<string, string>
  children: XmlNode[]
  text: string
}

const NAME = /^[A-Za-z_][\w.\-]*(?::[A-Za-z_][\w.\-]*)?$/

function checkChars(s: string): void {
  for (const ch of s) {
    const c = ch.codePointAt(0) ?? 0
    const bad = (c < 0x20 && c !== 9 && c !== 10 && c !== 13) || (c >= 0xd800 && c <= 0xdfff) || c === 0xfffe || c === 0xffff
    if (bad) throw new Error(`illegal character U+${c.toString(16).toUpperCase().padStart(4, '0')}`)
  }
}

function decode(s: string): string {
  return s.replace(/&(#x[0-9a-fA-F]+|#\d+|[A-Za-z]+);/g, (_m, ent: string) => {
    if (ent === 'amp') return '&'
    if (ent === 'lt') return '<'
    if (ent === 'gt') return '>'
    if (ent === 'quot') return '"'
    if (ent === 'apos') return "'"
    if (ent.startsWith('#x')) return String.fromCodePoint(parseInt(ent.slice(2), 16))
    if (ent.startsWith('#')) return String.fromCodePoint(parseInt(ent.slice(1), 10))
    throw new Error(`unknown entity &${ent};`)
  })
}

function checkText(raw: string): void {
  // every & must start a known entity, no raw < (handled by the tokenizer)
  const stripped = raw.replace(/&(#x[0-9a-fA-F]+|#\d+|amp|lt|gt|quot|apos);/g, '')
  if (stripped.includes('&')) throw new Error('bare & in text')
}

function parseAttrs(src: string): Record<string, string> {
  const attrs: Record<string, string> = {}
  const re = /\s+([^\s=]+)\s*=\s*("([^"<]*)"|'([^'<]*)')/y
  let pos = 0
  while (pos < src.length) {
    if (/^\s*$/.test(src.slice(pos))) break
    re.lastIndex = pos
    const m = re.exec(src)
    if (!m) throw new Error(`bad attributes: ${src.slice(pos)}`)
    const name = m[1]
    if (!NAME.test(name)) throw new Error(`bad attribute name ${name}`)
    if (name in attrs) throw new Error(`duplicate attribute ${name}`)
    const raw = m[3] ?? m[4] ?? ''
    checkText(raw)
    attrs[name] = decode(raw)
    pos = re.lastIndex
  }
  return attrs
}

function prefixesOf(node: XmlNode, scope: Set<string>): void {
  const inner = new Set(scope)
  for (const a of Object.keys(node.attrs)) if (a.startsWith('xmlns:')) inner.add(a.slice(6))
  const check = (n: string, isAttr: boolean): void => {
    const i = n.indexOf(':')
    if (i < 0) return
    const p = n.slice(0, i)
    if (p === 'xml' || (isAttr && p === 'xmlns')) return
    if (!inner.has(p)) throw new Error(`undeclared prefix ${p} in ${n}`)
  }
  check(node.name, false)
  for (const a of Object.keys(node.attrs)) check(a, true)
  for (const c of node.children) prefixesOf(c, inner)
}

/** Throws unless `xml` is well-formed. Returns the root. */
export function parseXml(xml: string): XmlNode {
  checkChars(xml)
  let s = xml
  if (s.startsWith('﻿')) throw new Error('BOM')
  const decl = /^<\?xml [^>]*\?>\s*/.exec(s)
  if (decl) s = s.slice(decl[0].length)
  const root: XmlNode = { name: '#doc', attrs: {}, children: [], text: '' }
  const stack: XmlNode[] = [root]
  let i = 0
  while (i < s.length) {
    const lt = s.indexOf('<', i)
    const textEnd = lt < 0 ? s.length : lt
    const text = s.slice(i, textEnd)
    if (text) {
      checkText(text)
      const top = stack[stack.length - 1]
      if (top === root && text.trim() !== '') throw new Error('text outside the root element')
      top.text += decode(text)
    }
    if (lt < 0) break
    if (s.startsWith('<!--', lt)) {
      const end = s.indexOf('-->', lt + 4)
      if (end < 0) throw new Error('unterminated comment')
      i = end + 3
      continue
    }
    if (s.startsWith('<!DOCTYPE', lt)) {
      const end = s.indexOf('>', lt)
      if (end < 0) throw new Error('unterminated doctype')
      i = end + 1
      continue
    }
    if (s.startsWith('<?', lt)) {
      const end = s.indexOf('?>', lt)
      if (end < 0) throw new Error('unterminated processing instruction')
      i = end + 2
      continue
    }
    const gt = s.indexOf('>', lt)
    if (gt < 0) throw new Error('unterminated tag')
    const inner = s.slice(lt + 1, gt)
    if (inner.startsWith('/')) {
      const name = inner.slice(1).trim()
      const top = stack.pop()
      if (!top || top === root || top.name !== name) throw new Error(`mismatched closing tag </${name}>`)
    } else {
      const selfClose = inner.endsWith('/')
      const body = selfClose ? inner.slice(0, -1) : inner
      const m = /^([^\s/]+)([\s\S]*)$/.exec(body)
      if (!m || !NAME.test(m[1])) throw new Error(`bad tag <${body}>`)
      const node: XmlNode = { name: m[1], attrs: parseAttrs(m[2]), children: [], text: '' }
      const top = stack[stack.length - 1]
      if (top === root && root.children.length > 0) throw new Error('more than one root element')
      top.children.push(node)
      if (!selfClose) stack.push(node)
    }
    i = gt + 1
  }
  if (stack.length !== 1) throw new Error(`unclosed element <${stack[stack.length - 1].name}>`)
  if (root.children.length !== 1) throw new Error('no root element')
  const top = root.children[0]
  prefixesOf(top, new Set())
  return top
}

export function findAll(node: XmlNode, name: string): XmlNode[] {
  const out: XmlNode[] = []
  const walk = (n: XmlNode): void => {
    if (n.name === name) out.push(n)
    n.children.forEach(walk)
  }
  walk(node)
  return out
}

export function findOne(node: XmlNode, name: string): XmlNode | undefined {
  return findAll(node, name)[0]
}
