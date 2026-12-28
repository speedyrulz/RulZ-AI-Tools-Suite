// Small text helpers for the Writing mode. Pure and free of node: imports, because the renderer uses
// them too.

// A word is a run of letters/digits, optionally joined by apostrophes or hyphens ("Élan's",
// "well-made"). Markdown markers (#, *, ---) and bare punctuation never count.
const WORD = /[\p{L}\p{N}]+(?:['’‘-][\p{L}\p{N}]+)*/gu

export function wordCount(text: string): number {
  return (text.match(WORD) ?? []).length
}

// Blank lines (empty or whitespace only) separate blocks. Only the end of a block is trimmed, so
// indentation is kept; joining the blocks with a blank line restores the text up to whitespace.
export function splitParagraphs(text: string): string[] {
  return text
    .split(/\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*/)
    .map((block) => block.trimEnd())
    .filter((block) => block.length > 0)
}

// A fast 53-bit string hash (cyrb53); not secure and not meant to be. No node:crypto, so it runs in the renderer and on
// the phone too. Written in base 36 (hashText, guidedTextHash) or as 14 hex digits, its values are saved in project
// files (outline.json, checks.json, the guided files): they must stay the same bit for bit.
export function cyrb53(text: string): number {
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i)
    h1 = Math.imul(h1 ^ c, 2654435761)
    h2 = Math.imul(h2 ^ c, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return 4294967296 * (2097151 & h2) + (h1 >>> 0)
}

// cyrb53 as 14 hex digits.
export function hash53(text: string): string {
  return cyrb53(text).toString(16).padStart(14, '0')
}

// Key stored in NovelChapter.summaryOf: a stable hash of the scene hashes; it only has to change when a
// scene hash does. An empty list gives '' (= "no summary yet" in the outline).
export function sceneHashKey(hashes: string[]): string {
  if (hashes.length === 0) return ''
  // JSON keeps ['a,b'] and ['a', 'b'] apart, which a plain join would not.
  return hash53(JSON.stringify(hashes))
}
