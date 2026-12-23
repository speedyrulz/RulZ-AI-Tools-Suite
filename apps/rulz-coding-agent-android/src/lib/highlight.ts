import hljs from 'highlight.js/lib/common'

// Code colours for the chat and the file viewer.

export const escapeHtml = (s: string): string => s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)

export const isKnownLanguage = (lang: string | undefined): lang is string => !!lang && !!hljs.getLanguage(lang)

/** The code's HTML in a language highlight.js knows; null when it doesn't, or fails. */
export function highlightKnown(code: string, lang: string | undefined): string | null {
  try {
    return isKnownLanguage(lang) ? hljs.highlight(code, { language: lang, ignoreIllegals: true }).value : null
  } catch {
    return null
  }
}

/** Without a known language, code up to this long is guessed at. */
const AUTO_LIMIT = 4000

/** The chat's highlighted blocks, oldest first: leaving the Chat tab drops them all from the page. Limited by characters, code and HTML together. */
const cache = new Map<string, string>()
const CACHE_CHARS = 1_000_000
const CACHE_ENTRY_CHARS = 200_000
let cached = 0

/** A chat block's HTML. While it streams in, a block without a known language stays plain, and nothing is kept (each piece is a new text). */
export function highlightBlock(code: string, lang: string | undefined, streaming: boolean): string {
  const key = `${lang ?? ''}\n${code}`
  const hit = cache.get(key)
  if (hit !== undefined) {
    // Used again: now the newest.
    cache.delete(key)
    cache.set(key, hit)
    return hit
  }
  let html = highlightKnown(code, lang)
  if (html === null && !streaming && code.length < AUTO_LIMIT) {
    try {
      html = hljs.highlightAuto(code).value
    } catch {
      // Plain text.
    }
  }
  if (html === null) return escapeHtml(code)
  const size = key.length + html.length
  if (!streaming && size <= CACHE_ENTRY_CHARS) {
    cache.set(key, html)
    cached += size
    for (const [k, v] of cache) {
      if (cached <= CACHE_CHARS) break
      cache.delete(k)
      cached -= k.length + v.length
    }
  }
  return html
}
