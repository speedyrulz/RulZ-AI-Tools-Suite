// README clean-up for display inside the launcher, which shows the app's name and logo itself.

const LOGO_ALT = /alt="Rul[zZ]"/

/**
 * Drops the RulZ logo images and the leading "# App name" heading, which would repeat the page header.
 * Everything else is left as written.
 */
export function prepareReadme(markdown: string): string {
  let md = markdown.replace(/\r\n/g, '\n')
  // <p align="center"><picture>…<img alt="RulZ">…</picture></p> and bare <picture> logo blocks.
  md = md.replace(/<p[^>]*>\s*<picture>[\s\S]*?<\/picture>\s*<\/p>\n?/gi, (block) => (LOGO_ALT.test(block) ? '' : block))
  md = md.replace(/<picture>[\s\S]*?<\/picture>\n?/gi, (block) => (LOGO_ALT.test(block) ? '' : block))
  md = md.replace(/^!\[Rul[zZ]\]\([^)]*\)\s*\n/gm, '')
  md = md.replace(/^\s*#\s+[^\n]+\n/, '')
  return md.trimStart()
}

/** Resolves a README-relative URL against a base; absolute URLs and #anchors are returned unchanged. */
export function resolveReadmeUrl(url: string, base: string): string {
  if (/^[a-z][a-z0-9+.-]*:/i.test(url) || url.startsWith('#') || url.startsWith('//')) return url
  try {
    return new URL(url.replace(/^\.\//, ''), base).toString()
  } catch {
    return url
  }
}

/** Adds ?v=<version> to an image URL below `base` that has a known version; other URLs are returned unchanged. */
export function withAssetVersion(url: string, base: string, versions: Record<string, string> | undefined): string {
  if (!versions || !url.startsWith(base) || url.includes('?') || url.includes('#')) return url
  let rel: string
  try {
    rel = decodeURIComponent(url.slice(base.length))
  } catch {
    return url
  }
  const v = versions[rel]
  return v ? `${url}?v=${encodeURIComponent(v)}` : url
}

/**
 * The URL filter for a README's links and images. react-markdown's default (`fallback`) keeps only http(s), mailto,
 * irc and xmpp URLs, so it emptied the src of every README image, which points at the launcher's own
 * rulz://catalog/ files. An image src there is kept; everything else, links included, goes through the default.
 */
export function readmeUrlTransform(url: string, key: string, fallback: (url: string) => string): string {
  return key === 'src' && url.toLowerCase().startsWith('rulz://catalog/') ? url : fallback(url)
}

/** GitHub's heading anchors: lower case, punctuation dropped, spaces to dashes, duplicates numbered. */
export function createSlugger(): (text: string) => string {
  const seen = new Map<string, number>()
  return (text) => {
    const base = text
      .toLowerCase()
      .trim()
      .replace(/[^\p{L}\p{N}\s_-]/gu, '')
      .replace(/\s/g, '-')
    const n = seen.get(base) ?? 0
    seen.set(base, n + 1)
    return n ? `${base}-${n}` : base
  }
}
