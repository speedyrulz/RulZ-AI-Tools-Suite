// The address of a test's results (phase 4, release 4c): /app/compare/test/<where>/<id>, where <where> is "pc" (This PC)
// or an instance id. No imports: route.ts reads it, and the route tests run without a browser.

export const PC = 'pc'
export const TEST_ID_RE = /^[a-z0-9][a-z0-9-]{0,63}$/
const WHERE_RE = /^(pc|\d{1,12})$/

/** "/app/compare/test/<where>/<id>": the results of a test, on the Compare page. `search` keeps the page's ?runs= (the colours of its runs). */
export function testHref(where: string, id: string, search = ''): string {
  return `/app/compare/test/${where}/${encodeURIComponent(id)}${search}`
}

/** The test in a path under /app/compare/test/, or null for anything else (an unknown address falls back to Compare). */
export function parseTestPath(path: string): { where: string; id: string } | null {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)
  if (seg.length !== 4 || seg[0].toLowerCase() !== 'compare' || seg[1].toLowerCase() !== 'test') return null
  let id: string
  try {
    id = decodeURIComponent(seg[3])
  } catch {
    return null
  }
  const where = seg[2].toLowerCase()
  if (!WHERE_RE.test(where) || !TEST_ID_RE.test(id)) return null
  return { where, id }
}

/** An address under /app/compare/test/ (whether or not it names a real test): one that does not parse says "No such test" instead of showing Compare. */
export function isTestAddress(path: string): boolean {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)
  return seg.length >= 2 && seg[0].toLowerCase() === 'compare' && seg[1].toLowerCase() === 'test'
}

export const whereLabel =(where: string): string => (where === PC ? 'This PC' : `Instance ${where}`)
