// Made-up pictures for the fake: a small person-shaped drawing as an SVG data URL. Its colours are read from the guide's
// tokens when it is made (an image cannot use `var()`), so no colour is typed here. Only the fake uses this.

const FALLBACK = 'currentColor'

interface Dom {
  document?: { documentElement: unknown }
  getComputedStyle?: (e: unknown) => { getPropertyValue(n: string): string }
}

function token(name: string): string {
  // (the tests run in node, which has no page; this file is also built for the browser)
  const g = globalThis as unknown as Dom
  if (!g.document || !g.getComputedStyle) return FALLBACK
  const v = g.getComputedStyle(g.document.documentElement).getPropertyValue(name).trim()
  return v === '' ? FALLBACK : v
}

const seeded = (n: number): number => {
  const x = Math.sin(n * 12.9898) * 43758.5453
  return x - Math.floor(x)
}

/** A picture made from a number: the same number gives the same picture. `plain` is a landscape with no person. */
export function art(seed: number, plain = false): string {
  const bg = token('--panel-2')
  const paint = token(`--chart-${(seed % 6) + 1}`)
  const ink = token('--bg')
  const x = 46 + Math.round(seeded(seed) * 28)
  const scale = (0.8 + seeded(seed + 7) * 0.4).toFixed(2)
  const body = plain
    ? `<path d="M0 96L38 48L66 80L86 60L120 96V120H0Z" fill="${paint}"/><circle cx="92" cy="30" r="12" fill="${paint}" opacity=".6"/>`
    : `<g transform="translate(${x} 120) scale(${scale})"><path d="M-34 0C-34 -34 -20 -50 0 -50S34 -34 34 0Z" fill="${paint}"/><circle cx="0" cy="-62" r="15" fill="${paint}"/><path d="M-21 -70C-22 -96 22 -96 21 -70C12 -82 -10 -82 -21 -70Z" fill="${ink}" opacity=".35"/></g>`
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><rect width="120" height="120" fill="${bg}"/>${body}</svg>`
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`
}
