import type { AppView, CatalogApp, JobState } from './types'

// Searching the apps: which ones a query matches and in what order, and what Enter does on a result.
// Used by the home page now and by a quick-launch box later, so it only knows the shared types.

/** The query as lower-case words. Blank gives none. */
export function searchWords(query: string): string[] {
  return query.toLowerCase().split(/\s+/).filter(Boolean)
}

/** Where a word may start: the start of the text, or right after a space, hyphen, dot or underscore. */
function atWordStart(text: string, word: string): boolean {
  let from = 0
  for (;;) {
    const at = text.indexOf(word, from)
    if (at < 0) return false
    if (at === 0 || ' -._'.includes(text[at - 1])) return true
    from = at + 1
  }
}

/** 0 a word of the name starts with it, 1 the name has it, 2 a keyword or the id starts with it, 3 the tagline, a highlight or the category has it, 4 the description has it. Null: nowhere. */
function wordTier(app: CatalogApp, word: string): number | null {
  const name = app.name.toLowerCase()
  if (atWordStart(name, word)) return 0
  if (name.includes(word)) return 1
  if ([app.id, ...(app.keywords ?? [])].some((t) => atWordStart(t.toLowerCase(), word))) return 2
  if ([app.tagline, app.category, ...app.highlights].some((t) => t.toLowerCase().includes(word))) return 3
  if (app.description.toLowerCase().includes(word)) return 4
  return null
}

/**
 * How well an app fits a query: lower is better, null when a word matches nowhere. The worst tier among the words
 * counts first, the sum of the tiers breaks ties: `worst * base + sum`, where base is 1000 or, for a query of
 * hundreds of words, more than the largest possible sum (4 per word), so the sum never reaches the next worst tier.
 * A blank query gives 0.
 */
export function searchScore(app: CatalogApp, query: string): number | null {
  const words = searchWords(query)
  const base = Math.max(1000, 4 * words.length + 1)
  let worst = 0
  let sum = 0
  for (const word of words) {
    const tier = wordTier(app, word)
    if (tier === null) return null
    worst = Math.max(worst, tier)
    sum += tier
  }
  return worst * base + sum
}

/** Every word of the search must appear somewhere in the app's name, id, keywords, tagline, highlights, category or description. */
export function matchesQuery(app: CatalogApp, query: string): boolean {
  return searchScore(app, query) !== null
}

/** The items that match, best first; equal ones keep the order they came in. A blank query returns every item as given. */
export function rankBySearch<T>(items: T[], query: string, appOf: (item: T) => CatalogApp): T[] {
  if (!searchWords(query).length) return [...items]
  const scored: { item: T; score: number; at: number }[] = []
  items.forEach((item, at) => {
    const score = searchScore(appOf(item), query)
    if (score !== null) scored.push({ item, score, at })
  })
  return scored.sort((a, b) => a.score - b.score || a.at - b.at).map((x) => x.item)
}

/** What Enter does on a result: launch an installed, ready app with no job running, otherwise open its page. */
export function enterAction(view: AppView, liveJob?: JobState | null): 'launch' | 'open' {
  const job = liveJob ?? view.job
  const busy = !!job && job.phase !== 'done' && job.phase !== 'error' && job.phase !== 'cancelled'
  return view.installed && !view.installed.needsSetup && !view.missing && !busy ? 'launch' : 'open'
}
