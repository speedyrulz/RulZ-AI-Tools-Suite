// Web tools (0.77.0): the built-in web_search and fetch_url tools. Off until switched on in Settings, and every call asks
// first like any tool (they send text to the internet). Shared by main (which runs them) and the renderer (settings).

export type WebSearchProvider = 'duckduckgo' | 'brave' | 'searxng'

export interface WebToolSettings {
  /** Offer the web_search and fetch_url tools to chats. */
  enabled: boolean
  provider: WebSearchProvider
  /** A SearXNG instance, e.g. http://localhost:8888 (its JSON output must be switched on). */
  searxngUrl: string
  /** Let fetch_url open addresses on this computer or the local network (off: refused). */
  allowLocal: boolean
}

export const DEFAULT_WEB_SETTINGS: WebToolSettings = { enabled: false, provider: 'duckduckgo', searxngUrl: '', allowLocal: false }

export const WEB_SEARCH_TOOL = 'rulz__web_search'
export const FETCH_URL_TOOL = 'rulz__fetch_url'
export const WEB_TOOLS = [WEB_SEARCH_TOOL, FETCH_URL_TOOL]

export const WEB_PROVIDER_LABELS: Record<WebSearchProvider, string> = {
  duckduckgo: 'DuckDuckGo (no key)',
  brave: 'Brave Search API (key)',
  searxng: 'SearXNG (your own instance)'
}

export interface WebSearchResult {
  title: string
  url: string
  snippet: string
}

export interface WebIpcInvoke {
  /** Whether a Brave Search key is saved (the key itself never leaves main). */
  'web:hasBraveKey': () => boolean
  /** Saves the Brave Search key encrypted ('' removes it). */
  'web:setBraveKey': (key: string) => boolean
  /** Runs one search with the current settings, for the Settings page's Test button. */
  'web:test': (query: string) => { ok: true; count: number; first: string | null } | { ok: false; error: string }
}

/** Results as the model reads them. */
export function formatResults(query: string, results: WebSearchResult[]): string {
  if (!results.length) return `No results for "${query}".`
  return [
    `Results for "${query}":`,
    ...results.map((r, i) => `${i + 1}. ${r.title || r.url}\n   ${r.url}${r.snippet ? `\n   ${r.snippet}` : ''}`),
    '',
    'Use fetch_url to read a page.'
  ].join('\n')
}
