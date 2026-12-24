// The preview of an HTML or SVG code block: what the window asks for and hears back.

/** Why an open preview went away (`left`: its page went to another address at once), or `blocked`: its page wanted something from the internet. */
export type PreviewNews = 'blocked' | 'closed' | 'hung' | 'memory' | 'crashed' | 'left'

export interface PreviewIpcInvoke {
  /** Opens the page in a separate process without any network, in place of an open one. `id`: the asker's own, for preview:news. No `error`: closed on purpose before it was open. */
  'preview:open': (id: string, page: string) => { ok: true } | { ok: false; error?: string }
}

export interface PreviewIpcEvents {
  'preview:news': { id: string; news: PreviewNews }
}
