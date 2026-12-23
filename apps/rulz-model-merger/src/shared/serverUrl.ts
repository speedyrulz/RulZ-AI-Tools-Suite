// The address of a ComfyUI server as the app writes it. Used by the main process and by the Server URL card.

/**
 * Turn what a person typed ("localhost:8188", "http://10.0.0.5:8188/") into "scheme://host[:port]".
 * Drops a trailing slash, any path, query and fragment. Throws an Error with a plain message when the value cannot be
 * used.
 */
export function normalizeServerUrl(input: string): string {
  const trimmed = (input ?? '').trim()
  if (!trimmed) throw new Error('Enter the address of a ComfyUI server, for example http://127.0.0.1:8188.')
  const schemeMatch = /^([a-z][a-z0-9+.-]*):\/\//i.exec(trimmed)
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase()
    if (scheme !== 'http' && scheme !== 'https') {
      throw new Error(`Only http:// and https:// addresses work (got ${scheme}://).`)
    }
  }
  const withScheme = schemeMatch ? trimmed : `http://${trimmed}`
  let url: URL
  try {
    url = new URL(withScheme)
  } catch {
    throw new Error(`"${trimmed}" is not a valid server address.`)
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error(`Only http:// and https:// addresses work (got ${url.protocol}//).`)
  }
  if (!url.hostname) throw new Error(`"${trimmed}" is not a valid server address.`)
  return `${url.protocol}//${url.host}`
}
