// The link for a model file behind a licence click. This PC asks Hugging Face with the user's token and hands the rental
// only the signed link that comes back: it opens this one file and expires. The token is sent to huggingface.co and to
// nobody else, and neither the token nor a link is ever part of an error.
import { fileUrl, type ManifestFile } from './manifest'

/** Node's own fetch fits. Not Electron's net.fetch: it throws on a redirect that is not to be followed. */
export type HfFetch = (
  url: string,
  init: { method: 'HEAD'; redirect: 'manual'; headers: Record<string, string>; signal: AbortSignal }
) => Promise<{ status: number; headers: { get(name: string): string | null } }>

export class HfLinkError extends Error {
  constructor(
    message: string,
    /** Asking again does not help: the user has to do something first. */
    readonly needsUser: boolean
  ) {
    super(message)
    this.name = 'HfLinkError'
  }
}

const HF_HOST = 'huggingface.co'
/** A renamed repository answers with its new address first. */
const MAX_HOPS = 4
const TIMEOUT_MS = 20_000

const isFileHost = (host: string): boolean => host.endsWith(`.${HF_HOST}`) || host === 'hf.co' || host.endsWith('.hf.co')

export async function signedLink(file: ManifestFile, token: string, fetchFn: HfFetch): Promise<string> {
  const failed = (): HfLinkError => new HfLinkError(`Hugging Face gave no download link for ${file.name}. Try again in a minute.`, false)
  let url = new URL(fileUrl(file))
  for (let hop = 0; hop < MAX_HOPS; hop++) {
    let status: number
    let location: string | null
    const ctl = new AbortController()
    const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS)
    try {
      const res = await fetchFn(url.toString(), { method: 'HEAD', redirect: 'manual', headers: { Authorization: `Bearer ${token}` }, signal: ctl.signal })
      status = res.status
      location = res.headers.get('location')
    } catch {
      // What fetch says can hold the address.
      throw new HfLinkError(`Could not reach Hugging Face to ask for ${file.name}.`, false)
    } finally {
      clearTimeout(timer)
    }
    if (status === 401) {
      throw new HfLinkError(`Hugging Face did not accept your token for ${file.name}. Check the token, and accept the licence on the model's page: https://${HF_HOST}/${file.repo}`, true)
    }
    if (status === 403) {
      throw new HfLinkError(`You have no access to ${file.name} yet. Sign in to Hugging Face, accept the licence on the model's page, then try again: https://${HF_HOST}/${file.repo}`, true)
    }
    if (status < 300 || status >= 400 || !location) throw failed()
    let next: URL
    try {
      next = new URL(location, url)
    } catch {
      throw failed()
    }
    if (next.protocol !== 'https:' || next.username || next.password) throw failed()
    if (next.hostname !== HF_HOST) {
      if (!isFileHost(next.hostname)) throw failed()
      return next.toString()
    }
    if (next.port) throw failed()
    url = next
  }
  throw failed()
}
