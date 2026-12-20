// Which pictures of the conversation the model sees in a request, and how they are written for the server.
// The saved history holds only markers ({type:'image', attachment}); the bytes are read from the attachment store
// when a request is sent, and never kept in the history.
import { imagePlaceholder, withImages } from '@shared/content'
import type { WireMessage } from '@shared/types'

/**
 * Which pictures go along with this request:
 * - every picture the owner attached in the CURRENT task (from `taskStart` on) is sent;
 * - of the page screenshots only the newest one of the current task is sent: the last picture of the newest message made up for
 *   them (`synthetic`; one step can take several, and only its last goes along);
 * - every other picture (earlier tasks, older screenshots) becomes a line of text saying it is no longer shown;
 * - when the model cannot see pictures, every picture becomes that line.
 * The returned messages are the same ones, in the same places (indexes line up with the history), with markers replaced.
 */
export function selectImages(messages: WireMessage[], taskStart: number, vision: boolean): WireMessage[] {
  let newestShot = -1
  for (let i = messages.length - 1; i >= taskStart && i >= 0; i--) {
    if (messages[i].synthetic === 'screenshot') {
      newestShot = i
      break
    }
  }
  return messages.map((m, i) => {
    if (typeof m.content === 'string') return m
    const shown = vision && (m.synthetic ? i === newestShot : i >= taskStart)
    const last = m.synthetic && shown ? m.content.filter((p) => p.type === 'image').at(-1) : undefined
    const content = withImages(m.content, (p) => shown && (!m.synthetic || p === last))
    return content === m.content ? m : { ...m, content }
  })
}

export type SentPart = { type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }
export type SentMessage = Omit<WireMessage, 'content' | 'task' | 'item' | 'synthetic'> & { content: string | SentPart[] }
/** Reads a stored picture by its attachment id; null when it is gone. */
export type ImageLoader = (id: string) => Promise<{ data: Buffer; mime: string; name?: string } | null>

/**
 * The messages as the server takes them: a picture marker becomes an OpenAI image_url part holding a data URL, read
 * from the store. A picture that cannot be read any more becomes a line of text. A message left without any picture
 * is sent as plain text, so a model without vision never gets a list for content.
 */
export async function toSentMessages(messages: WireMessage[], load?: ImageLoader): Promise<SentMessage[]> {
  const out: SentMessage[] = []
  for (const m of messages) {
    if (typeof m.content === 'string') {
      out.push(m as SentMessage)
      continue
    }
    const parts: SentPart[] = []
    for (const p of m.content) {
      if (p.type === 'text') {
        parts.push({ type: 'text', text: p.text })
        continue
      }
      const found = load ? await load(p.attachment).catch(() => null) : null
      if (!found) parts.push({ type: 'text', text: imagePlaceholder(p.name).replace('no longer shown', 'no longer available') })
      else parts.push({ type: 'image_url', image_url: { url: `data:${found.mime};base64,${found.data.toString('base64')}` } })
    }
    const content = parts.some((p) => p.type === 'image_url') ? parts : parts.map((p) => (p.type === 'text' ? p.text : '')).join('\n')
    out.push({ ...m, content } as SentMessage)
  }
  return out
}
