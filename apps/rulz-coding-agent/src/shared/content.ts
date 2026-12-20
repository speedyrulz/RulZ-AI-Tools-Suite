// Messages whose content is text, or text and picture markers (see ContentPart). Every place that reads or builds a
// message's text goes through these, so a picture can never be mistaken for a string.
import type { ContentPart, WireMessage } from './types'

/** What stands in for a picture that is not sent to the model. */
export const imagePlaceholder = (name: string | undefined): string => {
  // A file name comes from the owner's computer: one short line, nothing that could close the brackets.
  const flat = String(name ?? '').replace(/[\s\][]+/g, ' ').trim().slice(0, 100)
  return `[image ${flat || 'attached earlier'}, no longer shown]`
}

/** The words of a message: its text, with `[image name]` where a picture is (for summaries and exports, which never carry pictures). */
export function contentText(content: string | ContentPart[]): string {
  if (typeof content === 'string') return content
  return content.map((p) => (p.type === 'text' ? p.text : p.name ? `[image ${p.name}]` : '[image]')).join('\n')
}

/** The picture markers of a message, in order. */
export const imageParts = (content: string | ContentPart[]): Extract<ContentPart, { type: 'image' }>[] =>
  typeof content === 'string' ? [] : content.filter((p): p is Extract<ContentPart, { type: 'image' }> => p.type === 'image')

/** The ids of the pictures in a list of messages. */
export const imageIds = (messages: Pick<WireMessage, 'content'>[]): string[] => messages.flatMap((m) => imageParts(m.content).map((p) => p.attachment))

/** `text` added after a message's content (a note at the end of a message; a message with pictures gets a text part). */
export function appendText(content: string | ContentPart[], text: string): string | ContentPart[] {
  if (typeof content === 'string') return `${content}\n\n${text}`
  const last = content[content.length - 1]
  if (last?.type === 'text') return [...content.slice(0, -1), { type: 'text', text: `${last.text}\n\n${text}` }]
  return [...content, { type: 'text', text }]
}

/** Two messages' contents as one (two user messages in a row are sent as one). Strings stay a string. */
export function joinContent(a: string | ContentPart[], b: string | ContentPart[]): string | ContentPart[] {
  if (typeof a === 'string' && typeof b === 'string') return `${a}\n\n${b}`
  const parts = (c: string | ContentPart[]): ContentPart[] => (typeof c === 'string' ? [{ type: 'text', text: c }] : c)
  return [...parts(a), { type: 'text', text: '\n\n' }, ...parts(b)]
}

/** The same content with every picture marker that `keep` refuses replaced by the placeholder text. Unchanged content is returned as it is. */
export function withImages(content: string | ContentPart[], keep: (part: Extract<ContentPart, { type: 'image' }>) => boolean): string | ContentPart[] {
  if (typeof content === 'string' || !content.some((p) => p.type === 'image' && !keep(p))) return content
  return content.map((p): ContentPart => (p.type === 'image' && !keep(p) ? { type: 'text', text: imagePlaceholder(p.name) } : p))
}
