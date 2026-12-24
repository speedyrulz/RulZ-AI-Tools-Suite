import { replyVersions, type ChatMessage } from '@shared/types'

export interface VersionSpot {
  /** Position of the version on screen, from 1. */
  n: number
  of: number
  /** Ids of the versions beside it; the message's own id is the reply in the chat. */
  previous?: string
  next?: string
  /** The version on screen is not the reply in the chat. */
  other: boolean
}

/**
 * Where the version on screen stands among a finished text reply's versions, or null when there is nothing to choose from.
 * A `viewId` the reply does not have shows the reply in the chat. An empty (failed or stopped) reply counts, as the last one.
 */
export function versionSpot(m: ChatMessage, viewId: string | null): VersionSpot | null {
  if (m.role !== 'assistant' || !m.replacedReplies?.length || m.toolCalls?.length) return null
  const ids = replyVersions(m).map((v) => v.id)
  if (!ids.includes(m.id)) ids.push(m.id)
  const at = ids.indexOf(viewId !== null && ids.includes(viewId) ? viewId : m.id)
  return { n: at + 1, of: ids.length, previous: ids[at - 1], next: ids[at + 1], other: ids[at] !== m.id }
}
