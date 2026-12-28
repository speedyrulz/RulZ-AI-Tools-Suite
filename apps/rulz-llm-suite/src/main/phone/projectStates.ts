// The project states a phone is sent. A whole state is a big message (the outline, every story bible entry, all facts), and
// after a save of a scene nothing in it is new but the word counts. A phone that says it can take those alone
// (PHONE_FEATURE_WORDS) gets only them, when it was sent the rest before.
//
// What decides is what the two states hold, not what was saved: the mark is made of everything a state holds but its word
// counts, so whatever else has changed, for whatever reason, makes another mark and the whole state goes out.
import { createHash } from 'node:crypto'
import type { NovelProjectState } from '@shared/novel'
import type { PhoneEventChannel, PhoneEvents, PhoneProjectState } from '@shared/phone'

/** The mark of the last state one connection was sent of each project, by folder. */
export type SentStates = Map<string, string>

export function stateMark(state: NovelProjectState): string {
  return createHash('sha256').update(JSON.stringify({ ...state, words: null })).digest('base64url')
}

const event = <K extends PhoneEventChannel>(channel: K, payload: PhoneEvents[K]): string => JSON.stringify({ t: 'event', channel, payload })

/** One changed state as an event for the phones that can take word counts. Each text is made when the first phone needs it. */
export class StateEvent {
  private readonly mark: string
  private whole?: string
  private counts?: string

  constructor(private readonly state: NovelProjectState) {
    this.mark = stateMark(state)
  }

  /** The message for a phone, which is taken as sent. */
  textFor(sent: SentStates): string {
    const { mark, state } = this
    const { folder, words } = state
    if (sent.get(folder) === mark) return (this.counts ??= event('novel:words', { folder, mark, words }))
    sent.set(folder, mark)
    const marked: PhoneProjectState = { ...state, mark }
    return (this.whole ??= event('novel:changed', { kind: 'state', folder, state: marked }))
  }
}

function isProjectState(v: unknown): v is NovelProjectState {
  if (!v || typeof v !== 'object') return false
  const s = v as Partial<Record<keyof NovelProjectState, unknown>>
  return typeof s.folder === 'string' && !!s.project && !!s.outline && Array.isArray(s.bible) && !!s.words && typeof s.words === 'object'
}

/**
 * An answer to a phone that can take word counts: a state in it (the answer itself, or its `state`) gets its mark, and is
 * taken as sent. Call it right before the answer goes out, so `sent` follows the order of the messages.
 */
export function markAnswer(sent: SentStates, value: unknown): unknown {
  const marked = (state: NovelProjectState): PhoneProjectState => {
    const mark = stateMark(state)
    sent.set(state.folder, mark)
    return { ...state, mark }
  }
  if (isProjectState(value)) return marked(value)
  const inner = value && typeof value === 'object' ? (value as { state?: unknown }).state : undefined
  return isProjectState(inner) ? { ...(value as object), state: marked(inner) } : value
}
