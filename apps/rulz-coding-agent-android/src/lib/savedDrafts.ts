// Unsent text in the message box, kept on the phone so it survives the app being closed. Pure, so tests can run it.
// (lib/drafts.ts is something else: the draft model's readout.)

export interface Drafts {
  drafts: Record<string, string>
  /** The question (its id) a draft answers, for the drafts that are an answer. */
  draftFor: Record<string, string>
}

type Saved = Record<string, { text: string; question?: string }>

/**
 * What goes to storage. Text typed with no computer chosen (a key without '|') is not kept. The list of computers is
 * not asked: it is empty before it has loaded and after a failed read, which must not erase anything.
 */
export function toSaved({ drafts, draftFor }: Drafts): Saved {
  const saved: Saved = {}
  for (const [key, text] of Object.entries(drafts)) {
    if (key.includes('|') && text) saved[key] = draftFor[key] ? { text, question: draftFor[key] } : { text }
  }
  return saved
}

/** What was saved; anything damaged is left out. */
export function fromSaved(raw: unknown): Drafts {
  const out: Drafts = { drafts: {}, draftFor: {} }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return out
  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    const { text, question } = (value ?? {}) as { text?: unknown; question?: unknown }
    if (!key.includes('|') || typeof text !== 'string' || !text) continue
    // An answer whose question can't be read must not pass for ordinary text: it could be sent to another question.
    if (question !== undefined && (typeof question !== 'string' || !question)) continue
    out.drafts[key] = text
    if (question) out.draftFor[key] = question
  }
  return out
}

/** Without the drafts of these computers. The same object when there were none. */
export function withoutComputers(state: Drafts, ids: string[]): Drafts {
  const gone = (key: string): boolean => ids.some((id) => key.startsWith(`${id}|`))
  if (!Object.keys(state.drafts).some(gone) && !Object.keys(state.draftFor).some(gone)) return state
  const kept = (all: Record<string, string>): Record<string, string> => Object.fromEntries(Object.entries(all).filter(([key]) => !gone(key)))
  return { drafts: kept(state.drafts), draftFor: kept(state.draftFor) }
}
