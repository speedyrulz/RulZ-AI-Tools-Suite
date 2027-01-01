// What the model is reminded of with every request. Small models take little text at once, so older answers are shortened and the oldest
// messages go first. A tool call and its answers always stay together: no server takes one without the other.
export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string
  tool_calls?: { id: string; type: 'function'; function: { name: string; arguments: string } }[]
  tool_call_id?: string
}

export interface ToolCall {
  id: string
  name: string
  /** JSON, as the model wrote it. */
  args: string
}

export interface Round {
  text: string
  calls: ToolCall[]
  /** One for each call. A missing one was not carried out. */
  answers: string[]
}

/** One message of the person and what came of it. */
export interface Turn {
  asked: string
  rounds: Round[]
  /** null: it was ended before the model answered. */
  answer: string | null
  /** Steps of Undo it made, by their numbers (ProjectView.step). */
  changes?: number[]
}

/** Rounds of the newest message whose answers stay whole when there is no room for all. */
const WHOLE = 2
const LONGEST_OLD = 200
export const NOT_DONE = '{"refused":"This was not carried out."}'
/** Behind the newest message: after an English talk models forget the rule about it, and the app's answers are English too. */
export const LANGUAGE = '\n(Answer in the language of this message.)'
const ENDED = '(This was ended before it was done. Go on with it only when the person says so.)'

function shorten(answer: string): string {
  if (answer.length <= LONGEST_OLD) return answer
  try {
    const { said } = JSON.parse(answer) as { said?: unknown }
    if (typeof said === 'string') return JSON.stringify({ said: said.slice(0, 600) })
  } catch {
    /* it is no answer with a sentence */
  }
  return '{"note":"This answer is old and was left out. Ask again when you need it."}'
}

/** A server refuses a talk with broken JSON or a strange name in it, also when it came from its own model. */
function clean({ id, name, args }: ToolCall): NonNullable<ChatMessage['tool_calls']>[number] {
  let text = '{}'
  try {
    const given = JSON.parse(args) as unknown
    if (given && typeof given === 'object' && !Array.isArray(given) && args.length <= 4000) text = args
  } catch {
    /* the answer says what was wrong */
  }
  return { id, type: 'function', function: { name: name.replace(/[^\w-]/g, '_').slice(0, 60) || 'unknown', arguments: text } }
}

const messagesOf = (round: Round, whole: boolean): ChatMessage[] => [
  { role: 'assistant', content: round.text, tool_calls: round.calls.map(clean) },
  ...round.calls.map((call, i): ChatMessage => ({ role: 'tool', tool_call_id: call.id, content: whole ? (round.answers[i] ?? NOT_DONE) : shorten(round.answers[i] ?? NOT_DONE) }))
]

const lengthOf = (messages: readonly ChatMessage[]): number => messages.reduce((sum, m) => sum + m.content.length + (m.tool_calls?.reduce((n, c) => n + c.function.name.length + c.function.arguments.length + 40, 0) ?? 0), 0)

/** The talk in at most about `room` letters. The newest message and its last round are always in it. */
export function messagesFor(turns: readonly Turn[], room: number): ChatMessage[] {
  const now = turns.at(-1)
  if (!now) return []
  // A model that does not see its first answers any more looks at everything again.
  const all = now.rounds.map((r) => messagesOf(r, true))
  const rounds = all.reduce((sum, r) => sum + lengthOf(r), now.asked.length) <= room ? all : now.rounds.map((r, i) => messagesOf(r, i >= now.rounds.length - WHOLE))
  const asked: ChatMessage = { role: 'user', content: now.asked + LANGUAGE }
  let left = room - asked.content.length
  const newest: ChatMessage[][] = []
  for (const round of rounds.reverse()) {
    left -= lengthOf(round)
    if (newest.length > 0 && left < 0) break
    newest.unshift(round)
  }
  const older: ChatMessage[][] = []
  for (const turn of newest.length === rounds.length ? turns.slice(0, -1).reverse() : []) {
    const all: ChatMessage[] = [{ role: 'user', content: turn.asked }, ...turn.rounds.flatMap((r) => messagesOf(r, false)), { role: 'assistant', content: turn.answer || ENDED }]
    left -= lengthOf(all)
    if (left < 0) break
    older.unshift(all)
  }
  return [...older.flat(), asked, ...newest.flat()]
}
