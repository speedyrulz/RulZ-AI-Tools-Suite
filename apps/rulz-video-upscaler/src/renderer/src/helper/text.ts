// The words of the helper's panel that depend on something.
import type { HelperCard, HelperEntry, HelperPlace, HelperServer, HelperSetup, HelperState } from '@shared/helper'

export const SERVERS: { id: HelperServer; title: string; where: string }[] = [
  { id: 'ollama', title: 'Ollama', where: 'On this PC' },
  { id: 'lmstudio', title: 'LM Studio', where: 'On this PC' },
  { id: 'llmsuite', title: 'RulZ LLM Suite', where: 'On this PC' },
  { id: 'openrouter', title: 'OpenRouter', where: 'Online' },
  { id: 'other', title: 'Another server', where: 'At any address' }
]

const parsed = (url: string): URL | null => {
  try {
    return new URL(url)
  } catch {
    return null
  }
}
export const hostOf = (url: string): string => parsed(url)?.host || url
export const originOf = (url: string): string => parsed(url)?.origin ?? ''

/** Where the model runs, for the head of the panel. */
export function placeText(place: HelperPlace | null, url: string): string {
  if (place === null) return 'Not set up yet'
  return place === 'pc' ? 'On this PC' : place === 'network' ? 'In your network' : `Online: ${hostOf(url)}`
}

/** The person still has to agree to this online server. */
export const mustAgree = (setup: HelperSetup, place: HelperPlace | null): boolean => place === 'online' && setup.agreed !== originOf(setup.url)

export const isReady = ({ setup, place }: HelperState): boolean => setup.server !== null && place !== null && setup.model !== '' && !mustAgree(setup, place)

export const EXAMPLES = {
  video: ['Make it 2K and keep the faces like they are', 'Put a box on every face and let it follow', 'Which shots are there, and what is set?'],
  image: ['Make it 2K and keep the faces like they are', 'Put a box on every face', 'What is set now?']
}

/** The newest change in the talk that can be a step of Undo. */
export const newestChange = (talk: HelperEntry[]): number | null =>
  talk.findLast((e) => e.kind === 'step' && e.change && e.state === 'done' && e.cmd !== 'undo' && e.cmd !== 'redo')?.id ?? null

/** A question for someone who works elsewhere, so that the keyboard did not go to it. */
export const askedText = ({ title, lines, yes, no }: HelperCard): string => `The helper has a question: ${title} ${lines.join(' ')} The buttons are "${yes}" and "${no}".`

/** What is read out: the newest entry that does not grow or change any more. */
export function finished({ talk, busy }: Pick<HelperState, 'talk' | 'busy'>): string {
  const last = talk.at(-1)
  if (!last || last.kind === 'person') return ''
  if (last.kind === 'helper') return busy === 'thinking' ? '' : `Helper: ${last.text}`
  // A note of the app can come at once behind the answer.
  const at = talk.findLastIndex((e) => e.kind !== 'note')
  if (last.kind === 'note' && talk[at]?.kind === 'helper') return `Helper: ${talk.slice(at).map((e) => e.text).join(' ')}`
  return last.kind === 'step' && last.state === 'running' ? '' : last.text
}
