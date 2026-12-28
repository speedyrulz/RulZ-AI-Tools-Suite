// The text of the load-settings benchmark's prompts. A prompt is a long padding that brings it to the chosen length,
// between a short opening and a hand-written tail that sets up what the model writes: a chat answer, more records of a
// JSON list, the next part of a story, or the padding again. Pure, so the same prompt is built on every run and tests can
// read it.
//
// The padding is generated, not one sentence repeated: a prompt that repeats itself lets the model repeat it back, which
// is the best case for speculative decoding and for Faster repeated text and so overstates both. The one kind that does
// measure this best case, copying, says so by its name.
import type { BenchTextKind } from '@shared/benchmark'

/** What a kind's prompt is built from: the padding goes between the two. */
export interface BenchFrame {
  before: string
  after: string
}

// ---- padding ----

/** A small seeded generator (mulberry32): the same numbers on every computer and every run. */
function seeded(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const words = (s: string): string[] => s.split(' ')

const ROLES = words(
  'baker surveyor pilot clerk gardener mason courier weaver ferryman librarian glazier farrier beekeeper cooper tailor miller printer joiner warden chandler tinsmith apothecary shepherd cartwright innkeeper locksmith potter saddler thatcher bookbinder quarryman signalman drover ropemaker brewer fletcher dyer cobbler engraver carter'
)
const PLACES = words(
  'orchard quay granary workshop crossroads boathouse market mill chapel footbridge cellar courtyard lighthouse greenhouse depot quarry ferry archive stable foundry meadow causeway tollhouse reservoir vineyard belfry wharf pasture smithy loft arcade kiln slipway towpath cloister paddock gatehouse warehouse terrace dairy'
)
const THINGS = words(
  'ledgers barrels lanterns crates sacks timbers tiles ropes kettles saddles shutters baskets anvils candles ladders bottles hinges blankets buckets maps seedlings chisels wheels ribbons nails jars oars bricks bells sieves spools planks kegs pulleys flagstones trowels awnings drawers hampers lenses'
)
const QUALITIES = words(
  'narrow patient crooked quiet stubborn pale heavy borrowed uneven careful dusty bright hollow faded sturdy damp brittle spare tangled polished mended crowded shallow blunt tidy weathered loose steep mild plain rusted sunken lopsided grey salted warm cracked folded silent upright'
)
const ACTIONS = words(
  'counted repaired carried measured stacked borrowed painted sorted weighed mended delivered inspected traded polished labelled moved cleaned tested collected wrapped stored replaced sharpened tied oiled examined unloaded returned emptied numbered patched lifted stitched hauled dried bundled salvaged rinsed stamped mislaid'
)
const MATERIALS = words(
  'tar cedar lime wool copper flax tallow slate clay oak linen brine resin chalk barley tin wax hemp soot juniper honey iron straw vinegar pitch leather salt ash amber moss rye plaster'
)
const UNITS = words('paces bundles pounds yards hours coins rows loads sheets gallons steps days lengths measures handfuls cartloads weeks pints spans bushels turns shifts')
const TIMES = [
  'before dawn',
  'at noon',
  'after supper',
  'on Tuesday',
  'in early spring',
  'during the thaw',
  'at dusk',
  'last winter',
  'on market day',
  'after the storm',
  'by midsummer',
  'at first light',
  'that evening',
  'on the ninth',
  'before the frost',
  'late in autumn',
  'between the bells',
  'after the harvest',
  'around midnight',
  'on a windless afternoon',
  'the following week',
  'two days later',
  'at the turn of the tide',
  'early on Friday'
]
const LINKS = [', and', ', but', ', so', ', while', '; meanwhile', ', although', ', because', ', and afterwards', ', yet', '; by then', ', which is why', ', until']

type Draw = <T>(list: readonly T[]) => T

/** Two different entries of a list, so a sentence never names the same thing twice. */
function two<T>(d: Draw, list: readonly T[]): [T, T] {
  const a = d(list)
  let b = d(list)
  while (b === a) b = d(list)
  return [a, b]
}

/** Clause patterns: each fills several slots, so two uses of one pattern rarely read alike. */
const CLAUSES: ((d: Draw, n: () => number) => string)[] = [
  (d, n) => `the ${d(ROLES)} ${d(ACTIONS)} ${n()} ${d(QUALITIES)} ${d(THINGS)} near the ${d(PLACES)}`,
  (d, n) => `${d(TIMES)} the ${d(QUALITIES)} ${d(PLACES)} held ${n()} ${d(THINGS)}`,
  (d) => `nobody at the ${d(PLACES)} remembered who ${d(ACTIONS)} the ${d(QUALITIES)} ${d(THINGS)}`,
  (d) => `a ${d(QUALITIES)} ${d(ROLES)} from the ${d(PLACES)} ${d(ACTIONS)} the ${d(THINGS)} ${d(TIMES)}`,
  (d) => `the ${d(THINGS)} in the ${d(QUALITIES)} ${d(PLACES)} were ${d(ACTIONS)} by the ${d(ROLES)}`,
  (d, n) => `${n()} ${d(UNITS)} of ${d(MATERIALS)} went to the ${d(ROLES)} at the ${d(PLACES)}`,
  (d) => {
    const [a, b] = two(d, ROLES)
    return `the ${a} and the ${b} argued about the ${d(QUALITIES)} ${d(THINGS)}`
  },
  (d, n) => `it took ${n()} ${d(UNITS)} to reach the ${d(QUALITIES)} ${d(PLACES)} with the ${d(THINGS)}`,
  (d) => `the ${d(PLACES)} smelled of ${d(MATERIALS)} whenever the ${d(ROLES)} ${d(ACTIONS)} the ${d(THINGS)}`,
  (d, n) => `the ${d(ROLES)} paid ${n()} coins for ${d(QUALITIES)} ${d(THINGS)} made of ${d(MATERIALS)}`,
  (d) => `${d(TIMES)} a ${d(ROLES)} left ${d(QUALITIES)} ${d(THINGS)} beside the ${d(PLACES)}`,
  (d, n) => `the ${d(QUALITIES)} ${d(THINGS)} stayed in the ${d(PLACES)} for ${n()} ${d(UNITS)}`,
  (d) => {
    const [a, b] = two(d, MATERIALS)
    return `${a} and ${b} were all the ${d(ROLES)} kept in the ${d(QUALITIES)} ${d(PLACES)}`
  },
  (d, n) => `someone ${d(ACTIONS)} ${n()} ${d(THINGS)} and blamed the ${d(QUALITIES)} ${d(ROLES)}`,
  (d) => {
    const [a, b] = two(d, PLACES)
    return `the road from the ${a} to the ${b} was ${d(QUALITIES)} ${d(TIMES)}`
  },
  (d, n) => `the ${d(ROLES)} wrote that ${n()} ${d(THINGS)} had been ${d(ACTIONS)} ${d(TIMES)}`,
  (d) => `${d(QUALITIES)} ${d(THINGS)} cost more at the ${d(PLACES)} than ${d(MATERIALS)} did ${d(TIMES)}`,
  (d, n) => `a ${d(ROLES)} with ${n()} ${d(THINGS)} waited at the ${d(QUALITIES)} ${d(PLACES)}`,
  (d) => `the ${d(QUALITIES)} ${d(ROLES)} never ${d(ACTIONS)} ${d(THINGS)} without ${d(MATERIALS)}`,
  (d, n) => `${d(TIMES)} the ${d(ROLES)} found ${n()} ${d(THINGS)} under the ${d(PLACES)}`,
  (d) => {
    const [a, b] = two(d, THINGS)
    return `the ${d(ROLES)} swapped the ${a} for ${d(QUALITIES)} ${b} at the ${d(PLACES)}`
  },
  (d, n) => `rain kept the ${d(ROLES)} in the ${d(PLACES)} for ${n()} ${d(UNITS)} ${d(TIMES)}`,
  (d) => `whoever ${d(ACTIONS)} the ${d(THINGS)} left ${d(MATERIALS)} on the ${d(QUALITIES)} ${d(PLACES)} floor`,
  (d, n) => `the list for the ${d(PLACES)} named ${n()} ${d(QUALITIES)} ${d(THINGS)} and a ${d(ROLES)}`
]

/** The seed of the padding: one fixed text for every run, so runs can be compared. */
const PADDING_SEED = 0x52554c5a
/** No passage of this many words appears twice in the padding. */
export const PADDING_UNIQUE_WORDS = 8

const bare = (text: string): string[] => text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/).filter(Boolean)

/**
 * At least `minChars` characters of padding: plain sentences in paragraphs, always the same text (a longer padding
 * starts with the shorter one). Sentences are drawn from the patterns above with a seeded generator, and a sentence
 * that would repeat a passage of PADDING_UNIQUE_WORDS words written earlier is drawn again.
 */
export function benchPadding(minChars: number): string {
  const next = seeded(PADDING_SEED)
  const draw: Draw = (list) => list[Math.floor(next() * list.length)]
  const number = (): number => 2 + Math.floor(next() * 497)
  // The pattern used last is not used again straight away, so neighbouring clauses are built differently.
  let last = -1
  const clause = (): string => {
    let i = Math.floor(next() * CLAUSES.length)
    while (i === last) i = Math.floor(next() * CLAUSES.length)
    last = i
    return CLAUSES[i](draw, number)
  }
  const sentence = (): string => {
    let s = clause()
    if (next() < 0.55) s += `${draw(LINKS)} ${clause()}`
    return `${s[0].toUpperCase()}${s.slice(1)}.`
  }
  const seen = new Set<string>()
  const written: string[] = []
  // The passages a new sentence would add (those that reach into it); null when one of them was written before.
  const fresh = (s: string): string[] | null => {
    const tail = [...written.slice(-(PADDING_UNIQUE_WORDS - 1)), ...bare(s)]
    const added: string[] = []
    for (let i = 0; i + PADDING_UNIQUE_WORDS <= tail.length; i++) {
      const passage = tail.slice(i, i + PADDING_UNIQUE_WORDS).join(' ')
      if (seen.has(passage) || added.includes(passage)) return null
      added.push(passage)
    }
    return added
  }
  let out = ''
  let left = 0
  while (out.length < minChars) {
    let s = sentence()
    let passages = fresh(s)
    // Bounded, so a run of bad luck cannot hang the benchmark; in practice the second draw is new.
    for (let tries = 0; !passages && tries < 50; tries++) {
      s = sentence()
      passages = fresh(s)
    }
    for (const p of passages ?? []) seen.add(p)
    written.push(...bare(s))
    if (out) out += left > 0 ? ' ' : '\n\n'
    if (left <= 0) left = 3 + Math.floor(next() * 4)
    left--
    out += s
  }
  return out
}

// ---- what the model is asked to write ----

/** Stands where the padding goes in the conversation while the model's chat template is applied; never part of a prompt. */
export const PADDING_MARK = '[[RULZ-BENCH-NOTES]]'

const NOTES_INTRO =
  "Before I ask my question, here are the notes I have been keeping in my journal, pasted as they are. They are a jumble, so there is no need to comment on them.\n\n"
const NOTES_END = '\n\n[end of the pasted notes]'
const ACKNOWLEDGED = 'Thanks, I have your notes. What would you like to ask?'
const QUESTION =
  'I have just moved into a flat with a small north-facing balcony, and I want to grow herbs and a few salad leaves out there this year. ' +
  'I have never grown anything before. Can you explain, in practical terms, how I should go about it? ' +
  'I would like to know which plants cope with little direct sun, what size of pots and what kind of soil to buy, how often to water and how to tell when I am overdoing it, ' +
  'and what to do about the wind, since the balcony is on the fifth floor. ' +
  'Please also tell me what a realistic first month looks like, week by week, and which mistakes beginners usually make, so that I can avoid them. ' +
  'I would rather have a thorough explanation than a short list.'

/**
 * The conversation as chat messages for the model's own template: the padding (PADDING_MARK) is notes the user pasted in an
 * earlier turn, and the last turn asks for a practical explanation, so the model answers in ordinary chat style.
 */
export function chatMessages(): { role: 'user' | 'assistant'; content: string }[] {
  return [
    { role: 'user', content: `${NOTES_INTRO}${PADDING_MARK}${NOTES_END}` },
    { role: 'assistant', content: ACKNOWLEDGED },
    { role: 'user', content: QUESTION }
  ]
}

/**
 * The templated conversation cut at the padding. Null when the mark is not in it exactly once (a template that drops or
 * rewrites earlier turns): the plain layout is used then.
 */
export function frameFromTemplate(prompt: string): BenchFrame | null {
  const parts = prompt.split(PADDING_MARK)
  return parts.length === 2 ? { before: parts[0], after: parts[1] } : null
}

/** The same conversation without a chat template, for a model whose template cannot be applied. */
export function plainChatFrame(): BenchFrame {
  return { before: `User: ${NOTES_INTRO}`, after: `${NOTES_END}\n\nAssistant: ${ACKNOWLEDGED}\n\nUser: ${QUESTION}\n\nAssistant:` }
}

const RECORDS = [
  { id: 1, item: 'brass hinge, 60 mm', category: 'hardware', quantity: 140, unit_price: 1.85, shelf: 'B2' },
  { id: 2, item: 'linseed oil, 1 litre', category: 'finishes', quantity: 18, unit_price: 9.4, shelf: 'D1' },
  { id: 3, item: 'oak dowel, 12 mm', category: 'timber', quantity: 320, unit_price: 0.35, shelf: 'A4' },
  { id: 4, item: 'sanding sheet, 180 grit', category: 'abrasives', quantity: 75, unit_price: 0.6, shelf: 'C3' }
]

/** The start of a JSON list with complete records and no end, so the model writes more records. */
function structuredTail(): string {
  const list = JSON.stringify(RECORDS, null, 2)
  // Cut the closing bracket and leave a comma: the next thing to write is another record.
  return `\n\nThe stock of the workshop, exported from its inventory system as JSON, one record per item:\n\n${list.slice(0, list.lastIndexOf('\n'))},\n`
}

const STORY = [
  'The Tide Bell',
  'Marit had been keeper of the tide bell for eleven days when it rang by itself.',
  'She was in the kitchen of the bell house, scraping burnt porridge from the bottom of a pan, and at first she took the sound for a spoon dropped on the flagstones. ' +
    'Then it came again, low and round, and the window glass hummed with it. Nobody rang the bell at that hour. ' +
    'Nobody rang it at all except her, twice a day, when the water reached the red mark on the harbour wall.',
  'She dried her hands on her skirt and climbed the forty-one steps to the lantern room. The rope hung where she had left it, coiled on its hook, and it was not moving. ' +
    'Out past the breakwater the sea lay flat and grey as a roof slate. There was no wind, and no boats were out.',
  'The bell rang a third time while she was looking at it.',
  'Old Henrik, who had kept the bell for thirty years before his knees gave out, had told her a great many things about tides and tar and the proper way to grease a pivot. ' +
    'He had not told her about this.'
]

/** The opening of a short story, ending between paragraphs, so the model writes the next one. */
function proseTail(): string {
  return `\n\n* * *\n\n${STORY.join('\n\n')}\n\n`
}

/**
 * The padding as notes to be written out again, ending after their first sentence, so the model goes on with the second.
 * What it copies is the padding itself: it is as long as the prompt allows, and as it is random text, hard to guess in any
 * other way than by copying.
 */
function copyFrame(): BenchFrame {
  return {
    before: 'The notes from the workshop journal, as they were first written down:\n\n',
    after: `\n\n[end of the notes]\n\nThe same notes again, copied word for word from the beginning, with nothing left out and nothing changed:\n\n${benchPadding(1)}`
  }
}

/** The text around the padding for the kinds that need no chat template. */
export function kindFrame(kind: Exclude<BenchTextKind, 'conversation'>): BenchFrame {
  if (kind === 'copy') return copyFrame()
  return { before: '', after: kind === 'structured' ? structuredTail() : proseTail() }
}

// ---- the same texts for an engine that only answers chats (Basalt) ----

const MORE_RECORDS =
  'The list above stops after four records, but the workshop has 400 items. Write the records that follow, from id 5 on, in exactly the same format. ' +
  'Write every record out in full, without shortening the list, and write nothing but records.'
const COPY_NOTES = 'Write the notes above again, copied word for word from the beginning, with nothing left out and nothing changed. Write nothing but the notes.'
const MORE_STORY = 'The story above stops here. Write how it goes on, in the same style and at length, at least 4000 words. Write nothing but the story.'

/**
 * The first words of a request: a number no other request to the same server starts with. Basalt goes on from an earlier
 * prompt when a new one starts with all of it, so a different start makes it read every prompt whole. The numbers are the same
 * for every combination and all have five digits, so the prompts differ in nothing else and stay equally long.
 */
export function promptOpening(request: number): string {
  // A step that shares no factor with 90,000 reaches every five-digit number once before one comes back.
  return `${10_000 + ((request * 37_117) % 90_000)}. `
}

/**
 * One kind of text as a chat: the same opening, padding and tail that llama.cpp continues as plain text. The story, the
 * list and the copy are asked for in words, because not every model of Basalt goes on writing a reply that was begun for it.
 * The story and the list ask for far more than a measurement writes, so that a reply rarely ends before the wanted length.
 */
export function kindChat(kind: BenchTextKind, opening: string, padding: string): { role: 'user' | 'assistant'; content: string }[] {
  if (kind === 'conversation') return chatMessages().map((m, i) => (i === 0 ? { ...m, content: opening + m.content.replace(PADDING_MARK, () => padding) } : m))
  const { before, after } = kindFrame(kind)
  // The notes end where the copy would begin: a chat is asked for all of it.
  if (kind === 'copy') return [{ role: 'user', content: `${opening}${before}${padding}\n\n[end of the notes]\n\n${COPY_NOTES}` }]
  return [{ role: 'user', content: `${opening}${padding}${after.trimEnd()}\n\n${kind === 'structured' ? MORE_RECORDS : MORE_STORY}` }]
}
