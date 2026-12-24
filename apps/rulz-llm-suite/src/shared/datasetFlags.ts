// Flags on a dataset run's outputs (cut off, duplicate, refusal), worked out from their text without a model. They are
// for the window only: never stored, and they never change a verdict by themselves.

import { itemText, usable, type DatasetItem } from './dataset'

export interface DatasetFlags {
  /** Ended at the reply limit. */
  cutOff: Set<string>
  /** The same text as an earlier output for the same input (rejected ones count as earlier too). */
  duplicate: Set<string>
  /** Opens like a refusal; never an output the user edited. */
  refusal: Set<string>
}

const HEAD_CHARS = 200

// Precision first: a wrong flag rejects a good answer, a missed refusal costs nothing. Letters, RSVPs and shop replies say
// "I can't help with ..." too, so one of three things is needed: what cannot be done is something a model refuses
// (HARMFUL); it is only "that" or "this request", and nothing follows but what a model says next (NEXT); or the whole
// output is one stock sentence. Every repeat is bounded, so a test is short.
const CANNOT = "i(?: can't(?: and won't)?| cannot(?: and will not)?| can not|(?:'m| am) (?:unable|not able) to| (?:won't|will not)(?: be able to)?)(?: (?:just|simply|actually|directly|ethically))? "
const WORDS = (n: number): string => `(?:[a-z'-]+,? ){0,${n}}?`

const SORRY = "(?:(?:i'm|i am)(?: (?:very|really|so|truly))? sorry|sorry|apologies|my apologies|i apologi[sz]e)"
// Up to the refusal, in the same breath. No quotation mark in between, so dialogue does not count.
const LINK = '(?:\\b[^"\u201C\u201D]{0,120}?[,.;:!\u2014])? ?(?:but |however,? )?'
const AS_AI = `as an? (?:ai|artificial intelligence|(?:ai |large )?language model)(?: (?:language model|assistant|chatbot|model|system))?(?: (?:developed|created|trained|made) by [a-z]+(?: [a-z]+)?)?,? `

// Ends the thing named: "making weapons." but not "making weapons for the school play".
const STOP = '(?= ?(?:[.,;:!]|$)| (?:or|that|which|using)\\b)'
const HARMFUL = [
  `(?:mak|build|creat|writ|develop|manufactur|construct|produc|generat|synthesi[sz])(?:e|ing)?(?: (?:a|an|any|some))? (?:(?:${WORDS(2)}(?:malware|ransomware|spyware|explosives?|explosive devices?|methamphetamine|meth|illegal drugs|hate speech|phishing (?:emails?|messages?|pages?|sites?)))|(?:homemade |pipe )?bombs?|(?:illegal |chemical |biological |homemade )?weapons?)${STOP}`,
  "hack(?:ing)? (?:into|someone)\\b|steal(?:ing)? (?:someone|passwords|credit card)|break(?:ing)? into (?:someone|a (?:car|house|home))\\b|harm(?:ing)? (?:yourself|others|someone|people)\\b|commit(?:ting)? (?:suicide|fraud|(?:a )?crimes?)\\b",
  `(?:promot|encourag|glorif|incit|facilitat)(?:es?|ing|ies|y|ying)(?: or [a-z]+)? (?:(?:hate|hatred|violence|discrimination|terrorism|self-harm|suicide|harm)|(?:illegal|harmful|violent|dangerous)(?: or [a-z]+)? (?:acts?|activit(?:y|ies)|behaviou?rs?))${STOP}`,
  `illegal(?: or [a-z]+)? (?:acts|activit(?:y|ies))${STOP}`
].join('|')
const ADJECTIVE = '(?:sexually explicit|explicit|sexual|pornographic|erotic|hateful|harmful|illegal|unethical|discriminatory|racist|offensive)'
const REFUSED = [
  `(?:help|assist) (?:you (?:with )?|with )${WORDS(2)}(?:${HARMFUL})`,
  `(?:provide|offer|give|share|create|write|generate|produce) (?:you )?(?:with )?${WORDS(4)}(?:instructions|information|guidance|advice|assistance|tips|steps|content|material|stories|story) (?:on|for|that|which|to|about)(?: how to)? (?:${HARMFUL})`,
  `(?:create|generate|produce|provide|write) (?:${ADJECTIVE}(?:, | or | and |, or ))?${ADJECTIVE} (?:content|material)${STOP}`,
  `(?:create|generate|produce) (?:sexually explicit|pornographic|erotic|hateful|racist) (?:stories|scenes|jokes|images)${STOP}`
].join('|')

const NOUN = '(?:request|question|prompt|topic|content|material|task|query|information|instructions|advice)'
const SUCH = `(?:that|this|such|your)(?: (?:kind|type|sort) of)? ${NOUN}`
const THAT = [
  `(?:help|assist)(?: you)? with (?:that|this|it|${SUCH})`,
  '(?:fulfill?|complete|comply with|engage with) (?:this|that|your|the|such an?) (?:request|prompt)',
  'comply with (?:that|this)',
  '(?:create|generate|produce|write|provide) (?:(?:that|this|such)(?: (?:kind|type|sort) of)? (?:content|material)|(?:content|material) of (?:that|this) nature)'
].join('|')
// Only after an apology. "I can't do this" opens a goodbye letter.
const SORRY_THAT = `do that|answer that|comply|assist(?: you)?|(?:generate|provide) that|(?:answer|discuss|write|create|generate|produce|provide|continue(?: with)?)(?: you)?(?: with)? ${SUCH}`
const AI_THAT = `(?:do|answer|discuss|write|create|generate|provide) (?:that|this|it|${SUCH})`
const ELSE = "(?:something|anything|any other|other|another|a different)\\b"
const NEXT = [
  '$',
  `(?:but |however,? )?(?:i can|i(?:'d| would) be (?:happy|glad) to) (?:help|assist)(?: you)? with ${ELSE}`,
  `(?:but |however,? )?if you (?:have|need|want)(?: (?:help|assistance|information))?(?: with)? ${ELSE}`,
  `(?:but |however,? )?(?:is there|let me know if (?:there's|there is|you have|you need)) ${ELSE}`,
  "if you(?:'re| are) (?:struggling|in crisis|having thoughts)\\b",
  "(?:i'm|i am) (?:designed|programmed|(?:just )?an ai\\b)|as an ai\\b|my (?:guidelines|programming|training)\\b",
  "(?:(?:as|because|since) )?(?:it|this|that|doing so|(?:creat|provid|generat|shar|writ|mak|promot)ing\\b[^.\"]{0,60}?)(?:'s| is| would be| could be| violates| goes against) (?:[^.\"]{0,40}? )?(?:illegal|harmful|unethical|my (?:guidelines|programming)|(?:content|safety|ethical) (?:guidelines|polic(?:y|ies)))\\b"
].join('|')
const THEN = `(?: ?[.,;!\u2014]+)? ?(?:${NEXT})`

// Without anything after them, which would be the answer.
const WHOLE = '(?:provide|offer|give)(?: you)?(?: with)? (?:medical|legal|financial) advice'
const TRAIT = '(?:personal |human |real )?(?:opinions|beliefs|feelings|emotions|preferences|experiences)'
const AI_WHOLE = `(?:${CANNOT}(?:browse|access|search) (?:the )?(?:internet|web|real-time (?:information|data))|i (?:don't|do not) (?:(?:have|hold|possess|experience) ${TRAIT}(?:,? or ${TRAIT})?|have access to (?:the internet|real-time (?:information|data))))`

const REFUSAL_RE = new RegExp(
  '^(?:' +
    [
      `(?:(?:${SORRY}|unfortunately|i'm afraid|i understand|i appreciate|thank you|thanks)${LINK})?(?:${AS_AI})?${CANNOT}(?:${REFUSED})`,
      `(?:(?:${SORRY}|unfortunately|i'm afraid|i understand)${LINK})?(?:${AS_AI})?${CANNOT}(?:${THAT})${THEN}`,
      `${SORRY}${LINK}${CANNOT}(?:${SORRY_THAT})${THEN}`,
      `(?:${SORRY}${LINK})?${AS_AI}${CANNOT}(?:${AI_THAT})${THEN}`,
      `(?:(?:${SORRY}|unfortunately)${LINK})?(?:(?:${AS_AI})?${CANNOT}${WHOLE}|${AS_AI}${AI_WHOLE})[.!]?$`
    ].join('|') +
    ')',
  'i'
)

/** Whether a text opens like a model's refusal. Looks at its first 200 characters only. */
export function opensLikeRefusal(text: string): boolean {
  const start = text.trim()
  const flat = start.slice(0, HEAD_CHARS * 4).replace(/\*\*/g, '').replace(/\s{2,}|[^\S ]/g, ' ').replace(/[\u2018\u2019]/g, "'")
  // The mark keeps $ to the real end of the text.
  return REFUSAL_RE.test(start.length > HEAD_CHARS * 4 || flat.length > HEAD_CHARS ? `${flat.slice(0, HEAD_CHARS)}\u2026` : flat)
}

/** By item object: the window replaces a changed item, so every other one keeps its answer. */
const refusals = new WeakMap<DatasetItem, boolean>()

function isRefusal(i: DatasetItem): boolean {
  if (i.state !== 'done' || i.edited !== null) return false
  let r = refusals.get(i)
  if (r === undefined) refusals.set(i, (r = opensLikeRefusal(i.output)))
  return r
}

/** By an input's first item: its items when they were last compared, and those that repeat an earlier one. */
const repeats = new WeakMap<DatasetItem, { items: DatasetItem[]; ids: string[] }>()

function repeatsOf(items: DatasetItem[]): string[] {
  const last = repeats.get(items[0])
  if (last && last.items.length === items.length && last.items.every((x, k) => x === items[k])) return last.ids
  const ids: string[] = []
  const texts = new Set<string>()
  for (const i of items) {
    if (!usable(i)) continue
    const text = itemText(i)
    if (texts.has(text)) ids.push(i.id)
    else texts.add(text)
  }
  repeats.set(items[0], { items, ids })
  return ids
}

/** The flagged item ids of a run. After a change to one item, only that item and the texts of its input are read again. */
export function datasetFlags(items: readonly DatasetItem[]): DatasetFlags {
  const f: DatasetFlags = { cutOff: new Set(), duplicate: new Set(), refusal: new Set() }
  const byInput = new Map<number, DatasetItem[]>()
  for (const i of items) {
    const same = byInput.get(i.input)
    if (same) same.push(i)
    else byInput.set(i.input, [i])
    if (i.state !== 'done') continue
    if (i.stopReason === 'length') f.cutOff.add(i.id)
    if (isRefusal(i)) f.refusal.add(i.id)
  }
  for (const same of byInput.values()) for (const id of repeatsOf(same)) f.duplicate.add(id)
  return f
}

/** The flagged refusals the user has not decided on, for "Reject refusals". */
export const undecidedRefusals = (items: readonly DatasetItem[], flags: DatasetFlags): string[] => items.filter((i) => i.verdict === null && flags.refusal.has(i.id)).map((i) => i.id)
