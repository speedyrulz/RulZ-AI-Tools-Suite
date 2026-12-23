// Fans the live socket's events out to the pages that asked for a topic, and keeps the set of topics the open pages
// want (reference counted: each page asks with useLiveTopics, the store sends the union).

type Handler = (data: unknown) => void

const handlers = new Map<string, Set<Handler>>()

export function onTopic(topic: string, fn: Handler): () => void {
  let set = handlers.get(topic)
  if (!set) handlers.set(topic, (set = new Set()))
  set.add(fn)
  return () => {
    set.delete(fn)
  }
}

export function emitTopic(topic: string, data: unknown): void {
  handlers.get(topic)?.forEach((fn) => fn(data))
}

export interface Want {
  topics: string[]
  run?: string
}

export const BASE_TOPICS = ['current', 'machine']

/** The subscription for what the open pages want: the frame's two topics plus theirs, sorted; the run id of the last page that gave one. */
export function unionWants(wants: Iterable<Want>): { topics: string[]; run?: string } {
  const topics = new Set(BASE_TOPICS)
  let run: string | undefined
  for (const w of wants) {
    w.topics.forEach((t) => topics.add(t))
    if (w.run) run = w.run
  }
  return { topics: [...topics].sort(), run }
}
