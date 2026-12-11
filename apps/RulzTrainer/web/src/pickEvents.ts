// "The person picked a model": the Train page's model controls report a change they make to the draft here. Only
// DraftStore.set (a control the person used) calls notifyPick; loading a draft, a config file, a restore or any
// programmatic change goes through other paths and never does.

export const PICK_KEYS: readonly string[] = ['model_preset', 'model_path']

type Listener = (key: string) => void
const listeners = new Set<Listener>()

export function onUserPick(l: Listener): () => void {
  listeners.add(l)
  return () => { listeners.delete(l) }
}

export function notifyPick(key: string): void {
  if (!PICK_KEYS.includes(key)) return
  listeners.forEach((l) => l(key))
}
