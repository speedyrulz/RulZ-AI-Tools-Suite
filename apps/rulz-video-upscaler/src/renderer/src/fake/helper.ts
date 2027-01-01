// A made-up helper for the fake: it looks for a few words in what is written and does real commands in the window, so that the panel can
// be tried in a browser. No model is asked.
import type { Command } from '@shared/commands'
import type { HelperCard, HelperEntry, HelperPlace, HelperServer, HelperState } from '@shared/helper'
import type { Answer, Api } from '@shared/types'

export const HELPER_SCENES = ['helper', 'helper-setup', 'helper-online', 'helper-key', 'helper-talk', 'helper-card', 'helper-running', 'helper-empty'] as const
export type HelperScene = (typeof HELPER_SCENES)[number]

const URLS: Record<HelperServer, string> = { ollama: 'http://127.0.0.1:11434/v1', lmstudio: 'http://127.0.0.1:1234/v1', llmsuite: 'http://127.0.0.1:1234/v1', openrouter: 'https://openrouter.ai/api/v1', other: '' }
const HERE = ['qwen3:8b', 'qwen3:14b', 'gemma4:12b', 'llama3.3:70b']
const ONLINE = ['anthropic', 'google', 'meta', 'mistral', 'qwen'].flatMap((who) => Array.from({ length: 24 }, (_, i) => `${who}/model-${i + 1}`))

const placeOf = (url: string): HelperPlace | null => {
  const host = URL.canParse(url) ? new URL(url).hostname : ''
  return host === '' ? null : /^(localhost|127\.)/.test(host) ? 'pc' : /^(10|192\.168)\./.test(host) ? 'network' : 'online'
}

const OFF: HelperState = { setup: { server: null, url: '', model: '', sharesCard: true, agreed: null }, place: null, hasKey: false, models: null, looking: false, busy: null, talk: [], card: null, problem: null }
const CARD: HelperCard = { id: 1, cmd: 'start', title: 'Start this render?', lines: ['harbor-and-shop.mp4 is made 2K with 2 boxes, in one video.', 'Nothing has to be downloaded.', 'qwen3:8b leaves the memory of the graphics card first.'], yes: 'Start the render', no: 'Not now' }
const TALK: HelperEntry[] = [
  { id: -9, kind: 'person', text: 'Make it 2K and keep the faces like they are' },
  { id: -8, kind: 'step', cmd: 'show', state: 'done', text: 'Looked at the setup of the file.', change: false },
  { id: -7, kind: 'step', cmd: 'set', state: 'done', text: 'Changed: size is 2k.', change: true },
  { id: -6, kind: 'helper', text: 'It is 2K now. "Stay true to the clip" was on already, so the faces stay as they are in the video.' },
  { id: -5, kind: 'person', text: 'Put a box on every face and let it follow' },
  { id: -4, kind: 'step', cmd: 'faces', state: 'done', text: 'Found 1 face on frame 1.', change: false },
  { id: -3, kind: 'step', cmd: 'follow', state: 'refused', text: 'No face was found in the box on frame 1. Move the box onto the face first.', change: false },
  { id: -2, kind: 'step', cmd: 'add-box', state: 'done', text: 'Face (b3) was added in shot 1 on frame 1. The box follows the face from frame 1 to 60.', change: true },
  { id: -1, kind: 'helper', text: 'There is one face in the first shot. It has a box that goes with it.\n\nThe other shots have no faces.' }
]

export function helperAt(scene: string): HelperState {
  if (!scene.startsWith('helper') || scene === 'helper-setup') return OFF
  const online = scene === 'helper-online' || scene === 'helper-key'
  const server = online ? 'openrouter' : 'ollama'
  const url = URLS[server]
  const ready: HelperState = { ...OFF, setup: { server, url, model: online ? '' : 'qwen3:8b', sharesCard: !online, agreed: scene === 'helper-key' ? new URL(url).origin : null }, place: placeOf(url), models: scene === 'helper-key' ? ONLINE : null }
  if (scene === 'helper-talk') return { ...ready, talk: TALK }
  if (scene === 'helper-card') return { ...ready, talk: [...TALK, { id: 1, kind: 'person', text: 'Start it' }], busy: 'asking', card: CARD }
  if (scene === 'helper-running') return { ...ready, talk: TALK, problem: { text: 'A render is running on the graphics card that the model needs too. You can go on when it is done.', fix: null } }
  return ready
}

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

interface World {
  now(): HelperState
  push(patch: Partial<HelperState>): void
  command(cmd: Command['cmd'], args?: Command['args']): Promise<Answer<unknown>>
  render(): void
}

type Calls = Pick<Api, 'helperSetup' | 'helperKey' | 'helperAgree' | 'helperModels' | 'helperSend' | 'helperStop' | 'helperAnswer' | 'helperNew'>

export function makeHelper({ now, push, command, render }: World): Calls {
  const ok: Answer = { ok: true, value: null }
  const no = (message: string): Answer => ({ ok: false, message })
  let ids = 100
  /** Goes up with Stop and New talk: what still works for an older one stops. */
  let turn = 0
  let answered: ((yes: boolean) => void) | null = null

  const add = (entry: HelperEntry): void => push({ talk: [...now().talk, entry] })
  const patch = (id: number, more: object): void => push({ talk: now().talk.map((e) => (e.id === id ? ({ ...e, ...more } as HelperEntry) : e)) })

  const say = async (mine: number, text: string): Promise<void> => {
    if (mine !== turn) return
    push({ busy: 'thinking' })
    await wait(600)
    const id = ++ids
    for (let to = 4; to < text.length + 4 && mine === turn; to += 4) {
      if (to === 4) add({ id, kind: 'helper', text: text.slice(0, to) })
      else patch(id, { text: text.slice(0, to) })
      await wait(20)
    }
  }
  const act = async (mine: number, cmd: Command['cmd'], args: Command['args'] = {}, read?: string): Promise<boolean> => {
    if (mine !== turn) return false
    const id = ++ids
    push({ busy: 'working' })
    add({ id, kind: 'step', cmd, state: 'running', text: read ?? 'Changing the setup', change: false })
    await wait(300)
    if (mine !== turn) return false
    const a = read ? ok : await command(cmd, args)
    const said = (a.ok && (a.value as { said?: string } | null)?.said) || read || 'Looked at the setup of the file.'
    patch(id, { state: a.ok ? 'done' : 'refused', text: a.ok ? said : a.message, change: a.ok && !read && !said.startsWith('Nothing changed') })
    return a.ok
  }

  const answer = async (mine: number, text: string): Promise<void> => {
    push({ busy: 'thinking' })
    await wait(700)
    if (/start|render/i.test(text)) {
      if (mine !== turn) return
      const id = ++ids
      add({ id, kind: 'step', cmd: 'start', state: 'running', text: 'Start the render', change: false })
      push({ busy: 'asking', card: { ...CARD, id } })
      const yes = await new Promise<boolean>((resolve) => (answered = resolve))
      patch(id, yes ? { state: 'done', text: 'The render was started.' } : { state: 'declined', text: 'The render was not started.' })
      if (yes) return render()
      return say(mine, 'Fine, nothing was started. Tell me when you want to go on.')
    }
    if (/undo|back/i.test(text)) {
      await act(mine, 'undo')
      return say(mine, 'That is how it was before.')
    }
    if (/2k/i.test(text)) {
      await act(mine, 'set', { size: '2k', faithful: true })
      return say(mine, 'It is 2K now, and it stays true to the clip, so the faces stay as they are.')
    }
    if (/box|face/i.test(text)) {
      await act(mine, 'faces', {}, 'Found 1 face on this frame.')
      await act(mine, 'add-box', { x: 30, y: 45, width: 25, name: 'Face', ...(/follow/i.test(text) && { follow: true }) })
      return say(mine, 'The face has a box now.')
    }
    await act(mine, 'show')
    return say(mine, 'This is a made-up helper without a model. It knows a few words: 2K, face, undo and start. <b>No HTML</b> and no links: https://example.com')
  }

  return {
    helperSetup: async ({ server, url, model, sharesCard }) => {
      const { setup } = now()
      const next = url ?? (server && server !== setup.server ? URLS[server] : setup.url)
      const place = placeOf(next)
      if (url !== undefined && place === null) return no('This is not an address. It starts with http:// or https://.')
      if (place === 'online' && !next.startsWith('https:')) return no('An online server needs an address that starts with https://.')
      const other = next !== setup.url
      push({
        setup: { server: server ?? setup.server, url: next, model: model ?? (other ? '' : setup.model), sharesCard: sharesCard ?? (other ? place === 'pc' : setup.sharesCard), agreed: setup.agreed },
        place, ...(other && { hasKey: false, models: null, problem: null })
      })
      return ok
    },
    helperKey: async (key) => (push({ hasKey: key !== null }), ok),
    helperAgree: async (origin) => (push({ setup: { ...now().setup, agreed: origin } }), ok),
    helperModels: async () => {
      push({ looking: true })
      await wait(800)
      push({ looking: false, models: now().place === 'online' ? ONLINE : HERE })
      return ok
    },
    helperSend: async (text) => {
      const mine = ++turn
      add({ id: ++ids, kind: 'person', text })
      void answer(mine, text).finally(() => mine === turn && push({ busy: null, card: null }))
      return ok
    },
    helperStop: async () => {
      turn++
      push({ busy: null, card: null, talk: [...now().talk.map((e) => (e.kind === 'step' && e.state === 'running' ? { ...e, state: 'declined' as const, text: 'Stopped.' } : e)), { id: ++ids, kind: 'note', tone: 'info', text: 'Stopped. What was changed stays.' }] })
      return ok
    },
    helperAnswer: async (card, yes) => {
      if (now().card?.id !== card) return no('This question is not there any more.')
      push({ card: null })
      answered?.(yes)
      return ok
    },
    helperNew: async () => (turn++, push({ talk: [], busy: null, card: null }), ok)
  }
}
