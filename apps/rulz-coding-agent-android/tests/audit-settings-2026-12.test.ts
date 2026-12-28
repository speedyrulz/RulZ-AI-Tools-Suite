// Model settings, the RE sheet and the reload bar, run as the real components without a browser: a small stand-in
// for React's renderer calls them, keeps their hooks and lists the elements they draw.
import * as React from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.hoisted(() => {
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener() {} }) }
})
// The sheet needs a real page; here it is just its content.
// Only its button: the sheet above draws no footer.
vi.mock('../src/components/FolderPicker', () => ({
  FolderPicker: (p: any) => (p.open ? { type: 'button', props: { onClick: () => p.onPick('D:\\game'), children: p.action }, key: null } : null)
}))
vi.mock('../src/components/ui', async (orig) => ({
  ...((await orig()) as object),
  Sheet: (p: any) => (p.open ? p.children : null),
  Switch: () => null
}))
import { CodingSheet } from '../src/components/CodingSheet'
import { ModelSettings } from '../src/components/ModelSettings'
import { ReloadBar } from '../src/components/ReloadBar'
import { ReSheet } from '../src/components/ReSheet'
import { samplingNumber } from '../src/lib/modeLogic'
import { link } from '../src/lib/remote'
import { useApp } from '../src/stores/app'
import { useLink } from '../src/stores/link'
import { useModes } from '../src/stores/modes'
import { useWorkspace } from '../src/stores/workspace'

// ---------- The renderer ----------

interface Fiber {
  slots: any[]
  effects: (() => void)[]
}
interface Drawn {
  type: string
  props: any
  text: string
}
const internals = (React as any).__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE
const sameDeps = (a?: any[], b?: any[]): boolean => !!a && !!b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]))

function mount(first: any) {
  let element = first
  const fibers = new Map<string, Fiber>()
  let drawn: Drawn[] = []
  let seen = new Set<string>()
  let dirty = false

  const call = (path: string, fn: () => any): any => {
    seen.add(path)
    if (!fibers.has(path)) fibers.set(path, { slots: [], effects: [] })
    const f = fibers.get(path)!
    let n = 0
    const slot = (init: () => any): any => (n++ in f.slots ? f.slots[n - 1] : (f.slots[n - 1] = init()))
    const memo = (make: () => any, deps: any[]): any => {
      const s = slot(() => ({}))
      if (!sameDeps(s.deps, deps)) Object.assign(s, { deps, value: make() })
      return s.value
    }
    const effect = (run: () => any, deps?: any[]): void => {
      const s = slot(() => ({}))
      if (sameDeps(s.deps, deps)) return
      s.deps = deps
      f.effects.push(() => {
        s.stop?.()
        s.stop = run()
      })
    }
    const before = internals.H
    internals.H = {
      useState: (init: any) => {
        const s = slot(() => ({ value: typeof init === 'function' ? init() : init }))
        s.set ??= (v: any) => {
          const next = typeof v === 'function' ? v(s.value) : v
          if (!Object.is(next, s.value)) dirty = true
          s.value = next
        }
        return [s.value, s.set]
      },
      useRef: (v: any) => slot(() => ({ current: v })),
      useMemo: memo,
      useCallback: (fn: any, deps: any[]) => memo(() => fn, deps),
      useEffect: effect,
      useLayoutEffect: effect,
      useSyncExternalStore: (_subscribe: any, get: () => any) => get(),
      useContext: (c: any) => c._currentValue,
      useDebugValue: () => undefined
    }
    try {
      return fn()
    } finally {
      internals.H = before
    }
  }
  const draw = (node: any, path: string): string => {
    if (node === null || node === undefined || typeof node === 'boolean') return ''
    if (typeof node === 'string' || typeof node === 'number') return String(node)
    if (Array.isArray(node)) return node.map((c, i) => draw(c, `${path}/${c?.key ?? i}`)).join('')
    const { type, props, key } = node
    const here = `${path}:${key ?? ''}`
    if (type === React.Fragment) return draw(props.children, here)
    if (typeof type === 'string') {
      const d: Drawn = { type, props, text: '' }
      drawn.push(d)
      d.text = draw(props.children, here)
      return d.text
    }
    const name = `${here}<${type.name ?? type.displayName ?? 'ref'}>`
    return draw(call(name, () => (type.render ? type.render(props, null) : type(props))), name)
  }
  /** Draws until nothing changes any more, with the answers of the computer let in. */
  const settle = async (): Promise<void> => {
    for (let i = 0; i < 8; i++) {
      do {
        dirty = false
        drawn = []
        seen = new Set()
        draw(element, '')
        for (const [path, f] of fibers) {
          if (seen.has(path)) continue
          f.slots.forEach((s) => s?.stop?.())
          fibers.delete(path)
        }
        for (const f of fibers.values()) f.effects.splice(0).forEach((run) => run())
      } while (dirty)
      await new Promise((r) => setTimeout(r, 0))
    }
  }
  const find = (type: string, match: (d: Drawn) => boolean): Drawn => {
    const d = drawn.find((x) => x.type === type && match(x))
    if (!d) throw new Error(`No such ${type} on screen`)
    return d
  }
  const el = (value: string, badInput = false) => {
    const e = { value, validity: { badInput } }
    return { target: e, currentTarget: e }
  }
  const labelled = (label: string): Drawn => find('input', (d) => d.props['aria-label'] === label)
  return {
    settle,
    text: (): string => drawn.filter((d) => d.type === 'p' || d.type === 'div' || d.type === 'span').map((d) => d.text).join('\n'),
    button: (name: RegExp): Drawn => find('button', (d) => name.test(d.text) || name.test(d.props['aria-label'] ?? '')),
    select: (label: string): Drawn => find('select', (d) => d.props['aria-label'] === label),
    input: labelled,
    find,
    kit: (): Drawn => find('input', (d) => /re-training-kit/.test(d.props.placeholder ?? '')),
    has: (type: string, match: (d: Drawn) => boolean): boolean => drawn.some((d) => d.type === type && match(d)),
    /** Types into a box, key by key. */
    type: async (label: string, text: string) => {
      for (let i = 1; i <= text.length; i++) {
        labelled(label).props.onChange(el(text.slice(0, i)))
        await settle()
      }
    },
    /** The box loses focus. `badInput`: the browser reads unfinished text like "1e" as empty. */
    leave: async (label: string, badInput = false) => {
      const d = labelled(label)
      const e = el(String(d.props.value), badInput)
      d.props.onBlur(e)
      await settle()
      return e.target
    },
    el,
    show: async (next: any) => {
      element = next
      await settle()
    }
  }
}

// ---------- The computer ----------

let calls: [string, ...any[]][] = []
let answers: Record<string, (...a: any[]) => any> = {}
const sent = (channel: string): any[][] => calls.filter((c) => c[0] === channel).map((c) => c.slice(1))
const linkTo = (kind: string): void => useLink.setState({ state: { kind } as any })
const copy = <T,>(v: T): T => (v === undefined ? v : JSON.parse(JSON.stringify(v)))

const M1 = { temperature: 0.3, topK: 20, thinkingBudget: 4000 }
let saved: any
const CONFIG = { contextLength: null, gpuLayers: 'auto', flashAttention: 'auto', cacheTypeK: 'f16', cacheTypeV: 'f16', useDraft: false }
let config: any
const loadInfo = () => ({ config, custom: false, state: 'ready', gpus: [], maxContext: 262144 })
let practice: { kitDir: string; tasks: any[] }
const task = (id: string, family: string, solved = 0) => ({ id, family, tier: 'easy', prompt: '', binary: '', attempts: solved, solved })

beforeEach(() => {
  calls = []
  saved = { model: 'm1', modelSampling: { m1: { ...M1 } } }
  config = { ...CONFIG }
  practice = { kitDir: 'D:\\kit', tasks: [task('c1', 'crypto'), task('s1', 'strings')] }
  answers = {
    'settings:get': () => saved,
    'settings:update': (patch) => (saved = { ...saved, ...patch }),
    'models:loadSettings': loadInfo,
    'models:setLoadSettings': (_m, patch) => {
      config = { ...config, ...patch }
      return loadInfo()
    },
    'models:previewLoadSettings': loadInfo,
    'models:modes': () => null,
    'batch:state': () => ({ runs: [], activeId: null }),
    're:overview': () => ({ goals: [], clonePieces: [], cloneLanguages: [''], sessions: [], recording: true, practice })
  }
  ;(link as any).invoke = async (channel: string, ...a: any[]) => {
    calls.push([channel, ...copy(a)])
    if (!answers[channel]) throw new Error(`Unknown request: ${channel}`)
    return copy(await answers[channel](...copy(a)))
  }
  linkTo('connected')
  useLink.setState({ currentId: 'pc' })
  useModes.setState({ computer: null, older: false, byModel: {}, kept: {}, wanted: '' })
  useWorkspace.setState({ project: { path: 'C:\\p', name: 'p' } as any, running: false })
  useApp.setState({
    settings: copy(saved),
    connection: { status: 'connected', url: '', models: [{ id: 'm1', loaded: true }, { id: 'm2', loaded: true }] as any }
  })
})

const settingsPage = async (model = 'm1') => {
  const page = mount(React.createElement(ModelSettings, { model }))
  await page.settle()
  return page
}

// ---------- Sampling ----------

describe('36 a sampling change is built from what the computer has saved now', () => {
  it('keeps what was changed on the computer since the phone connected', async () => {
    const page = await settingsPage()
    saved = { ...saved, modelSampling: { m1: { ...M1, maxOutputTokens: 8192 }, m2: { temperature: 0.1 } } }
    await page.type('Top P', '0.9')
    await page.leave('Top P')
    expect(saved.modelSampling).toEqual({ m1: { ...M1, maxOutputTokens: 8192, topP: 0.9 }, m2: { temperature: 0.1 } })
  })
  it('the reset button only resets this model', async () => {
    const page = await settingsPage()
    saved = { ...saved, modelSampling: { m1: M1, m2: { temperature: 0.1 } } }
    page.button(/Back to recommended/).props.onClick()
    await page.settle()
    expect(saved.modelSampling).toEqual({ m2: { temperature: 0.1 } })
  })
  it('two quick changes are both kept', async () => {
    const page = await settingsPage()
    const thinking = page.select('Think before answering')
    thinking.props.onChange({ target: { value: 'on' } })
    page.select('Reasoning effort').props.onChange({ target: { value: 'high' } })
    await page.settle()
    expect(saved.modelSampling.m1).toEqual({ ...M1, thinking: 'on', reasoningEffort: 'high' })
  })
  it('a failed read saves nothing and does not block the next change', async () => {
    const page = await settingsPage()
    const read = answers['settings:get']
    answers['settings:get'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    await page.type('Top P', '0.9')
    await page.leave('Top P')
    expect(sent('settings:update')).toEqual([])
    answers['settings:get'] = read
    await page.type('Top P', '0.8')
    await page.leave('Top P')
    expect(saved.modelSampling.m1).toEqual({ ...M1, topP: 0.8 })
  })
  it('drops a change when another computer is chosen while it is read', async () => {
    const page = await settingsPage()
    answers['settings:get'] = () => {
      useLink.setState({ currentId: 'other' })
      return saved
    }
    await page.type('Top P', '0.9')
    await page.leave('Top P')
    expect(sent('settings:get')).toHaveLength(1)
    expect(sent('settings:update')).toEqual([])
  })
})

describe('38, 39 a number the computer would drop never replaces the saved one', () => {
  it('samplingNumber rounds first, then checks the range', () => {
    expect(samplingNumber(null, 0, 10, true)).toBeNull()
    expect(samplingNumber(10.4, 0, 10, true)).toBe(10)
    expect(samplingNumber(10.6, 0, 10, true)).toBeUndefined()
    expect(samplingNumber(-1, 0, 10, true)).toBeUndefined()
    expect(samplingNumber(0.35, 0, 2, false)).toBe(0.35)
  })
  const typed = async (label: string, text: string) => {
    const page = await settingsPage()
    await page.type(label, text)
    await page.leave(label)
    return saved.modelSampling.m1
  }
  it('38 a thinking budget over the limit is turned down', async () => {
    expect(await typed('Thinking budget', '200000')).toEqual(M1)
    expect((await typed('Thinking budget', '131072')).thinkingBudget).toBe(131072)
  })
  it('39 fractions are rounded for Top K and Longest answer only', async () => {
    expect((await typed('Top K', '40.4')).topK).toBe(40)
    expect((await typed('Longest answer', '4096.4')).maxOutputTokens).toBe(4096)
    expect((await typed('Creativity (temperature)', '0.75')).temperature).toBe(0.75)
  })
})

describe('40 unfinished number text is ignored', () => {
  it('keeps the saved value and wipes the text', async () => {
    const page = await settingsPage()
    page.input('Creativity (temperature)').props.onChange(page.el(''))
    await page.settle()
    await page.leave('Creativity (temperature)', true)
    expect(sent('settings:update')).toEqual([])
    expect(page.input('Creativity (temperature)').props.value).toBe(0.3)
    const el = page.el('junk', true)
    page.input('Top P').props.onBlur(el) // an empty box: React saw no change at all
    expect(el.target.value).toBe('')
  })
  it('an emptied box still clears the value', async () => {
    const page = await settingsPage()
    page.input('Creativity (temperature)').props.onChange(page.el(''))
    await page.settle()
    await page.leave('Creativity (temperature)')
    expect(saved.modelSampling.m1).toEqual({ topK: 20, thinkingBudget: 4000 })
  })
})

// ---------- Load settings ----------

const saveButton = (page: ReturnType<typeof mount>): Drawn => page.button(/^Sav/)

describe('44 the load settings are locked while they are saved', () => {
  it('locks during the save and unlocks after it, also after a failed one', async () => {
    let finish!: (ok: boolean) => void
    answers['models:setLoadSettings'] = () => new Promise((res, rej) => (finish = (ok) => (ok ? res(loadInfo()) : rej(new Error('no')))))
    const page = await settingsPage()
    const locked = (): boolean => page.has('fieldset', (d) => !!d.props.disabled)
    for (const ok of [true, false]) {
      page.select('Flash attention').props.onChange({ target: { value: 'on' } })
      await page.settle()
      expect(locked()).toBe(false)
      saveButton(page).props.onClick()
      await page.settle()
      expect(locked()).toBe(true)
      finish(ok)
      await page.settle()
      expect(locked()).toBe(false)
    }
  })
  it('another model opened during a slow save is not locked, and the old answer does not unlock its own save', async () => {
    const finish: (() => void)[] = []
    answers['models:setLoadSettings'] = () => new Promise((res) => finish.push(() => res(loadInfo())))
    const page = await settingsPage()
    const locked = (): boolean => page.has('fieldset', (d) => !!d.props.disabled)
    const change = async (): Promise<void> => {
      page.select('Flash attention').props.onChange({ target: { value: 'on' } })
      await page.settle()
      saveButton(page).props.onClick()
      await page.settle()
    }
    await change()
    await page.show(React.createElement(ModelSettings, { model: 'm2' }))
    expect(locked()).toBe(false)
    await change()
    finish[0]()
    await page.settle()
    expect(locked()).toBe(true)
    finish[1]()
    await page.settle()
    expect(locked()).toBe(false)
  })
})

describe('45 Save is ready while a number is typed', () => {
  it('saves the typed number with the first tap', async () => {
    const page = await settingsPage()
    expect(saveButton(page).props.disabled).toBe(true)
    await page.type('Context length', '65536')
    expect(saveButton(page).props.disabled).toBe(false)
    await page.leave('Context length')
    saveButton(page).props.onClick()
    await page.settle()
    expect(sent('models:setLoadSettings').map((a) => a.slice(0, 2))).toEqual([['m1', { contextLength: 65536 }]])
  })
  it('an emptied box counts too', async () => {
    config = { ...CONFIG, contextLength: 32768 }
    const page = await settingsPage()
    page.input('Context length').props.onChange(page.el(''))
    await page.settle()
    expect(saveButton(page).props.disabled).toBe(false)
    await page.leave('Context length')
    saveButton(page).props.onClick()
    await page.settle()
    expect(sent('models:setLoadSettings').map((a) => a.slice(0, 2))).toEqual([['m1', { contextLength: null }]])
  })
  it.each(['6553600', '8192.5'])('%s is turned down and leaves the value from before, not its first digits', async (text) => {
    config = { ...CONFIG, contextLength: 32768 }
    const page = await settingsPage()
    await page.type('Context length', text)
    expect(page.input('Context length').props.value).toBe(text)
    await page.leave('Context length')
    expect(page.input('Context length').props.value).toBe(32768)
    expect(saveButton(page).props.disabled).toBe(true)
  })
  it('a sampling box still sends nothing while typing', async () => {
    const page = await settingsPage()
    await page.type('Top K', '40')
    expect(sent('settings:update')).toEqual([])
  })
})

// ---------- RE sheet ----------

const reSheet = async () => {
  const page = mount(React.createElement(ReSheet, { open: true, onOpenChange: () => undefined, initialTab: 'practice' }))
  await page.settle()
  return page
}
const relink = async (page: ReturnType<typeof mount>, during: () => void): Promise<void> => {
  linkTo('connecting')
  await page.settle()
  during()
  linkTo('connected')
  await page.settle()
}

describe('41 the RE overview is asked again after a reconnect', () => {
  it('shows the new counts, and keeps the old ones on screen meanwhile', async () => {
    const page = await reSheet()
    expect(page.text()).toContain('0/1 solved')
    await relink(page, () => {
      expect(page.text()).toContain('0/1 solved')
      practice.tasks = [task('c1', 'crypto', 1), task('s1', 'strings', 1)]
    })
    expect(page.text()).toContain('1/1 solved')
    expect(page.text()).not.toContain('0/1 solved')
  })
  it('an error of the lost connection goes away', async () => {
    const page = await reSheet()
    const overview = answers['re:overview']
    answers['re:overview'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    page.button(/^Refresh$/).props.onClick()
    await page.settle()
    expect(page.text()).toContain('Lost the connection to PC.')
    // What is on screen (and typed there) stays under the error.
    expect(page.kit()).toBeTruthy()
    await relink(page, () => (answers['re:overview'] = overview))
    expect(page.text()).not.toContain('Lost the connection to PC.')
    expect(page.kit()).toBeTruthy()
  })
  it('opened without a connection it says so', async () => {
    linkTo('connecting')
    const page = await reSheet()
    expect(page.text()).toContain('Not connected to the computer')
    linkTo('connected')
    await page.settle()
    expect(page.text()).toContain('0/1 solved')
  })
})

describe('42 the kit folder box', () => {
  it('shows the kit in use again after a refusal, and does not ask again', async () => {
    const page = await reSheet()
    answers['re:setKit'] = () => {
      throw new Error('A task is running.')
    }
    page.kit().props.onChange(page.el('D:\\other'))
    await page.settle()
    page.kit().props.onBlur(page.el('D:\\other'))
    await page.settle()
    expect(page.kit().props.value).toBe('D:\\kit')
    page.kit().props.onBlur(page.el('D:\\kit'))
    await page.settle()
    expect(sent('re:setKit')).toEqual([['D:\\other']])
  })
  it('is locked during a batch run', async () => {
    const run = { id: 'r', label: '', status: 'running', createdAt: 1, options: { attempts: 1 }, items: [] }
    answers['batch:state'] = () => ({ runs: [run], activeId: 'r' })
    const page = await reSheet()
    expect(page.kit().props.disabled).toBe(true)
  })
})

describe('43 a family the new kit does not have', () => {
  it('does not hide its tasks', async () => {
    const page = await reSheet()
    page.button(/^crypto/).props.onClick()
    await page.settle()
    expect(page.text()).toContain('only crypto')
    answers['re:setKit'] = (kitDir) => {
      practice = { kitDir, tasks: [task('p1', 'packers'), task('p2', 'packers')] }
    }
    page.kit().props.onChange(page.el('D:\\kit2'))
    await page.settle()
    page.kit().props.onBlur(page.el('D:\\kit2'))
    await page.settle()
    expect(page.text()).not.toContain('only crypto')
    expect(page.button(/Start next task/).props.disabled).toBe(false)
  })
})

// ---------- Reload bar ----------

describe('46 a reload error', () => {
  const modes = (id: string) => {
    const one = { matches: false, ownLoad: false }
    return { id, state: 'ready', instance: `i-${id}`, apiOverride: null, modes: { coding: one, re: one } }
  }
  it('stays with its model, and does not show for another model or computer', async () => {
    answers['models:modes'] = modes
    answers['models:reloadMode'] = () => {
      throw new Error('m1 is too big')
    }
    const page = mount(React.createElement(ReloadBar, { mode: 'coding' }))
    const fail = async (): Promise<void> => {
      page.button(/^\s*Reload/).props.onClick()
      await page.settle()
      expect(page.text()).toContain('m1 is too big')
    }
    await page.settle()
    await fail()
    useApp.setState({ settings: { ...saved, model: 'm2' } })
    await page.settle()
    expect(page.button(/^\s*Reload/)).toBeTruthy()
    expect(page.text()).not.toContain('m1 is too big')
    useApp.setState({ settings: { ...saved, model: 'm1' } })
    await page.settle()
    await fail()
    useLink.setState({ currentId: 'other' })
    await page.settle()
    expect(page.button(/^\s*Reload/)).toBeTruthy()
    expect(page.text()).not.toContain('m1 is too big')
  })
})

// ---------- 0.24.6 ----------

describe('the thinking budget message', () => {
  it('a box left without typing never writes an old text over a newer one, and an edit is saved', async () => {
    saved.modelSampling.m1.thinkingBudgetMessage = 'old'
    useApp.setState({ settings: copy(saved) })
    const page = await settingsPage()
    // Changed on the computer, then read again by the phone.
    saved.modelSampling.m1.thinkingBudgetMessage = 'new'
    useApp.setState({ settings: copy(saved) })
    await page.show(React.createElement(ModelSettings, { model: 'm1' }))
    const box = page.input('Budget message')
    expect(box.props.defaultValue).toBe('new')
    box.props.onBlur(page.el('new'))
    await page.settle()
    expect(sent('settings:update')).toEqual([])
    page.input('Budget message').props.onBlur(page.el(' mine '))
    await page.settle()
    expect(saved.modelSampling.m1.thinkingBudgetMessage).toBe('mine')
  })
})

describe('load settings that could not be read', () => {
  it('are asked for again when the connection is back, but never over edits', async () => {
    const good = answers['models:loadSettings']
    answers['models:loadSettings'] = () => {
      throw new Error('Not connected to PC.')
    }
    linkTo('connecting')
    const page = await settingsPage()
    expect(page.text()).toContain('Not connected to PC.')
    answers['models:loadSettings'] = good
    linkTo('connected')
    await page.show(React.createElement(ModelSettings, { model: 'm1' }))
    expect(page.text()).not.toContain('Not connected to PC.')
    await page.type('Context length', '8192')
    const asked = sent('models:loadSettings').length
    linkTo('connecting')
    await page.show(React.createElement(ModelSettings, { model: 'm1' }))
    linkTo('connected')
    await page.show(React.createElement(ModelSettings, { model: 'm1' }))
    expect(sent('models:loadSettings')).toHaveLength(asked)
    expect(page.input('Context length').props.value).toBe('8192')
  })
})

describe('the reverse engineering sheet', () => {
  it('keeps what was typed on Start while another tab is looked at', async () => {
    const page = mount(React.createElement(ReSheet, { open: true, onOpenChange: () => undefined } as any))
    await page.settle()
    const target = (d: Drawn): boolean => d.props.value === 'D:\\app.exe'
    const boxes = (): boolean => page.has('input', target)
    page.find('input', (d) => d.props.value === '' && !!d.props.onChange).props.onChange(page.el('D:\\app.exe'))
    await page.settle()
    expect(boxes()).toBe(true)
    page.button(/^Done/).props.onClick()
    await page.settle()
    expect(page.has('div', (d) => d.props.hidden === true)).toBe(true)
    page.button(/^Start$/).props.onClick()
    await page.settle()
    expect(boxes()).toBe(true)
  })
  it('closes the folder picker once a folder is chosen', async () => {
    const page = mount(React.createElement(ReSheet, { open: true, onOpenChange: () => undefined } as any))
    await page.settle()
    page.button(/^Browse folders$/).props.onClick()
    await page.settle()
    page.button(/^Use this folder$/).props.onClick()
    await page.settle()
    expect(page.has('input', (d) => d.props.value === 'D:\\game')).toBe(true)
    expect(page.has('button', (d) => d.text === 'Use this folder')).toBe(false)
  })
})

describe('the coding practice sheet', () => {
  it('does not put an older state back when the kit answers late', async () => {
    const run = { id: 'r', createdAt: 1, status: 'running', selection: { kind: 'all' }, attempts: 1, minutesPerTask: 15, identity: { model: 'M', fingerprint: 'f', settings: '', contextSize: 1, kitVersion: '1', appVersion: '1' }, items: [{ taskId: 'x', family: 'build', tier: 1, attempt: 1, status: 'pending' }] }
    let kit: (v: any) => void = () => undefined
    answers['coding:state'] = () => ({ runs: [run], activeId: 'r', kitVersion: '1', notice: null })
    answers['coding:kit'] = () => new Promise((r) => (kit = r))
    const page = mount(React.createElement(CodingSheet, { open: true, onOpenChange: () => undefined }))
    await page.settle()
    // The run ends while the computer still reads the kit.
    const listeners = (link as any).listeners.get('coding:changed') as Set<(s: any) => void>
    for (const l of listeners) l({ runs: [{ ...run, status: 'done' }], activeId: null, kitVersion: '1', notice: null })
    await page.settle()
    kit({ v: 1, version: '1', tasks: [] })
    await page.settle()
    expect(page.text()).toContain('Scoreboard')
    expect(page.text()).not.toContain('Coding practice is running')
  })
})
