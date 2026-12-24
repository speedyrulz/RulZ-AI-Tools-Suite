import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelOutline, NovelProjectState, NovelScene } from '../src/shared/novel'
import { applyOutlineOps } from '../src/shared/novelOutline'
import { NotSentError, RemoteError } from '../src/lib/remote'
import { moveProblem, moveToChapterOps } from '../src/lib/outlineOps'

// Moving a scene to another chapter (docs/PLAN-ten-features.md, F10).

const h = vi.hoisted(() => ({
  connected: true,
  calls: [] as { channel: string; args: unknown[] }[],
  answer: (async () => undefined) as (channel: string, args: unknown[]) => Promise<unknown>
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/stores/link', async () => {
  const { create } = await import('zustand')
  return { useLink: create(() => ({ computers: [], currentId: 'pc1' })), currentComputer: () => ({ id: 'pc1' }), linkedComputerId: () => 'pc1' }
})
vi.mock('../src/lib/remote', async (original) => {
  const real = await original<typeof import('../src/lib/remote')>()
  return {
    ...real,
    link: {
      get connected() {
        return h.connected
      },
      computerId: 'pc1',
      state: { kind: 'connected' },
      invoke: (channel: string, ...args: unknown[]) => {
        h.calls.push({ channel, args })
        return h.answer(channel, args)
      },
      on: () => () => undefined,
      onState: () => () => undefined
    }
  }
})

const { useProject } = await import('../src/stores/project')
const { moveToChapter } = await import('../src/components/MoveSceneSheet')

const scene = (id: string): NovelScene => ({ id, title: id, file: `${id}.md`, beats: '', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null })
const chapter = (id: string, ...scenes: string[]) => ({ id, title: `Title ${id}`, act: '', summary: '', summaryOf: '', scenes: scenes.map(scene) })
const outline = (): NovelOutline => ({ format: 1, chapters: [chapter('c1', 's1', 's2'), chapter('c2', 's3'), chapter('c3', 's4', 's5')] })
const state = (o = outline()): NovelProjectState => ({ folder: 'F', project: { id: 'p1', title: 'Ferry' }, outline: o }) as unknown as NovelProjectState
const order = (o: NovelOutline): string[][] => o.chapters.map((c) => c.scenes.map((s) => s.id))
const project = { folder: 'F', id: 'p1' }
const move = (confirmed = false, wanted: () => boolean = () => true) => moveToChapter(project, 's1', 'c3', confirmed, wanted)
const patches = () => h.calls.filter((c) => c.channel === 'novel:outlinePatch')

/** A computer that applies the patch with the desktop's own outline code to what it holds. */
let held: NovelOutline
let story: unknown
const computer = async (channel: string, args: unknown[]): Promise<unknown> => {
  if (channel === 'guided:get') return { story, damaged: null, docs: [] }
  if (channel === 'novel:outlinePatch') {
    held = applyOutlineOps(held, args[1] as never, []).outline
    return state(held)
  }
  if (channel === 'novel:openProject') return state(held)
  return undefined
}

beforeEach(() => {
  h.connected = true
  h.calls = []
  h.answer = computer
  held = outline()
  story = null
  useProject.setState({ state: state(), fromCopy: false })
})

describe('the move operation', () => {
  it('goes to the end of the chosen chapter, also one that grew on the computer meanwhile', () => {
    const ops = moveToChapterOps(outline(), 's1', 'c3')!
    expect(order(applyOutlineOps(outline(), ops, []).outline)).toEqual([['s2'], ['s3'], ['s4', 's5', 's1']])
    const grown = outline()
    grown.chapters[2].scenes.push(scene('s6'), scene('s7'))
    expect(order(applyOutlineOps(grown, ops, []).outline)[2]).toEqual(['s4', 's5', 's6', 's7', 's1'])
  })

  it('is refused for the last scene of a chapter, for a single chapter and for what is gone', () => {
    expect(moveProblem(outline(), 's3')).toMatch(/at least one scene/)
    expect(moveProblem({ format: 1, chapters: [chapter('c1', 's1', 's2')] }, 's1')).toMatch(/no other chapter/)
    expect(moveProblem(outline(), 's1')).toBeNull()
    expect(moveToChapterOps(outline(), 's3', 'c1')).toBeNull()
    expect(moveToChapterOps(outline(), 's1', 'c1')).toBeNull()
    expect(moveToChapterOps(outline(), 's1', 'gone')).toBeNull()
    expect(moveToChapterOps(outline(), 'gone', 'c2')).toBeNull()
  })
})

describe('moving from the sheet', () => {
  it('moves at once in a project that is not a Guided story, and shows what the computer answered', async () => {
    expect(await move()).toEqual({ kind: 'moved', to: 'Title c3' })
    expect(order(useProject.getState().state!.outline)[2]).toEqual(['s4', 's5', 's1'])
  })

  it('asks first in a Guided story, and moves once confirmed', async () => {
    story = { rev: 1 }
    expect(await move()).toEqual({ kind: 'ask' })
    expect(patches()).toHaveLength(0)
    expect(await move(true)).toMatchObject({ kind: 'moved' })
    expect(patches()).toHaveLength(1)
  })

  it('takes a computer without Guided writing as not guided', async () => {
    h.answer = async (c, a) => (c === 'guided:get' ? Promise.reject(new RemoteError('That is not available from the phone.')) : computer(c, a))
    expect(await move()).toMatchObject({ kind: 'moved' })
  })

  it('uses the outline as it is at the tap', async () => {
    useProject.setState({ state: state({ format: 1, chapters: [chapter('c1', 's1'), chapter('c3', 's4')] }) })
    expect(await move()).toMatchObject({ kind: 'not', message: expect.stringMatching(/at least one scene/) })
    expect(h.calls).toHaveLength(0)
  })

  it('says so when the computer refuses, and reads its outline again', async () => {
    held = { format: 1, chapters: [chapter('c1', 's1'), chapter('c3', 's4')] }
    h.answer = async (c, a) => (c === 'novel:outlinePatch' ? Promise.reject(new RemoteError('A chapter needs at least one scene.')) : computer(c, a))
    expect(await move()).toEqual({ kind: 'not', message: 'Your computer didn’t move it: A chapter needs at least one scene.' })
    await vi.waitFor(() => expect(order(useProject.getState().state!.outline)).toEqual([['s1'], ['s4']]))
  })

  it('says nothing was moved when the request never left the phone', async () => {
    h.answer = async (c, a) => (c === 'novel:outlinePatch' ? Promise.reject(new NotSentError('Not connected.')) : computer(c, a))
    expect(await move()).toMatchObject({ kind: 'not', message: expect.stringMatching(/^Nothing was moved/) })
    expect(order(useProject.getState().state!.outline)).toEqual(order(outline()))
  })

  it('does not claim either way when the answer was lost, and reads the outline again', async () => {
    h.answer = async (c, a) => {
      if (c !== 'novel:outlinePatch') return computer(c, a)
      await computer(c, a)
      throw new Error('Your computer took too long to answer.')
    }
    expect(await move()).toMatchObject({ kind: 'not', message: expect.stringMatching(/may or may not/) })
    await vi.waitFor(() => expect(order(useProject.getState().state!.outline)[2]).toEqual(['s4', 's5', 's1']))
  })

  it('moves nothing when the check for a Guided story fails', async () => {
    h.answer = async (c, a) => (c === 'guided:get' ? Promise.reject(new Error('Your computer took too long to answer.')) : computer(c, a))
    expect(await move()).toMatchObject({ kind: 'not', message: expect.stringMatching(/^Nothing was moved/) })
    expect(patches()).toHaveLength(0)
  })

  it('moves nothing after Cancel, in another project or in a project from the copy', async () => {
    expect(await move(false, () => false)).toBeNull()
    useProject.setState({ state: { ...state(), project: { id: 'p2' } } as never })
    expect(await move()).toMatchObject({ kind: 'not' })
    useProject.setState({ state: state(), fromCopy: true })
    expect(await move()).toMatchObject({ kind: 'not' })
    expect(patches()).toHaveLength(0)
  })
})
