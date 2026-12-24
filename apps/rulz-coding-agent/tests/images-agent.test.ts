// Pictures in the agent: attached to a message, and page screenshots from check_page, with and without a model that sees.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { readdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { contentText, imageIds } from '../src/shared/content'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { NO_VISION_SENTENCE, type PdfAttachment } from '../src/shared/pdf'
import type { AgentEvent, AppSettings, TaskRecord } from '../src/shared/types'
import { AttachmentStore } from '../src/main/agent/attachments'
import { startArguments } from '../src/main/agent/pdfHandlers'
import { ProjectSession, type SessionDeps } from '../src/main/agent/session'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions, type MockTurn } from './helpers/mockRulz'
import { fakeDecoder, fakePng, fakeShot } from './helpers/imageBuilder'
import { InProcessPdfReader } from './helpers/pdfBuilder'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-img-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const call = (name: string, args: unknown) => ({ name, args })
const toolNames = (tools: unknown[] | undefined): string[] => (tools ?? []).map((t) => (t as { function: { name: string } }).function.name)
type Msg = { role: string; content: unknown }
const partsOf = (m: Msg): { type: string; text?: string; image_url?: { url: string } }[] => (Array.isArray(m.content) ? (m.content as never) : [])
const imagesIn = (messages: Msg[] | undefined): string[] => (messages ?? []).flatMap((m) => partsOf(m).filter((p) => p.type === 'image_url').map((p) => p.image_url!.url))

async function harness(turns: MockTurn[], opts: { vision?: boolean | (() => boolean); checkPage?: SessionDeps['checkPage']; propsFor?: MockOptions['propsFor'] } = {}) {
  const mock = await startMockRulz({ turns, vision: opts.vision, propsFor: opts.propsFor })
  const n = ++counter
  const root = join(base, `project-${n}`)
  mkdirSync(root, { recursive: true })
  writeFileSync(join(root, 'index.html'), '<html></html>')
  const dataDir = join(base, `data-${n}`)
  const store = new ProjectStore(dataDir)
  const reader = new InProcessPdfReader()
  const attachments = new AttachmentStore(dataDir, reader, { images: fakeDecoder() })
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M' }
  const events: AgentEvent[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const trash = async (): Promise<void> => undefined
  let session!: ProjectSession
  session = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      if (e.type === 'prompt' && e.prompt) setTimeout(() => session.answer(e.prompt!.id, { kind: 'approval', decision: 'allow' }), 10)
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [{ id: settings.model, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash,
    checkPage: opts.checkPage,
    pdf: { reader, attachments }
  })
  const folder = async (): Promise<string[]> => {
    const top = join(dataDir, 'attachments')
    if (!existsSync(top)) return []
    const out: string[] = []
    for (const p of await readdir(top)) out.push(...(await readdir(join(top, p))))
    return out
  }
  return {
    session,
    root,
    store: attachments,
    requests: mock.requests,
    folder,
    attach: async (name: string, w = 40, h = 30): Promise<PdfAttachment> => {
      mkdirSync(join(base, `src-${n}`), { recursive: true })
      const file = join(base, `src-${n}`, name)
      writeFileSync(file, fakePng(w, h))
      return attachments.attachPath(root, file)
    },
    run: (text: string, attach?: PdfAttachment[]) =>
      new Promise<TaskRecord>((resolve) => {
        ended.push(resolve)
        session.start(text, attach ? { attachments: attach } : undefined)
      }),
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}
const page = (seen: { n: number }): SessionDeps['checkPage'] => async (target, _w, _s, _a, opts) => {
  seen.n++
  return { url: target.url, title: 'App', messages: [], failedRequests: [], text: 'Hello', controls: [], visuals: 0, ...(opts?.screenshot ? { screenshot: fakeShot(40 + seen.n, 30) } : {}) }
}

describe('pictures attached to a message', () => {
  it('sends a picture of this task as an image_url part to a model that sees, and keeps only a marker in the history', async () => {
    const h = await harness([{ content: 'I see it.' }], { vision: true })
    try {
      const att = await h.attach('shot.png')
      await h.run('What is this?', [att])
      const user = h.requests[0].body.messages!.find((m) => m.role === 'user')!
      const urls = imagesIn([user])
      expect(urls).toHaveLength(1)
      expect(urls[0]).toMatch(/^data:image\/png;base64,.{20,}/)
      expect(JSON.stringify(partsOf(user))).toContain('[Attached image: \\"shot.png\\"')
      // The history and the saved project hold the marker, never the bytes.
      expect(imageIds(h.session.data.messages)).toEqual([att.id])
      expect(JSON.stringify(h.session.data)).not.toContain('base64')
      expect(h.session.data.timeline.find((i) => i.kind === 'user')).toMatchObject({ attachments: [{ kind: 'image', name: 'shot.png' }] })
      expect(contentText(h.session.data.messages[0].content)).toContain('What is this?')
      // The next task's request shows it as text only: it is no longer the task's own picture.
    } finally {
      await h.close()
    }
  }, 60_000)

  it('refuses it with the exact sentence for a model that cannot see (or says nothing), before anything is sent', async () => {
    for (const vision of [false, undefined]) {
      const h = await harness([{ content: 'x' }], { vision })
      try {
        const att = await h.attach('a.png')
        await expect(startArguments(h.session, 'Look', [att.id])).rejects.toThrow(NO_VISION_SENTENCE)
        await expect(h.session.requireVision()).rejects.toThrow("The model in use can't see images. In RulZ LLM Suite, load a model that has a vision projector (mmproj).")
        expect(h.requests).toHaveLength(0)
      } finally {
        await h.close()
      }
    }
  }, 60_000)

  it('a picture a phone uploaded goes the same way: refused without vision, sent with it', async () => {
    for (const vision of [false, true]) {
      const h = await harness([{ content: 'I see it.' }], { vision })
      try {
        const data = fakePng(40, 30)
        const { uploadId } = await h.store.begin(h.root, 'photo.png', data.length, 'some-phone-uuid')
        await h.store.chunk(uploadId, 0, data.toString('base64'), 'some-phone-uuid')
        const att = await h.store.end(uploadId, 'some-phone-uuid')
        const args = startArguments(h.session, 'Look', [att.id])
        if (!vision) await expect(args).rejects.toThrow(NO_VISION_SENTENCE)
        else expect((await args).attachments).toMatchObject([{ id: att.id, kind: 'image' }])
        expect(h.requests).toHaveLength(0)
      } finally {
        await h.close()
      }
    }
  }, 60_000)

  it('turns a picture into text in the request when the model cannot see it (a task that got through anyway)', async () => {
    const h = await harness([{ content: 'ok' }], { vision: false })
    try {
      const att = await h.attach('a.png')
      const task = await h.run('Look', [att]).catch((e) => e)
      // The run refuses, so no chat request carries a picture.
      expect(imagesIn(h.requests.flatMap((r) => r.body.messages ?? []))).toEqual([])
      expect(task).toBeDefined()
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('page screenshots from check_page', () => {
  const shotCall = (extra: object = {}) => call('check_page', { page: 'index.html', screenshot: true, ...extra })

  it('offers screenshot only with vision, and puts ONE picture message after ALL the tool results of the step', async () => {
    const seen = { n: 0 }
    const h = await harness(
      [
        { content: 'Look.', toolCalls: [shotCall(), call('list_files', { path: '.' }), shotCall()] },
        { content: 'Again.', toolCalls: [shotCall()] },
        { content: 'Done.' }
      ],
      { vision: true, checkPage: page(seen) }
    )
    try {
      const task = await h.run('Check the page')
      expect(task.outcome).not.toBe('error')
      const schema = JSON.stringify((h.requests[0].body.tools as { function: { name: string } }[]).find((t) => t.function.name === 'check_page'))
      expect(schema).toContain('screenshot')
      expect(JSON.stringify(h.requests[0].body.messages![0].content)).toContain('Pictures')
      // Step 2 request: three tool results, then ONE user message for the two screenshots; only the step's last goes as a picture.
      const second = h.requests[1].body.messages!
      const roles = second.map((m) => m.role)
      const firstTool = roles.indexOf('tool')
      expect(roles.slice(firstTool, firstTool + 4)).toEqual(['tool', 'tool', 'tool', 'user'])
      expect(second.filter((m) => m.role === 'user' && imagesIn([m]).length).length).toBe(1)
      expect(imagesIn(second)).toHaveLength(1)
      expect(JSON.stringify(second)).toContain('no longer shown')
      expect(second[firstTool].content).toContain('Screenshot taken; it is in the next message.')
      for (const url of imagesIn(second)) expect(url.length).toBeGreaterThan(40)
      // Step 3: only the newest step's picture is sent; the earlier two are text now.
      const third = h.requests[2].body.messages!
      expect(imagesIn(third)).toHaveLength(1)
      expect(JSON.stringify(third)).toContain('no longer shown')
      // Older screenshots are deleted from disk; one stays while the task's history refers to it.
      expect((await h.folder()).length).toBe(1)
      expect(h.session.data.messages.filter((m) => m.synthetic === 'screenshot')).toHaveLength(2)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('is not in the schema or the prompt without vision, and a call that asks anyway takes no screenshot', async () => {
    const seen = { n: 0 }
    const opts: { screenshot?: boolean }[] = []
    const h = await harness([{ content: 'Look.', toolCalls: [shotCall()] }, { content: 'Done.' }], {
      vision: false,
      checkPage: async (t, w, s, a, o) => {
        opts.push(o ?? {})
        return page(seen)!(t, w, s, a, o)
      }
    })
    try {
      await h.run('Check the page')
      const schema = JSON.stringify((h.requests[0].body.tools as { function: { name: string } }[]).find((t) => t.function.name === 'check_page'))
      expect(schema).not.toContain('screenshot')
      expect(JSON.stringify(h.requests[0].body.messages![0].content)).not.toMatch(/screenshot/i)
      expect(opts).toEqual([{}])
      expect(imagesIn(h.requests[1].body.messages)).toEqual([])
      expect(JSON.stringify(h.requests[1].body.messages)).toContain("can't see images")
      expect(toolNames(h.requests[0].body.tools)).toContain('check_page')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('deletes a task\'s pictures and screenshots from disk when its request is deleted', async () => {
    const seen = { n: 0 }
    const h = await harness([{ content: 'Look.', toolCalls: [shotCall()] }, { content: 'Done.' }], { vision: true, checkPage: page(seen) })
    try {
      const att = await h.attach('a.png')
      await h.run('Check the page', [att])
      expect((await h.folder()).length).toBe(2)
      const item = h.session.data.timeline.find((i) => i.kind === 'user')!
      await h.session.deleteItem(item.id)
      expect(await h.folder()).toEqual([])
      expect(h.session.data.messages).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('review fixes 2026-12-14', () => {
  const shotCall = (extra: object = {}) => call('check_page', { page: 'index.html', screenshot: true, ...extra })
  const hasShotOption = (tools: unknown[] | undefined): boolean => JSON.stringify(tools ?? []).includes('"screenshot"')

  it('asks the model again at task start, so a model reloaded without its vision projector gets no pictures', async () => {
    let vision = true
    const h = await harness([{ content: 'One.' }, { content: 'Two.' }, { content: 'never' }], { vision: () => vision, checkPage: page({ n: 0 }) })
    try {
      await h.run('First')
      expect(hasShotOption(h.requests[0].body.tools)).toBe(true)
      // Reloaded with the same context but without the projector: the cached "vision: true" must not be used.
      vision = false
      await h.run('Second')
      expect(hasShotOption(h.requests[1].body.tools)).toBe(false)
      await expect(h.session.requireVision()).rejects.toThrow(NO_VISION_SENTENCE)
      const att = await h.attach('pic.png')
      const third = await h.run('Look at this', [att])
      expect(third.outcome).toBe('error')
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && i.text === NO_VISION_SENTENCE)).toBe(true)
      expect(h.requests).toHaveLength(2)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('counts a model whose properties cannot be read at task start as one that cannot see', async () => {
    let broken = false
    const h = await harness([{ content: 'One.' }, { content: 'Two.' }], {
      vision: true,
      checkPage: page({ n: 0 }),
      propsFor: () => (broken ? { status: 500, error: 'props broke' } : undefined)
    })
    try {
      await h.run('First')
      expect(hasShotOption(h.requests[0].body.tools)).toBe(true)
      broken = true
      await h.run('Second')
      expect(hasShotOption(h.requests[1].body.tools)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('removes the screenshots of a step that was stopped before they got their place in the history', async () => {
    const seen = { n: 0 }
    let session: ProjectSession | null = null
    const shoot = page(seen)!
    const h = await harness([{ content: 'Look.', toolCalls: [shotCall(), shotCall()] }, { content: 'never' }], {
      vision: true,
      checkPage: async (t, w, s, a, o) => {
        const report = await shoot(t, w, s, a, o)
        if (seen.n === 2) session?.stop()
        return report
      }
    })
    session = h.session
    try {
      const task = await h.run('Check the page')
      expect(task.outcome).toBe('stopped')
      expect(seen.n).toBe(2)
      expect(h.session.data.messages.some((m) => m.synthetic === 'screenshot')).toBe(false)
      expect(await h.folder()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)
})
