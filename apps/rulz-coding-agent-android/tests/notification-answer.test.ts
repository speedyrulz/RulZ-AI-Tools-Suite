import { describe, expect, it } from 'vitest'
import type { ApprovalRequest, PendingPrompt } from '../src/shared/types'
import { alertFor, DEFAULT_ALERT_PREFS, WAITING_ID, type AlertAction, type AlertContext } from '../src/lib/alerts'
import {
  allowFromNotification,
  checkPress,
  detailLine,
  MAX_ALLOW_DETAIL,
  waitingActions,
  waitingButtons,
  type NotificationPress,
  type PressContext
} from '../src/lib/notificationAnswer'

const approval = (over: Partial<ApprovalRequest> = {}): ApprovalRequest => ({
  id: 'p1',
  kind: 'approval',
  action: 'Run a command',
  why: 'To install the pieces',
  detail: 'npm install',
  ...over
})
const question: PendingPrompt = { id: 'q1', kind: 'question', question: 'Which colour?' }
const stuck: PendingPrompt = { id: 's1', kind: 'stuck', message: 'I keep failing.', reason: 'errors' }

const press = (over: Partial<NotificationPress> = {}): NotificationPress => ({
  token: 't',
  computerId: 'c1',
  projectPath: 'C:\\Code\\App',
  promptId: 'p1',
  kind: 'approval',
  decision: 'allow',
  ...over
})
const ctx = (over: Partial<PressContext> = {}): PressContext => ({
  connected: true,
  computerId: 'c1',
  computerName: 'Desk PC',
  projectPath: 'c:\\code\\app',
  prompt: approval(),
  ...over
})

describe('Allow from the notification', () => {
  it('only for a short one-line command without a risk warning', () => {
    expect(allowFromNotification(approval())).toBe(true)
    expect(allowFromNotification(approval({ detail: 'x'.repeat(MAX_ALLOW_DETAIL) }))).toBe(true)
    expect(allowFromNotification(approval({ detail: 'x'.repeat(MAX_ALLOW_DETAIL + 1) }))).toBe(false)
    expect(allowFromNotification(approval({ risk: 'This deletes files.' }))).toBe(false)
    expect(allowFromNotification(approval({ detail: 'npm install\nrm -rf /' }))).toBe(false)
    expect(allowFromNotification(approval({ detail: 'npm install\r\nrm -rf /' }))).toBe(false)
    // A line break or hidden character at either end also opens the app (trim() would remove some of them).
    expect(allowFromNotification(approval({ detail: 'npm install\n' }))).toBe(false)
    expect(allowFromNotification(approval({ detail: `${String.fromCharCode(0xfeff)}npm install` }))).toBe(false)
    expect(allowFromNotification(approval({ detail: `npm install${String.fromCharCode(0x2028)}` }))).toBe(false)
    expect(allowFromNotification(approval({ detail: '  npm install  ' }))).toBe(true)
  })

  it('not for commands with characters that hide or reorder text', () => {
    expect(allowFromNotification(approval({ detail: 'echo a\tb' }))).toBe(false)
    expect(allowFromNotification(approval({ detail: `echo ${String.fromCharCode(0x202e)}gnp.exe` }))).toBe(false)
    expect(allowFromNotification(approval({ detail: `echo ${String.fromCharCode(0x2067)}x` }))).toBe(false)
  })

  it('not for line breaks, C1 controls and invisible characters of any kind', () => {
    for (const code of [0x85, 0x2028, 0x2029, 0x80, 0x9f, 0x061c, 0x200b, 0x200c, 0x200d, 0xfeff]) {
      expect(allowFromNotification(approval({ detail: `npm install${String.fromCharCode(code)}rm -rf x` })), code.toString(16)).toBe(false)
    }
  })

  it('not for padding that could push the end of a command out of view', () => {
    expect(allowFromNotification(approval({ detail: `ls${' '.repeat(150)}; rm -rf x` }))).toBe(false)
    expect(allowFromNotification(approval({ detail: 'ls  -la' }))).toBe(false)
    for (const code of [0xa0, 0x1680, 0x2000, 0x2005, 0x200a, 0x202f, 0x205f, 0x3000]) {
      expect(allowFromNotification(approval({ detail: `ls${String.fromCharCode(code)}-la` })), code.toString(16)).toBe(false)
    }
    expect(allowFromNotification(approval({ detail: 'ls -la' }))).toBe(true)
  })

  it('only for plain printable ASCII (an allow list): blank fillers and other scripts open the app', () => {
    for (const code of [0x115f, 0x1160, 0x3164, 0xffa0, 0x2800, 0x180e, 0xad, 0x34f, 0x2060, 0x2064, 0x301, 0xe9]) {
      expect(allowFromNotification(approval({ detail: `ls${String.fromCharCode(code)}x` })), code.toString(16)).toBe(false)
    }
    expect(allowFromNotification(approval({ detail: 'git commit -m "fix: a/b (c) [d] {e} ~!@#$%^&*_+=|\\;:,.<>?`' }))).toBe(true)
  })

  it('not for an empty command', () => {
    expect(allowFromNotification(approval({ detail: '' }))).toBe(false)
    expect(allowFromNotification(approval({ detail: '   \n ' }))).toBe(false)
  })

  it('shows only the first line, whatever breaks it', () => {
    for (const br of ['\n', '\r\n', '\r', String.fromCharCode(0x85), String.fromCharCode(0x2028), String.fromCharCode(0x2029)]) {
      expect(detailLine(approval({ detail: `npm install${br}rm -rf x` }))).toBe('npm install')
    }
  })

  it('the buttons say whether Allow acts here', () => {
    const where = { computerId: 'c1', projectPath: 'C:\\Code\\App' }
    expect(waitingButtons(approval(), where)).toEqual({ ...where, promptId: 'p1', kind: 'approval', allowHere: true, command: 'npm install' })
    expect(waitingButtons(approval({ risk: 'Uses the internet.' }), where)).toMatchObject({ allowHere: false, command: '' })
    expect(waitingButtons(question, where)).toMatchObject({ kind: 'question', allowHere: false, command: '' })
  })

  it('the collapsed notification shows the whole command Allow runs, and only then', () => {
    const where = { computerId: 'c1', projectPath: 'C:\\Code\\App' }
    expect(waitingButtons(approval({ detail: '  git push origin main  ' }), where).command).toBe('git push origin main')
    expect(waitingButtons(approval({ detail: 'npm install\nrm -rf x' }), where)).toMatchObject({ allowHere: false, command: '' })
    expect(waitingButtons(approval({ detail: 'x'.repeat(MAX_ALLOW_DETAIL + 1) }), where)).toMatchObject({ allowHere: false, command: '' })
    expect(waitingButtons(stuck, where).command).toBe('')
  })
})

describe('a notification button press', () => {
  it('maps each button to the answer the app sends', () => {
    expect(checkPress(press(), ctx())).toEqual({ ok: true, answer: { kind: 'approval', decision: 'allow' } })
    expect(checkPress(press({ decision: 'deny' }), ctx())).toEqual({ ok: true, answer: { kind: 'approval', decision: 'deny' } })
    expect(checkPress(press({ promptId: 'q1', kind: 'question', decision: 'reply', text: '  Blue ' }), ctx({ prompt: question }))).toEqual({
      ok: true,
      answer: { kind: 'question', text: 'Blue' }
    })
    expect(checkPress(press({ promptId: 's1', kind: 'stuck', decision: 'continue' }), ctx({ prompt: stuck }))).toEqual({
      ok: true,
      answer: { kind: 'stuck', decision: 'continue' }
    })
    expect(checkPress(press({ promptId: 's1', kind: 'stuck', decision: 'stop' }), ctx({ prompt: stuck }))).toEqual({
      ok: true,
      answer: { kind: 'stuck', decision: 'stop' }
    })
  })

  it('never allows for the whole task', () => {
    expect(checkPress(press({ decision: 'allow-task' }), ctx())).toMatchObject({ ok: false })
  })

  it('refuses Allow when the prompt needs the app, but still lets Don’t allow through', () => {
    const risky = ctx({ prompt: approval({ risk: 'This deletes files.' }) })
    expect(checkPress(press(), risky)).toEqual({ ok: false, message: 'Open the app to allow this one.' })
    expect(checkPress(press({ decision: 'deny' }), risky)).toMatchObject({ ok: true })
  })

  it('says why it can’t be answered', () => {
    expect(checkPress(press(), ctx({ connected: false }))).toEqual({ ok: false, message: 'Not connected to Desk PC.' })
    expect(checkPress(press(), ctx({ computerId: 'c2' }))).toMatchObject({ ok: false, message: 'The app is connected to another computer now.' })
    expect(checkPress(press(), ctx({ computerId: null }))).toMatchObject({ ok: false })
    expect(checkPress(press(), ctx({ projectPath: 'C:\\Code\\Other' }))).toMatchObject({ ok: false, message: 'Another project is open on the computer now.' })
    expect(checkPress(press(), ctx({ projectPath: null }))).toMatchObject({ ok: false })
    expect(checkPress(press(), ctx({ prompt: null }))).toEqual({ ok: false, message: 'That question was already answered.' })
    expect(checkPress(press(), ctx({ prompt: approval({ id: 'p2' }) }))).toEqual({ ok: false, message: 'That question was already answered.' })
    expect(checkPress(press({ promptId: 'q1', kind: 'question', decision: 'reply', text: '   ' }), ctx({ prompt: question }))).toMatchObject({ ok: false })
  })

  it('refuses a button that doesn’t fit the prompt', () => {
    expect(checkPress(press({ kind: 'question', decision: 'reply', text: 'x' }), ctx())).toMatchObject({ ok: false })
    expect(checkPress(press({ promptId: 's1', kind: 'stuck', decision: 'allow' }), ctx({ prompt: stuck }))).toMatchObject({ ok: false })
    expect(checkPress(press({ promptId: 's1', kind: 'stuck', decision: 'change' }), ctx({ prompt: stuck }))).toMatchObject({ ok: false })
  })
})

describe('the waiting notification with buttons', () => {
  const alertCtx = (over: Partial<AlertContext> = {}): AlertContext => ({ prefs: DEFAULT_ALERT_PREFS, projectName: 'App', timeline: [], finishedCount: 0, ...over })
  const answerFrom = { computerId: 'c1', projectPath: 'C:\\Code\\App' }

  it('has none unless the app stays connected in the background', () => {
    const [a] = alertFor({ type: 'prompt', projectPath: 'C:\\Code\\App', prompt: approval() }, alertCtx())
    expect(a).not.toHaveProperty('buttons')
    expect(a).toMatchObject({ body: 'Run a command' })
  })

  it('shows the command as it is, on its own line, and the buttons', () => {
    const detail = 'echo "**hi**" > out.txt'
    const [a] = alertFor({ type: 'prompt', projectPath: 'C:\\Code\\App', prompt: approval({ detail: `${detail}\nsecond line` }) }, alertCtx({ answerFrom }))
    expect(a).toMatchObject({ kind: 'show', id: WAITING_ID, body: `Run a command\n${detail}`, buttons: { promptId: 'p1', kind: 'approval', allowHere: false } })
    const [b] = alertFor({ type: 'prompt', projectPath: 'C:\\Code\\App', prompt: question }, alertCtx({ answerFrom }))
    expect(b).toMatchObject({ body: 'Which colour?', buttons: { promptId: 'q1', kind: 'question' } })
  })

  it('a long command is never cut', () => {
    const detail = 'x'.repeat(MAX_ALLOW_DETAIL)
    const [a] = alertFor({ type: 'prompt', projectPath: 'C:\\Code\\App', prompt: approval({ action: 'y'.repeat(400), detail }) }, alertCtx({ answerFrom }))
    expect(a.kind === 'show' && a.body.endsWith(`\n${detail}`)).toBe(true)
  })

  it('a command too long for Allow is cut to fit (Allow opens the app then)', () => {
    const [a] = alertFor({ type: 'prompt', projectPath: 'C:\\Code\\App', prompt: approval({ detail: 'z'.repeat(5000) }) }, alertCtx({ answerFrom }))
    expect(a.kind === 'show' && a.body.split('\n')[1].length).toBe(MAX_ALLOW_DETAIL)
    expect(a).toMatchObject({ buttons: { allowHere: false, command: '' } })
  })
})

describe('one writer for the waiting notification', () => {
  const show = (): AlertAction => ({ kind: 'show', id: WAITING_ID, channel: 'waiting', title: 't', body: 'b' })
  const cancel: AlertAction = { kind: 'cancel', id: WAITING_ID }
  const finished: AlertAction = { kind: 'show', id: 100, channel: 'finished', title: 'Done', body: 'b' }

  it('leaves a prompt being answered to the notification', () => {
    // The prompt clears as the answer goes out: the notification stays (native shows "Sending your answer…").
    expect(waitingActions([cancel], { promptId: null, shown: 'p1', pressing: new Set(['p1']) }, WAITING_ID)).toEqual({ actions: [], shown: 'p1' })
    // Sending failed and the app put the prompt back: not shown again over native's notice.
    expect(waitingActions([show()], { promptId: 'p1', shown: 'p1', pressing: new Set(['p1']) }, WAITING_ID)).toEqual({ actions: [], shown: 'p1' })
    // The task ended meanwhile: the finished notification still shows.
    expect(waitingActions([cancel, finished], { promptId: null, shown: 'p1', pressing: new Set(['p1']) }, WAITING_ID)).toEqual({ actions: [finished], shown: 'p1' })
  })

  it('a new prompt still shows, and is the app’s again', () => {
    const r = waitingActions([show()], { promptId: 'p2', shown: 'p1', pressing: new Set(['p1']) }, WAITING_ID)
    expect(r).toEqual({ actions: [show()], shown: 'p2' })
    expect(waitingActions([cancel], { promptId: null, shown: r.shown, pressing: new Set(['p1']) }, WAITING_ID)).toEqual({ actions: [cancel], shown: null })
  })

  it('changes nothing while no press is being answered', () => {
    expect(waitingActions([cancel], { promptId: null, shown: 'p1', pressing: new Set() }, WAITING_ID)).toEqual({ actions: [cancel], shown: null })
    expect(waitingActions([show()], { promptId: 'p1', shown: null, pressing: new Set() }, WAITING_ID)).toEqual({ actions: [show()], shown: 'p1' })
  })
})
