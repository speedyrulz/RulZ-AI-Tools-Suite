import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { cleanAppId, cleanLaunchData, isSendData, isTrayData, launchIdInArgs, parseLaunchArg, parseSendArg } from '@shared/launchRequest'

const A = CATALOG[0].id
const B = CATALOG[1].id

describe('parseLaunchArg', () => {
  it('finds the app in a packaged and in a dev command line', () => {
    expect(parseLaunchArg(['C:\\Apps\\RulZ AI Tools Suite.exe', `--rulz-launch=${A}`])).toBe(A)
    expect(parseLaunchArg(['electron.exe', '.', `--rulz-launch=${A}`, '--original-process-start-time=1'])).toBe(A)
  })

  it('is a plain open without the flag', () => {
    expect(parseLaunchArg(['RulZ AI Tools Suite.exe'])).toBeNull()
    expect(parseLaunchArg([])).toBeNull()
    expect(parseLaunchArg(['x.exe', '--rulz-launch'])).toBeNull()
    expect(parseLaunchArg(['x.exe', '--rulz-launch='])).toBeNull()
  })

  it('takes the last one', () => {
    expect(parseLaunchArg(['x.exe', `--rulz-launch=${A}`, `--rulz-launch=${B}`])).toBe(B)
    // The last one decides, also when it is no good: no fall back to an earlier one.
    expect(parseLaunchArg(['x.exe', `--rulz-launch=${A}`, '--rulz-launch=nope'])).toBeNull()
  })

  it('accepts only catalog ids', () => {
    for (const bad of ['no-such-app', '../x', '..\\x', `${A} --inspect`, `${A}"`, A.toUpperCase(), `-${A}`, `${A}/`, 'a'.repeat(65), '__proto__', 'constructor']) {
      expect(parseLaunchArg(['x.exe', `--rulz-launch=${bad}`]), bad).toBeNull()
    }
  })
})

describe('cleanAppId', () => {
  it('passes every catalog id and nothing else', () => {
    for (const app of CATALOG) expect(cleanAppId(app.id)).toBe(app.id)
    for (const bad of [null, undefined, 3, {}, [], '', ' ', `${A} `]) expect(cleanAppId(bad)).toBeNull()
  })
})

describe('cleanLaunchData', () => {
  it('reads what a second copy sent', () => {
    expect(cleanLaunchData({ launch: A })).toBe(A)
  })

  it('is a plain open for anything else', () => {
    for (const bad of [undefined, null, {}, [], 'x', { launch: 'nope' }, { launch: ['x'] }, { launch: 3 }, [A], { other: A }]) {
      expect(cleanLaunchData(bad)).toBeNull()
    }
    expect(cleanLaunchData(Object.create({ launch: A }))).toBeNull()
  })
})

describe('launchIdInArgs', () => {
  it('finds the app in an item’s arguments', () => {
    expect(launchIdInArgs(`--rulz-launch=${A}`)).toBe(A)
    expect(launchIdInArgs(`"C:\\dev\\launcher" --rulz-launch=${A}`)).toBe(A)
    expect(launchIdInArgs(`"C:\\dev\\launcher" --user-data-dir="C:\\t p" --rulz-launch=${B}`)).toBe(B)
  })

  it('is null for anything else', () => {
    for (const bad of [undefined, null, 3, '', '--rulz-launch=nope', 'C:\\x.exe']) expect(launchIdInArgs(bad)).toBeNull()
  })
})

describe('--rulz-send', () => {
  it('is found anywhere in a command line, and only as a whole', () => {
    expect(parseSendArg(['C:\\Apps\\RulZ AI Tools Suite.exe', '--rulz-send'])).toBe(true)
    expect(parseSendArg(['electron.exe', '.', '--RULZ-SEND', '--original-process-start-time=1'])).toBe(true)
    for (const bad of ['--rulz-send=1', 'rulz-send', '--rulz-sends', '']) expect(parseSendArg(['x.exe', bad]), bad).toBe(false)
    expect(parseSendArg([])).toBe(false)
  })

  it('is told apart from the other data of a second copy', () => {
    expect(isSendData({ send: true })).toBe(true)
    for (const bad of [null, undefined, true, [], {}, { send: 1 }, { launch: A }, { tray: true }, Object.create({ send: true })]) expect(isSendData(bad)).toBe(false)
    expect(isTrayData({ send: true })).toBe(false)
    expect(cleanLaunchData({ send: true })).toBeNull()
  })
})
