import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { COMMAND_NAMES, COMMANDS, type Arg, type CommandArgs, type CommandSpec } from '@shared/commands'
import { EXTRAS, optionsOf, readArguments } from '../../src/cli/arguments'
import { WrittenWrong } from '../../src/cli/errors'
import { guide, helpFor, helpForAll } from '../../src/cli/help'
import { put, tempFolder } from './helpers'

const CWD = resolve('/work folder')
const read = (...words: string[]): ReturnType<typeof readArguments> => readArguments(words, CWD)
const args = (...words: string[]): CommandArgs => {
  const r = read(...words)
  if (r.do !== 'command') throw new Error(`not a command: ${words}`)
  return r.args
}
const wrong = (...words: string[]): string => {
  try {
    read(...words)
  } catch (e) {
    expect(e).toBeInstanceOf(WrittenWrong)
    return (e as Error).message
  }
  throw new Error(`was taken: ${words.join(' ')}`)
}

/** A value of every kind that the app takes, as it is typed and as it is sent. */
function sample(arg: Arg): [string, string | number | boolean] {
  switch (arg.type) {
    case 'number':
      return arg.whole ? [String(arg.min), arg.min] : [String(arg.max - 0.5), arg.max - 0.5]
    case 'switch':
      return ['off', false]
    case 'choice':
      return [arg.of[arg.of.length - 1], arg.of[arg.of.length - 1]]
    case 'path':
      return ['my clip.mp4', join(CWD, 'my clip.mp4')]
    default:
      return ['Anna & Bö "x" 100%!', 'Anna & Bö "x" 100%!']
  }
}

describe('what is typed', () => {
  it.each(COMMAND_NAMES)('%s takes every value of its list, by name and in its place', (cmd) => {
    const spec: CommandSpec = COMMANDS[cmd]
    const values = Object.entries(spec.args).filter(([name]) => name !== 'second')
    const sent = Object.fromEntries(values.map(([name, arg]) => [name, sample(arg)[1]]))
    expect(read(cmd, ...values.flatMap(([name, arg]) => [`--${name}`, sample(arg)[0]]))).toEqual({ do: 'command', cmd, args: sent, wait: false, json: false })
    expect(args(cmd, ...values.map(([name, arg]) => `--${name}=${sample(arg)[0]}`))).toEqual(sent)
    if (spec.first) expect(args(cmd, sample(spec.args[spec.first])[0], ...values.filter(([name]) => name !== spec.first).flatMap(([name, arg]) => [`--${name}`, sample(arg)[0]]))).toEqual(sent)
    for (const [name, arg] of values.filter(([, a]) => a.required)) {
      const less = values.filter(([n]) => n !== name).flatMap(([n, a]) => [`--${n}`, sample(a)[0]])
      expect(wrong(cmd, ...less), arg.help).toContain(`needs "${name}"`)
    }
  })

  it('reads the example of the contract', () => {
    expect(args('add-box', '--x', '40', '--y', '30.5', '--follow')).toEqual({ x: 40, y: 30.5, follow: true })
    expect(args('add-box', '--follow', '--x', '.5', '--y', '0')).toEqual({ x: 0.5, y: 0, follow: true })
  })

  it('reads switches in every way', () => {
    for (const on of [['--faithful'], ['--faithful', 'on'], ['--faithful', 'YES'], ['--faithful=true']]) expect(args('set', ...on)).toEqual({ faithful: true })
    for (const off of [['--no-faithful'], ['--faithful', 'off'], ['--faithful=no']]) expect(args('set', ...off)).toEqual({ faithful: false })
    expect(args('shot', '2', '--on')).toEqual({ number: 2, on: true })
    expect(args('shot', '2', '--off')).toEqual({ number: 2, on: false })
    expect(args('set', '--faithful', '--size', '2k')).toEqual({ faithful: true, size: '2k' })
    expect(wrong('set', '--faithful=maybe')).toContain('on or off')
  })

  it('makes paths full against the current folder', () => {
    expect(args('open', 'a.mp4')).toEqual({ path: join(CWD, 'a.mp4') })
    expect(args('open', join('..', 'ä', 'b.mp4'))).toEqual({ path: resolve(CWD, '..', 'ä', 'b.mp4') })
    expect(args('open', resolve('/x/a.mp4'))).toEqual({ path: resolve('/x/a.mp4') })
    expect(args('start', '--out', 'done')).toEqual({ out: join(CWD, 'done') })
    expect(args('open', '--', '-a.mp4')).toEqual({ path: join(CWD, '-a.mp4') })
  })

  it('says in a sentence what is wrong', () => {
    expect(wrong('fly')).toContain('no command "fly"')
    expect(wrong('constructor')).toContain('no command')
    expect(wrong('--json', 'show')).toContain('The command comes first')
    expect(wrong('help', 'fly')).toContain('no command "fly"')
    expect(wrong('add-box', '--x', '40,5', '--y', '1')).toContain('40.5')
    expect(wrong('add-box', '--x', '0x10', '--y', '1')).toContain('needs a number')
    expect(wrong('add-box', '--x', '-4', '--y', '1')).toContain('from 0 to 100')
    expect(wrong('add-box', '--x')).toContain('needs a value')
    expect(wrong('add-box', '--x', '--y', '1')).toContain('needs a value')
    expect(wrong('add-box', '--x', '1', '--x', '2', '--y', '1')).toContain('twice')
    expect(wrong('box', 'b1', '--box', 'b2')).toContain('twice')
    expect(wrong('add-box', '40', '30')).toContain('needs the name of an option')
    expect(wrong('add-box', '--z', '1')).toContain('no --z')
    expect(wrong('add-box', '-x', '1')).toContain('two dashes')
    expect(wrong('open', 'My', 'clip.mp4')).toContain('quotes')
    // Here quotes around both would be no help.
    expect(wrong('box-photo', 'b1', 'ana.jpg')).toMatch(/"ana\.jpg" needs the name of an option before it, such as --path/)
    expect(wrong('follow', 'b1', '--frame', '3', '--second', '1')).toContain('not both')
    expect(wrong('set', '--mode', 'fly')).toContain('one of upscale')
    expect(wrong('set', '--wait')).toContain('no --wait')
    expect(wrong('wait', 'now')).toContain('nothing more')
    // "C:\My clips\" arrives with its last quote
    expect(() => readArguments(['start', '--out', 'C:\\My clips" --json'], CWD, 'win32')).toThrow('holds a quote')
  })

  it('reads the commands that are made here', () => {
    expect(read('start', '--wait', '--download', '--json')).toEqual({ do: 'command', cmd: 'start', args: { download: true }, wait: true, json: true })
    expect(read('start', '--no-wait')).toEqual({ do: 'command', cmd: 'start', args: {}, wait: false, json: false })
    expect(read('wait', '--json')).toEqual({ do: 'wait', json: true })
    expect(read('guide')).toEqual({ do: 'guide' })
    for (const v of ['--version', '-v']) expect(read(v)).toEqual({ do: 'version' })
    expect(read('render', 'a.mp4', '--mode', 'upscale', 'b.png', '--no-faithful', '--who', 'man-50', '--out', 'x', '--download')).toEqual({
      do: 'render',
      files: [join(CWD, 'a.mp4'), join(CWD, 'b.png')],
      set: { mode: 'upscale', faithful: false },
      skin: { on: true, who: 'man-50' },
      start: { download: true, out: join(CWD, 'x') },
      json: false
    })
    expect(read('render', 'a.mp4')).toMatchObject({ set: {}, skin: {}, start: {} })
    expect(read('render', 'a.mp4', '--no-skin')).toMatchObject({ skin: { on: false } })
    expect(wrong('render')).toContain('at least one file')
    expect(wrong('render', 'a.mp4', '--who', 'nobody')).toContain('one of')
  })

  it('fills in a pattern, because cmd does not', () => {
    const folder = tempFolder()
    for (const name of ['clip 10.mp4', 'clip 2.MP4', 'clip (1).mp4', 'other.mov']) put(join(folder, name))
    expect(readArguments(['render', '*.mp4'], folder)).toMatchObject({ files: ['clip (1).mp4', 'clip 2.MP4', 'clip 10.mp4'].map((n) => join(folder, n)) })
    expect(readArguments(['render', 'clip ?.mp4'], folder)).toMatchObject({ files: [join(folder, 'clip 2.MP4')] })
    expect(() => readArguments(['render', '*.avi'], folder)).toThrow('No file fits')
    expect(() => readArguments(['render', join('gone', '*.avi')], folder)).toThrow('No file fits')
  })
})

describe('the help', () => {
  it('lists every command', () => {
    for (const words of [[], ['help'], ['--help'], ['-h']]) expect(read(...words)).toEqual({ do: 'help', about: null })
    const text = helpForAll()
    for (const name of [...COMMAND_NAMES, ...EXTRAS]) expect(text, name).toMatch(new RegExp(`^ {2}${name} `, 'm'))
  })
  it.each([...COMMAND_NAMES, ...EXTRAS])('explains %s with all it takes', (name) => {
    expect(read(name, '--help')).toEqual({ do: 'help', about: name })
    expect(read('help', name)).toEqual({ do: 'help', about: name })
    const text = helpFor(name)
    expect(text).toContain(`Usage: rulz-upscale ${name}`)
    for (const option of Object.keys(optionsOf(name))) expect(text, option).toContain(`--${option}`)
    for (const line of text.split('\n').slice(1)) expect(line.length).toBeLessThanOrEqual(100)
  })
  it('has a page for agents whose commands are written right', () => {
    const text = guide('"C:\\App\\rulz-upscale.cmd"')
    expect(text).toContain('"C:\\App\\rulz-upscale.cmd"')
    for (const word of ['percent', 'window only', '--download', 'Ask the person', 'Exit codes']) expect(text).toContain(word)
    const examples = [...text.matchAll(/^(?:\d\.| ) rulz-upscale (.+?)(?: {2,}.*)?$/gm)].map((m) => m[1])
    expect(examples.length).toBeGreaterThan(7)
    for (const line of examples) expect(() => read(...line.split(' ').map((w) => w.replaceAll('"', ''))), line).not.toThrow()
  })
})
