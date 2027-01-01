// Reads what was typed. Every command and its values come from the list in src/shared/commands.ts; only render, wait, guide and help
// are made here.
import { readdirSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { checkArgs, COMMANDS, isCommand, type Arg, type CommandArgs, type CommandName, type CommandSpec } from '@shared/commands'
import { WrittenWrong } from './errors'

export type Asked =
  | { do: 'help'; about: string | null }
  | { do: 'version' }
  | { do: 'guide' }
  | { do: 'command'; cmd: CommandName; args: CommandArgs; wait: boolean; json: boolean }
  | { do: 'wait'; json: boolean }
  | { do: 'render'; files: string[]; replace?: boolean; set: CommandArgs; skin: CommandArgs; start: CommandArgs; json: boolean }

type Args = Record<string, Arg>

/** The commands that are made of others. */
export const EXTRAS = ['render', 'wait', 'guide', 'help'] as const

const WAIT: Arg = { type: 'switch', help: 'Waits until the render is finished and prints its files.' }
const { download, out } = COMMANDS.start.args

/** What render takes besides its files. */
export const RENDER_ARGS: Args = {
  ...COMMANDS.set.args,
  skin: { type: 'switch', help: `Real skin: ${COMMANDS.skin.args.on.help}` },
  who: { type: COMMANDS.skin.args.who.type, of: COMMANDS.skin.args.who.of, help: 'Whose skin. Switches Real skin on.' },
  download,
  out,
  replace: COMMANDS.open.args.replace
}

/** The options of a command as they can be typed. */
export function optionsOf(name: string): Args {
  if (name === 'render') return RENDER_ARGS
  if (!isCommand(name)) return {}
  const { args }: CommandSpec = COMMANDS[name]
  return name === 'start' ? { ...args, wait: WAIT } : args
}

const TRUE = ['on', 'yes', 'true']
const FALSE = ['off', 'no', 'false']
const switchValue = (text: string): boolean | null => (TRUE.includes(text.toLowerCase()) ? true : FALSE.includes(text.toLowerCase()) ? false : null)

const wrong = (message: string, about?: string): never => {
  throw new WrittenWrong(`${message} See: rulz-upscale ${about ? `${about} --help` : '--help'}`)
}

interface Place {
  cwd: string
  platform: string
}

function pathValue(text: string, { cwd, platform }: Place): string {
  if (text === '') throw new WrittenWrong('A path is empty.')
  // Windows reads the \" in "C:\My clips\" as a quote that belongs to the path, and the rest of the line with it.
  if (platform === 'win32' && text.includes('"')) throw new WrittenWrong('A path holds a quote. Leave out the \\ at the end of a folder in quotes: "C:\\My clips".')
  return resolve(cwd, text)
}

function valueOf(name: string, arg: Arg, text: string, place: Place, about: string): string | number | boolean {
  switch (arg.type) {
    case 'path':
      return pathValue(text, place)
    case 'number': {
      if (/^[+-]?\d+,\d+$/.test(text)) return wrong(`${name} is ${text}. Write the number with a point, such as ${text.replace(',', '.')}.`, about)
      return /^[+-]?(\d+\.?\d*|\.\d+)$/.test(text) ? Number(text) : wrong(`${name} needs a number, not "${text}".`, about)
    }
    case 'switch':
      return switchValue(text) ?? wrong(`${name} is on or off, not "${text}".`, about)
    default:
      return text
  }
}

/** Options by name, and the rest in its order. */
function read(words: readonly string[], options: Args, place: Place, about: string): { given: CommandArgs; rest: string[]; json: boolean } {
  const given: CommandArgs = {}
  const rest: string[] = []
  let json = false
  const put = (name: string, value: string | number | boolean): void => {
    if (given[name] !== undefined) wrong(`--${name} is there twice.`, about)
    given[name] = value
  }
  for (let i = 0; i < words.length; i++) {
    const word = words[i]
    if (word === '--') {
      rest.push(...words.slice(i + 1))
      break
    }
    if (!word.startsWith('--')) {
      if (/^-[a-z]/i.test(word)) wrong(`"${word}" is not known. Options have two dashes.`, about)
      rest.push(word)
      continue
    }
    const at = word.indexOf('=')
    const name = word.slice(2, at < 0 ? undefined : at)
    const own = at < 0 ? null : word.slice(at + 1)
    if (name === 'json' && own === null) {
      json = true
      continue
    }
    const arg = Object.hasOwn(options, name) ? options[name] : undefined
    if (arg?.type === 'switch') {
      const next = own ?? words[i + 1]
      if (own === null && (next === undefined || switchValue(next) === null)) put(name, true)
      else {
        put(name, valueOf(`--${name}`, arg, next, place, about))
        if (own === null) i++
      }
      continue
    }
    if (arg) {
      const next = own ?? words[i + 1]
      // A text that begins with two dashes is written as --text=--so.
      if (next === undefined || (own === null && next.startsWith('--'))) wrong(`--${name} needs a value.`, about)
      put(name, valueOf(`--${name}`, arg, next, place, about))
      if (own === null) i++
      continue
    }
    // --no-follow, and --off for a switch that is called on.
    const switched = name === 'off' ? 'on' : name.startsWith('no-') ? name.slice(3) : ''
    if (own === null && Object.hasOwn(options, switched) && options[switched].type === 'switch') {
      put(switched, false)
      continue
    }
    wrong(`${about} has no --${name}.`, about)
  }
  return { given, rest, json }
}

/** cmd hands over *.mp4 as it is, so it is filled in here. */
function filesOf(word: string, place: Place): string[] {
  const path = pathValue(word, place)
  const mask = basename(path)
  if (!/[*?]/.test(mask)) return [path]
  const pattern = new RegExp(`^${mask.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.')}$`, 'i')
  let found: string[] = []
  try {
    found = readdirSync(dirname(path), { withFileTypes: true })
      .filter((e) => !e.isDirectory() && pattern.test(e.name))
      .map((e) => e.name)
  } catch {
    // the folder is not there: nothing fits
  }
  if (found.length === 0) throw new WrittenWrong(`No file fits ${path}.`)
  return found.sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).map((name) => join(dirname(path), name))
}

const pick = (from: CommandArgs, names: readonly string[]): CommandArgs => Object.fromEntries(names.filter((n) => from[n] !== undefined).map((n) => [n, from[n]]))

function checked(cmd: CommandName, given: CommandArgs, about: string): CommandArgs {
  const r = checkArgs(cmd, given)
  return r.ok ? r.args : wrong(r.message, about)
}

/** Throws WrittenWrong with a sentence. `platform` is for the tests. */
export function readArguments(words: readonly string[], cwd: string, platform: string = process.platform): Asked {
  const place: Place = { cwd, platform }
  const [first, ...more] = words
  if (first === undefined || first === '--help' || first === '-h' || first === '/?') return { do: 'help', about: null }
  if (first === '--version' || first === '-v') return { do: 'version' }
  if (first === 'help') {
    const about = more[0] === '--help' || more[0] === '-h' ? 'help' : (more[0] ?? null)
    if (about !== null && !isCommand(about) && !EXTRAS.some((e) => e === about)) wrong(`There is no command "${about}".`)
    return { do: 'help', about }
  }
  if (!isCommand(first) && !EXTRAS.some((e) => e === first)) return wrong(first.startsWith('-') ? 'The command comes first, then its options.' : `There is no command "${first}".`)
  const end = more.indexOf('--')
  if (more.slice(0, end < 0 ? undefined : end).some((w) => w === '--help' || w === '-h')) return { do: 'help', about: first }

  const { given, rest, json } = read(more, optionsOf(first), place, first)
  if (first === 'render') {
    if (rest.length === 0) wrong('render needs at least one file.', first)
    const files = rest.flatMap((word) => filesOf(word, place))
    const skin: CommandArgs = {}
    if (given.skin !== undefined || given.who !== undefined) skin.on = given.skin ?? true
    if (given.who !== undefined) skin.who = given.who
    return {
      do: 'render',
      files,
      replace: given.replace as boolean | undefined,
      set: checked('set', pick(given, Object.keys(COMMANDS.set.args)), first),
      skin: checked('skin', skin, first),
      start: checked('start', pick(given, Object.keys(COMMANDS.start.args)), first),
      json
    }
  }
  if (!isCommand(first)) {
    if (rest.length > 0) wrong(`${first} takes nothing more.`, first)
    return first === 'wait' ? { do: 'wait', json } : { do: 'guide' }
  }

  const spec: CommandSpec = COMMANDS[first]
  if (rest.length > 0) {
    if (!spec.first) return wrong(`"${rest[0]}" needs the name of an option before it.`, first)
    const arg = spec.args[spec.first]
    const others = Object.keys(spec.args).filter((name) => name !== spec.first && given[name] === undefined)
    if (rest.length > 1 && others.length > 0) wrong(`${first} takes only its ${spec.first} without a name. "${rest[1]}" needs the name of an option before it, such as --${others.find((name) => spec.args[name].required) ?? others[0]}, or quotes around it and the word before it.`, first)
    if (rest.length > 1) wrong(`${first} takes one ${spec.first}, and "${rest[1]}" came after it. Put quotes around ${arg.type === 'path' ? 'a path' : 'a value'} with spaces.`, first)
    if (given[spec.first] !== undefined) wrong(`${spec.first} is there twice.`, first)
    given[spec.first] = valueOf(spec.first, arg, rest[0], place, first)
  }
  const { wait, ...args } = given
  return { do: 'command', cmd: first, args: checked(first, first === 'start' ? args : given, first), wait: first === 'start' && wait === true, json }
}
