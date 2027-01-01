// The commands as tools of a language model, and what it gives them read as the values they are.
import { checkArgs, COMMAND_NAMES, COMMANDS, isCommand, type Arg, type CommandArgs, type CommandName, type CommandSpec } from '@shared/commands'
import { isRecord } from '../files'

export interface Tool {
  type: 'function'
  function: { name: string; description: string; parameters: { type: 'object'; properties: Record<string, object>; required?: string[] } }
}

/** What the app decides by itself: how much is downloaded stands on the card, and the click is what allows it. */
const OWN: Partial<Record<CommandName, readonly string[]>> = { start: ['download'] }

const isHidden = (cmd: CommandName, name: string, arg: Arg): boolean => arg.type === 'path' || (OWN[cmd]?.includes(name) ?? false)

/** The limits stand in the words. Some servers make a grammar of this, and break on a text with at most 2000 letters. */
function property(arg: Arg): object {
  if (arg.type === 'number') return { type: arg.whole ? 'integer' : 'number', description: `${arg.help}${arg.max >= 1e6 ? '' : ` From ${arg.min} to ${arg.max}.`}` }
  if (arg.type === 'switch') return { type: 'boolean', description: arg.help }
  return { type: 'string', description: arg.help, ...(arg.type === 'choice' && { enum: [...arg.of] }) }
}

function tool(name: CommandName): Tool {
  const spec: CommandSpec = COMMANDS[name]
  const args = Object.entries(spec.args).filter(([key, arg]) => !isHidden(name, key, arg))
  const required = args.filter(([, arg]) => arg.required).map(([key]) => key)
  return { type: 'function', function: { name, description: spec.help, parameters: { type: 'object', properties: Object.fromEntries(args.map(([key, arg]) => [key, property(arg)])), ...(required.length > 0 && { required }) } } }
}

export const TOOLS: readonly Tool[] = COMMAND_NAMES.filter((name) => COMMANDS[name].helper !== 'no').map(tool)

const YES = ['true', 'on', 'yes', '1']
const NO = ['false', 'off', 'no', '0']

/** Small models write numbers and switches as text. What cannot be read stays as it is, and the check says what is wrong. */
function readValue(arg: Arg | undefined, value: unknown): unknown {
  if (typeof value === 'number') return arg?.type === 'text' ? String(value) : arg?.type === 'switch' && (value === 0 || value === 1) ? value === 1 : value
  if (typeof value !== 'string' || !arg) return value
  const word = value.trim().toLowerCase()
  if (arg.type === 'number') return /^[+-]?\d+(\.\d+)?\s*%?$/.test(word) ? Number.parseFloat(word) : value
  if (arg.type === 'switch') return YES.includes(word) ? true : NO.includes(word) ? false : value
  return arg.type === 'choice' ? word : value
}

const isEmpty = (v: unknown): boolean => v === undefined || v === null || v === ''

/** Small models fill in every value there is. What says nothing is taken out: an empty choice, values of a command that takes none, and of
 *  "frame 1, second 0" and the like the one that is only the beginning. Two that disagree are left for the check to refuse. */
function tidy(cmd: CommandName, args: CommandArgs | Record<string, unknown>): Record<string, unknown> {
  const spec: CommandSpec = COMMANDS[cmd]
  if (Object.keys(spec.args).length === 0) return {}
  const left = Object.fromEntries(Object.entries(args).filter(([key, value]) => !(isEmpty(value) && Object.hasOwn(spec.args, key) && spec.args[key].type !== 'text')))
  // Other commands name a box with this, so models call a new one that way too.
  if (cmd === 'add-box' && typeof left.box === 'string') {
    left.name ??= left.box
    delete left.box
  }
  if (!('frame' in left && 'second' in left)) return left
  const { frame, second, ...rest } = left
  return second === 0 ? { ...rest, frame } : frame === 1 || frame === 0 ? { ...rest, second } : left
}

export type Read = { ok: true; cmd: CommandName; args: CommandArgs } | { ok: false; /** A command that is there, but not for the helper. */ cmd: CommandName | null; message: string }

/** What the model asked for. */
export function readCall(name: string, text: string): Read {
  const given = name.trim()
  const cmd = [given, given.replaceAll('_', '-')].find(isCommand)
  const no = (message: string, which: CommandName | null = null): Read => ({ ok: false, cmd: which, message })
  if (!cmd) return no(`There is no tool "${given.slice(0, 40)}". The tools are ${TOOLS.map((t) => t.function.name).join(', ')}.`)
  if (COMMANDS[cmd].helper === 'no') return no('The helper may not do this. The person does it in the window of the app.', cmd)
  let args: unknown
  try {
    args = text.trim() === '' ? {} : JSON.parse(text)
  } catch {
    return no(`The values of ${cmd} are no JSON.`)
  }
  if (args === null) args = {}
  if (!isRecord(args)) return no(`${cmd} needs its values by name.`)
  const spec: CommandSpec = COMMANDS[cmd]
  const own = OWN[cmd] ?? []
  const argOf = (key: string): Arg | undefined => (Object.hasOwn(spec.args, key) ? spec.args[key] : undefined)
  const path = Object.keys(args).find((key) => argOf(key)?.type === 'path')
  if (path) return no(`The helper cannot give ${cmd} a "${path}".`)
  const read = Object.fromEntries(Object.entries(args).filter(([key]) => !own.includes(key)).map(([key, value]) => [key, readValue(argOf(key), value)]))
  const checked = checkArgs(cmd, tidy(cmd, read))
  return checked.ok ? { ok: true, cmd, args: checked.args } : no(checked.message.slice(0, 400))
}
