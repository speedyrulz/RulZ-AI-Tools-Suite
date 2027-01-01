// The help, made from the list of commands, and the page for an AI agent.
import { COMMAND_NAMES, COMMANDS, isCommand, type Arg, type CommandSpec } from '@shared/commands'
import { optionsOf } from './arguments'

const WIDTH = 100

/** Breaks a text at spaces and sets it in. */
function wrap(text: string, indent: number, first = ' '.repeat(indent)): string {
  const lines: string[] = []
  let line = first
  let empty = true
  for (const word of text.split(' ')) {
    if (!empty && line.length + 1 + word.length > WIDTH) {
      lines.push(line)
      line = ' '.repeat(indent)
      empty = true
    }
    line += empty ? word : ` ${word}`
    empty = false
  }
  return [...lines, line].join('\n')
}

const EXTRA_HELP: Record<string, string> = {
  render: 'Opens each file, sets what is named, renders it and waits, one after the other. It goes on after one that failed, unless the reason counts for all of them, and prints the finished files.',
  wait: 'Waits for the render that runs and prints its files. Right after a render it prints that one.',
  guide: 'One page for an AI agent that uses this program.',
  help: 'This list, or what one command takes: rulz-upscale help add-box.'
}

const row = (name: string, text: string): string => wrap(text, 16, `  ${name.padEnd(14)}`)

const CTRL_C = 'Ctrl+C while it waits only ends the waiting: the render goes on in the app, and no further file is started.'

const EXITS = 'Exit codes: 0 fine, 1 the app said no or a render failed, 2 the command was written wrong, 3 the app could not be reached, 130 Ctrl+C while waiting.'

export function helpForAll(): string {
  return [
    'RulZ Video Upscaler from the command line. It works in the open app, and starts it minimized when it does not run.',
    '',
    'Usage: rulz-upscale COMMAND [options]',
    '       rulz-upscale COMMAND --help',
    '',
    'Render files:',
    row('render', EXTRA_HELP.render),
    row('wait', EXTRA_HELP.wait),
    '',
    'Commands:',
    ...COMMAND_NAMES.map((name) => row(name, COMMANDS[name].help)),
    '',
    'More:',
    row('guide', EXTRA_HELP.guide),
    row('help', EXTRA_HELP.help),
    row('--json', 'With every command: the whole answer as one line of JSON.'),
    row('--version', 'The version of this program.'),
    '',
    wrap(EXITS, 0),
    ''
  ].join('\n')
}

function valueText(name: string, arg: Arg): string {
  switch (arg.type) {
    case 'number':
      return `--${name} N`
    case 'text':
      return `--${name} TEXT`
    case 'path':
      return `--${name} PATH`
    case 'choice':
      return `--${name} ${arg.of.join('|')}`
    default:
      return name === 'on' ? '--on | --off' : `--${name} | --no-${name}`
  }
}

const limits = (arg: Arg): string => (arg.type === 'number' ? ` From ${arg.min} to ${arg.max}.` : '')

export function helpFor(name: string): string {
  const spec: CommandSpec | null = isCommand(name) ? COMMANDS[name] : null
  const options = Object.entries(optionsOf(name))
  const first = spec?.first
  const needed = options.filter(([n, a]) => a.required && n !== first).map(([n, a]) => (a.type === 'switch' ? `(${valueText(n, a)})` : valueText(n, a)))
  const usage = ['Usage: rulz-upscale', name, ...(name === 'render' ? ['FILE...'] : name === 'help' ? ['[COMMAND]'] : first ? [first.toUpperCase()] : []), ...needed, ...(options.some(([n, a]) => !a.required && n !== first) ? ['[options]'] : []), '[--json]']
  if (name === 'guide' || name === 'help') usage.pop()
  return [
    usage.join(' '),
    '',
    wrap(spec?.help ?? EXTRA_HELP[name], 0),
    ...(options.length > 0 ? [''] : []),
    ...options.flatMap(([n, a]) => [`  ${n === first ? `${n.toUpperCase()}, or ${valueText(n, a)}` : valueText(n, a)}`, wrap(`${a.help}${limits(a)}${a.required ? ' Needed.' : ''}`, 6)]),
    ...(name === 'render' ? ['', wrap('FILE can be a video, a picture, a project or a pattern such as *.mp4. What is not named stays as the app saved it for that file, boxes too. A file that is new to the app begins with the mode, speed, size and save used last.', 0)] : []),
    ...(name === 'render' || name === 'wait' || name === 'start' ? ['', wrap(CTRL_C, 0)] : []),
    ''
  ].join('\n')
}

/** `program`: how this program is called, with its folder when it is installed. */
export function guide(program: string): string {
  return `RulZ Video Upscaler: guide for an AI agent

The app makes videos and pictures bigger and sharper on this PC's NVIDIA card. This program works in the open app. When
it does not run, it is started minimized. The person sees every change and can undo it.

Call it as: ${program}
Below it is only called rulz-upscale.

Before a render
- A render keeps the graphics card busy for minutes up to hours. Ask the person before start or render.
- Licenses are agreed to in the window only, never here. When the answer names one, ask the person to do it there.
- Missing models are not downloaded by themselves, because that can be many GB. start then says how much it is. Ask the
  person, then add --download.
- open closes the file that is open in the window. Look at status first: someone may be working in it.

Work on one file
1. rulz-upscale status                         is the engine ready, does a render run?
2. rulz-upscale open "C:\\clips\\a.mp4"           waits until the shots are found
3. rulz-upscale show                           settings, shots, boxes, and the problem if it cannot start
4. rulz-upscale set --mode upscale --size fullhd --speed fast
5. rulz-upscale faces --second 2               places of faces, ready for add-box
6. rulz-upscale add-box --x 40 --y 30 --width 20 --second 2 --follow
7. rulz-upscale start --wait                   prints the finished files, one path per line
Made a mistake? rulz-upscale undo.

Many files with the same settings
  rulz-upscale render a.mp4 b.mp4 --mode upscale --out D:\\done
When someone opens another file in the app or stops the render, the row ends. A project file that is rendered again after
its setup was changed, also by --skin or --size, needs --replace.

Places
- x and y are the middle of a box in percent of the picture: x 0 is left, x 100 right, y 0 the top, y 100 the bottom.
- width is in percent of the picture's width. A box is always 16:9. For a face take about 3 times its own width.
- Frames and shots are counted from 1. Give --frame or --second, not both. Decimals have a point: 12.5

Answers
- Results are on stdout, one path per line. Progress and messages are on stderr.
- Use --json when a path can have letters outside of plain English, such as umlauts. The plain lines are UTF-8,
  and cmd and Windows PowerShell read them as something else.
- --json prints the whole answer on stdout: {"ok":true,"value":...} or {"ok":false,"message":"..."}. render prints one
  such line per file and a last one with the numbers of done, failed and notStarted.
- Exit codes: 0 fine, 1 the app said no or a render failed, 2 written wrong, 3 the app could not be reached.
- The message says what to do. Do not repeat the same command without a change.

Long renders
- start without --wait comes back when the render has begun. The first start after the app was opened looks for the models
  before that, which can take minutes. With --download it does not look.
- When your tool ends start meanwhile, the app goes on, and the render begins later. So do not start again: look at status
  ("about to begin"), or use wait. Both may be called as often as you like. stop ends it, also before it has begun.
- When wait is ended from outside, the render goes on. Only stop stops it. Finished parts are kept.

Every command: rulz-upscale --help. One of them: rulz-upscale add-box --help
`
}
