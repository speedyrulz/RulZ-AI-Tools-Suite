// Splits a Bash or PowerShell command line into the programs it starts, for the hooks next to this file. It looks at what
// is run, not at what is mentioned: text in quotes, here-documents and comments is never taken for a command.

/** The basename in lower case, without .exe/.cmd/.bat. */
export function programName(word = '') {
  return word.split(/[\\/]/).pop().toLowerCase().replace(/\.(exe|cmd|bat)$/, '')
}

/** The simple commands of a command line: [{ words, stdin }]; stdin is the here-document it is given, if any. */
export function split(text, powershell = false) {
  const commands = []
  const nested = []
  let words = []
  let word = null
  let heredocs = []
  let current = { words, stdin: '' }
  const endWord = () => {
    if (word !== null) words.push(word)
    word = null
  }
  const endCommand = () => {
    endWord()
    if (words.length) commands.push(current)
    words = []
    current = { words, stdin: '' }
  }
  // From the character after "$(": the text up to its closing bracket.
  const substitution = (from) => {
    let depth = 1
    let quote = ''
    let i = from
    for (; i < text.length; i++) {
      const c = text[i]
      if (quote) {
        if (c === quote) quote = ''
      } else if (c === "'" || c === '"') quote = c
      else if (c === '(') depth++
      else if (c === ')' && --depth === 0) break
    }
    nested.push(text.slice(from, i))
    return i
  }
  const escape = powershell ? '`' : '\\'
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (powershell && c === '@' && /^@['"]\r?\n/.test(text.slice(i, i + 4))) {
      const end = text.indexOf(`\n${text[i + 1]}@`, i + 2)
      word = (word ?? '') + text.slice(i + 2, end < 0 ? text.length : end)
      i = end < 0 ? text.length : end + 2
    } else if (c === escape) {
      const next = text[++i]
      if (next === '\r' && text[i + 1] === '\n') i++
      else if (next !== '\n' && next !== undefined) word = (word ?? '') + next
    } else if (c === "'") {
      const end = text.indexOf("'", i + 1)
      word = (word ?? '') + text.slice(i + 1, end < 0 ? text.length : end)
      i = end < 0 ? text.length : end
    } else if (c === '"') {
      word ??= ''
      for (i++; i < text.length && text[i] !== '"'; i++) {
        if (text[i] === escape && (powershell || '"\\$`\n'.includes(text[i + 1]))) word += text[++i] ?? ''
        else if (text[i] === '$' && text[i + 1] === '(') i = substitution(i + 2)
        else word += text[i]
      }
    } else if (c === '$' && text[i + 1] === '(') {
      word ??= ''
      i = substitution(i + 2)
    } else if (c === '`') {
      const end = text.indexOf('`', i + 1)
      nested.push(text.slice(i + 1, end < 0 ? text.length : end))
      word ??= ''
      i = end < 0 ? text.length : end
    } else if (c === '#' && word === null) {
      while (i + 1 < text.length && text[i + 1] !== '\n') i++
    } else if (!powershell && c === '<' && text[i + 1] === '<' && text[i + 2] !== '<') {
      const m = /^<<(-?)[ \t]*(?:'([^'\n]+)'|"([^"\n]+)"|\\?([\w.-]+))/.exec(text.slice(i))
      if (!m) continue
      endWord()
      heredocs.push({ to: current, tag: m[2] ?? m[3] ?? m[4], dash: m[1] === '-' })
      i += m[0].length - 1
    } else if (c === '\n') {
      endCommand()
      for (const h of heredocs) {
        const lines = []
        while (i < text.length) {
          const end = text.indexOf('\n', i + 1)
          const line = text.slice(i + 1, end < 0 ? text.length : end).replace(/\r$/, '')
          i = end < 0 ? text.length : end
          if ((h.dash ? line.replace(/^\t+/, '') : line) === h.tag) break
          lines.push(line)
        }
        h.to.stdin = lines.join('\n')
      }
      heredocs = []
    } else if (c === '&' && (text[i - 1] === '>' || text[i + 1] === '>')) {
      word = (word ?? '') + c // 2>&1, &>file
    } else if (';|&(){}'.includes(c)) {
      if ((c === '{' || c === '}') && word !== null) word += c
      else endCommand()
    } else if (/\s/.test(c)) endWord()
    else word = (word ?? '') + c
  }
  endCommand()
  for (const inner of nested) commands.push(...split(inner, powershell))
  return commands
}

const WRAPPERS = new Set(['sudo', 'nohup', 'env', 'time', 'timeout', 'nice', 'ionice', 'setsid', 'stdbuf', 'exec', 'command', 'xargs',
  'uv', 'uvx', 'poetry', 'conda', 'mamba', 'winpty', 'start', 'start-process', 'if', 'then', 'else', 'do', 'while', 'until', '!'])
const SHELLS = new Set(['bash', 'sh', 'zsh', 'dash', 'cmd', 'powershell', 'pwsh', 'wsl'])
const PYTHON = /^(python[\d.]*w?|py)$/
const isProgram = (w) => PYTHON.test(programName(w)) || SHELLS.has(programName(w)) ||
  ['vastai', 'curl', 'wget', 'accelerate', 'torchrun', 'deepspeed', 'git', 'ssh'].includes(programName(w))

/**
 * Every program a command line starts, wrappers (sudo, timeout, uv run ...) taken off, and those handed to another shell or
 * over ssh included: [{ name, args, stdin, words }].
 */
export function programs(text, powershell = false, depth = 0) {
  const out = []
  if (depth > 5) return out
  const again = (inner, ps = false) => out.push(...programs(inner, ps, depth + 1))
  for (const { words: all, stdin } of split(text, powershell)) {
    let words = all
    while (words.length && /^\w+\+?=/.test(words[0])) words = words.slice(1)
    if (words.length && WRAPPERS.has(programName(words[0]))) {
      if (programName(words[0]) === 'start-process') words = words.flatMap((w) => w.split(/[\s,]+/)).filter(Boolean)
      const at = words.findIndex((w, i) => i > 0 && isProgram(w))
      if (at > 0) words = words.slice(at)
    }
    if (!words.length) continue
    const name = programName(words[0])
    const args = words.slice(1)
    if (SHELLS.has(name)) {
      const ps = name === 'powershell' || name === 'pwsh'
      const at = args.findIndex((a) => (ps ? /^[-/]c(ommand)?$/i : name === 'cmd' ? /^\/[ck]$/i : /^-\w*c$/).test(a))
      if (at >= 0) again(ps || name === 'cmd' ? args.slice(at + 1).join(' ') : args[at + 1] ?? '', ps)
      else if (name === 'wsl') again(args.filter((a, i) => i > 0 || !a.startsWith('-')).join(' '))
      if (stdin) again(stdin, ps)
    } else if (name === 'ssh') {
      let i = 0
      while (i < args.length && args[i].startsWith('-')) i += /^-[bcDEeFIiJLlmOopQRSWw]$/.test(args[i]) ? 2 : 1
      again(args.slice(i + 1).join(' '))
      if (stdin) again(stdin)
    }
    out.push({ name, args, stdin, words })
  }
  return out
}

/** What a python command runs: { module | script | code, args }, or null when it is no python command. */
export function pythonRun({ name, args, stdin, words }) {
  if (!PYTHON.test(name) && !(words[0].startsWith('$') && args.some((a) => a === '-m' || a.endsWith('.py')))) {
    return name.endsWith('.py') ? { script: words[0], args } : null
  }
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '-m') return { module: args[i + 1] ?? '', args: args.slice(i + 2) }
    if (args[i] === '-c') return { code: args[i + 1] ?? '', args: args.slice(i + 2) }
    if (args[i] === '-X' || args[i] === '-W') i++
    else if (args[i] === '-') break
    else if (!args[i].startsWith('-')) return { script: args[i], args: args.slice(i + 1) }
  }
  return { code: stdin, args: [] }
}

/** The hook's input from stdin. */
export async function readInput() {
  let text = ''
  for await (const chunk of process.stdin.setEncoding('utf8')) text += chunk
  return JSON.parse(text)
}

/** Answers a PreToolUse event: 'ask' or 'deny', with the reason. */
export function answer(permissionDecision, permissionDecisionReason) {
  process.stdout.write(JSON.stringify({ hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision, permissionDecisionReason } }))
}
