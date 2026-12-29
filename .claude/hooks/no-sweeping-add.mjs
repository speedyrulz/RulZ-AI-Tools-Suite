// PreToolUse hook: refuses to stage everything at once in this repository (git add -A, git commit -a and the like). Pages in
// wiki/ keep their own line endings, and staging them all has put other apps' pages into a commit (see ship.json).
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { answer, programs, readInput } from './shell.mjs'

/** The checkout of this repository (or a worktree of it) that holds dir, or null. */
function checkout(dir) {
  for (let at = dir; ; at = dirname(at)) {
    if (existsSync(join(at, '.git'))) return existsSync(join(at, '.claude', 'ship.json')) && existsSync(join(at, 'wiki')) ? at : null
    if (dirname(at) === at) return null
  }
}

/** What the command stages in one sweep, or ''. */
export function sweep(command, cwd, powershell = false) {
  let dir = cwd
  for (const { name, args } of programs(command, powershell)) {
    if (['cd', 'pushd', 'set-location'].includes(name)) {
      const to = args.find((a) => !a.startsWith('-'))
      if (to) dir = resolve(dir, to.replace(/^~(?=$|\/)/, homedir()).replace(/^\/([a-z])\//i, (m, d) => (process.platform === 'win32' ? `${d}:/` : m)))
      continue
    }
    if (name !== 'git') continue
    let at = dir
    let i = 0
    for (; i < args.length && args[i].startsWith('-'); i++) {
      if (args[i] === '-C') at = resolve(at, args[++i] ?? '.')
      else if (args[i] === '-c') i++
    }
    const root = checkout(at)
    if (!root) continue
    const verb = args[i]
    const rest = args.slice(i + 1)
    const end = rest.indexOf('--')
    const options = end < 0 ? rest : rest.slice(0, end)
    if (options.includes('--dry-run')) continue
    if (verb === 'commit') {
      // -a alone or in a bundle (-am), but not the text of -m
      for (let k = 0; k < options.length; k++) {
        if (options[k] === '--all' || /^-[a-ln-zA-Z]*a/.test(options[k])) return `git commit ${options[k]}`
        if (/^-[a-zA-Z]*[mFCct]$/.test(options[k]) || ['--message', '--file', '--author', '--date'].includes(options[k])) k++
      }
    } else if (verb === 'add' || verb === 'stage') {
      if (options.some((o) => o === '--dry-run' || /^-[a-zA-Z]*n/.test(o))) continue
      const paths = [...options.filter((o) => !o.startsWith('-')), ...(end < 0 ? [] : rest.slice(end + 1))]
      const all = options.find((o) => /^(-[a-zA-Z]*[Au][a-zA-Z]*|--all|--update)$/.test(o))
      if (all && !paths.length) return `git add ${all}`
      for (const p of paths) {
        const top = p.startsWith(':/')
        const full = resolve(top ? root : at, (top ? p.slice(2) : p).replace(/(^|\/)\*+$/, '$1') || '.')
        if (full === root || full === join(root, 'wiki')) return `git add ${p}`
      }
    }
  }
  return ''
}

if (process.argv[2] === '--hook') {
  const input = await readInput()
  const what = sweep(input.tool_input?.command ?? '', input.cwd ?? process.cwd(), input.tool_name === 'PowerShell')
  if (what) {
    answer('deny', `${what} stages every changed file, wiki pages of other apps included. Stage your own files by name ` +
      '(git add apps/<app> wiki/<Page>.md), then check git diff --cached --stat.')
  }
}
