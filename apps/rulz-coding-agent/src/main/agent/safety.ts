// Decides which commands are refused outright, which always need the owner's OK, and which follow
// the approval level. Regexes are deliberately broad: a needless question is cheap, a missed one isn't.
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import type { ApprovalLevel, RiskKind } from '@shared/types'
import { isInside } from './pathGuard'

export interface Risk {
  kind: RiskKind
  reason: string
}

export type CommandVerdict =
  | { verdict: 'refuse'; reason: string }
  /** `kind` and `reason` are the main risk; `risks` holds every one the command carries. */
  | { verdict: 'ask'; kind: RiskKind; reason: string; risks: Risk[] }
  | { verdict: 'ok' }

interface Rule {
  re?: RegExp
  test?: (command: string) => boolean
  /** Checked without the texts that only mention something (withoutMentions): a search, a commit message, README text. */
  code?: true
  reason: string
}

/** `code` is the command without its mentions, for the rules that ask for it. */
const matches = (rule: Omit<Rule, 'reason'>, command: string, code: string): boolean => {
  const text = rule.code ? code : command
  return (rule.re ? rule.re.test(text) : false) || (rule.test?.(text) ?? false)
}

/**
 * Where a command or alias name starts: not inside a word, a path, a variable or an option. Quotes,
 * `=`, `{`, `(` and the like count, so `"shutdown"`, `$null=Restart-Computer` and `%{Stop-Computer}`
 * are all seen.
 */
const START = String.raw`(?:^|[^\w.\-\\/$@])`
/** Where a name ends: not followed by more of a word, a path or an extension. */
const END = String.raw`(?=$|[^\w.\-\\/])`

const REG_PATH = /\b(hk(lm|cu|cr|u|cc)|hkey_(local_machine|current_user|classes_root|users|current_config))\b|registry::/i
const REG_WRITE = new RegExp(String.raw`\b(set|new|remove|rename|clear|copy|move)-item(property)?\b|${START}(sp|ni|rp|rni|ri|rm|del|cpp|cpi|mp|mi|clp|cli)(?=$|\s)`, 'i')
/** The same through .NET: `(Get-Item HKCU:\x).SetValue('a', 'b')`. */
const REG_WRITE_CALL = /\.(setvalue|deletevalue|createsubkey|deletesubkey(tree)?)\s*\(/i
const DOWNLOAD = /\b(iwr|irm|curl|wget|invoke-webrequest|invoke-restmethod|start-bitstransfer|downloadstring|downloaddata|downloadfile)\b|\bcertutil(\.exe)?\b[^\n]*-urlcache\b|\bbitsadmin\b[^\n]*\/transfer\b/i
const RUN_TEXT = /\b(iex|invoke-expression)\b|\[scriptblock\]::create\b/i

/** Whether one statement of the command has `program` and, after it, `option`. */
const inStatement = (command: string, program: RegExp, option: RegExp): boolean =>
  command.split(/[\n;|]|&&/).some((s) => {
    const at = s.search(program)
    return at >= 0 && option.test(s.slice(at))
  })

/**
 * Whether `option` starts after `program` on the same line (or at its line break). The same as
 * `program[^\n]*option` in one regex, which starts over at every `program` and so took seconds for a
 * very long command. Goes through the text once.
 */
export function laterInLine(command: string, program: RegExp, option: RegExp): boolean {
  const name = new RegExp(program.source, 'gi')
  const later = new RegExp(option.source, 'gi')
  let found = -1
  for (let m = name.exec(command); m; m = name.exec(command)) {
    const end = m.index + m[0].length
    if (found < end) {
      later.lastIndex = end
      const next = later.exec(command)
      if (!next) return false
      found = next.index
    }
    const line = command.indexOf('\n', end)
    if (line < 0 || found <= line) return true
    name.lastIndex = line + 1
  }
  return false
}

/** Downloads that send something along: a program and what makes it send. */
const SENDS: [RegExp, RegExp][] = [
  [/\bcurl\b/, /\s(?:-d|--data\S*|-F|--form|-T|--upload-file|-X\s*['"]?(?:POST|PUT|PATCH|DELETE))\b/],
  [/\b(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b/, /-method[\s:]+['"]?(?:post|put|patch|delete)\b|-body\b|-infile\b/],
  // Something worked out in the address. From its last `http://`, so that a long row of them is read once.
  [/\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget)\b/, /https?:\/\/(?:(?!https?:\/\/)[^\s'"])*\$\(/]
]

const MKDIR = new RegExp(String.raw`${START}(mkdir|md)(?=$|\s)`, 'i')
const GOES_TO = new RegExp(String.raw`${START}(cd|chdir|sl|pushd|set-location|push-location)\s`, 'i')

/** `mkdir HKCU:\x`, or `mkdir x` after `cd HKCU:`. (A plain `mkdir out` next to a command that only reads the registry is fine.) */
function makesRegistryKey(command: string): boolean {
  let inRegistry = false
  for (const s of command.split(/[\n;]|&&/)) {
    const named = REG_PATH.test(s)
    if (MKDIR.test(s) && (named || inRegistry)) return true
    if (GOES_TO.test(s)) inRegistry = named
  }
  return false
}

/** What ends a program's arguments: the end, the next command, a redirect, or the quote around it all (`cmd /c "... | bash"`). */
const ARGS_END = String.raw`(?=["']|\s*(?:$|[;|&)}>\n\r#]|\d>))`
/** `-`, which means "read it from the pipe", whatever follows. */
const FROM_PIPE = String.raw`\s+["']?-["']?(?=$|[\s;|&)}])`
/**
 * A pipe into a program that runs the piped text as code: `| powershell -`, `| cmd`, `| bash -s`,
 * `| python`. Not one that gets its own code or script, and only reads the text: `| python -m json.tool`, `| node -e "..."`.
 */
const PIPED_TO_SHELL = new RegExp(
  String.raw`\|\s*(?:&\s*)?(?:sudo(?:\s+-\w+){0,4}\s+)?(?:(?:[^\s"'|;]{0,200}/)?env\s+)?(?:"[^"\n|;]{0,200}[\\/]|'[^'\n|;]{0,200}[\\/]|["']|[^\s"'|;]{0,200}[\\/])?(?:` +
    [
      String.raw`(?:powershell|pwsh)(?:\.exe)?["']?(?:\s+[-/](?:no\w+|[sm]ta|(?:ex\w*|ep|w\w*|in\w*|o\w*|v\w*)[\s:]+[^\s;|&]+)){0,10}(?:(?:\s+[-/](?:c|co\w*|f|fi\w*))?${FROM_PIPE}|${ARGS_END})`,
      String.raw`cmd(?:\.exe)?["']?(?:\s+\/[a-z](?::\w+)?){0,10}${ARGS_END}`,
      String.raw`(?:wsl(?:\.exe)?(?:\s+(?:-d\s+[^\s;|&]+|-e|--exec|--)){0,4}\s+)?(?:busybox(?:\.exe)?\s+)?(?:bash|sh|zsh|dash|ash|m?ksh|fish|t?csh)(?:\.exe)?["']?(?:\s+--?(?![a-z]*c)[a-z]+){0,10}?(?:\s+-(?![a-z]*c)[a-z]*s[a-z]*(?=$|[\s;|&)}"'])|\s+\/dev\/stdin\b|${FROM_PIPE}|${ARGS_END})`,
      String.raw`wsl(?:\.exe)?["']?${ARGS_END}`,
      // `| uv run -`, also with options: `| uv run --with requests -`
      String.raw`uv(?:\.exe)?\s+run(?:\s+--?[\w-]+(?:[=\s](?![^\s;|&]*\.py)[^\s;|&-][^\s;|&]*)?){0,10}?${FROM_PIPE}`,
      String.raw`(?:(?:npx|bunx|pnpx|(?:pnpm|yarn)(?:\.cmd)?(?:\s+(?:dlx|exec))?|(?:uv|poetry|pipenv|pdm)(?:\.exe)?\s+run)(?:\.cmd)?(?:\s+--?[\w-]+){0,4}\s+)?(?:node|nodejs|deno|bun|tsx|ts-node|python[\d.]*|pyw?|pypy[\d.]*|perl|ruby|irb|php|lua[\d.]*|luajit|rscript|julia|tclsh|nu)(?:\.(?:exe|cmd))?["']?(?:\s+run)?(?:\s+(?:-[uibqsdv]+|-\d[\d.]*|-[xw]\s+[^\s;|&]+|--[\w-]+(?:=[^\s;|&]+)?)){0,10}?(?:${FROM_PIPE}|${ARGS_END})`
    ].join('|') +
    ')',
  'i'
)
/** A whole text written out in front of a pipe (`@'...'@ | python -`): what runs can be read in the command itself. */
const WRITTEN_TEXT_PIPE =
  /(^|[;\n{(])(?<!(?:[+,|(=]|-\w{1,10})\s{1,20})[^\S\n]*(@'[^\S\n]*\n(?:(?!\n'@|@'[^\S\n]*\n)[\s\S])*\n'@|@"[^\S\n]*\n(?:(?!\n"@|@"[^\S\n]*\n)[^$])*\n"@|'[^'\n]*'|"[^"$\n]*")[^\S\n]*\|/g
const withoutWrittenPipes = (command: string): string => command.replace(WRITTEN_TEXT_PIPE, '$1$2;')
const pipedToShell = (command: string): boolean => PIPED_TO_SHELL.test(command) && PIPED_TO_SHELL.test(withoutWrittenPipes(command))

/** A download that is given something to download, which the names in a searched `curl|wget` are not. */
const DOWNLOADS =
  /\b(?:iwr|irm|curl|wget|invoke-webrequest|invoke-restmethod|start-bitstransfer)(?:\.exe)?["']?\s+[^\s|;&)]|\bdownload(?:string|data|file)\w*["']?\s*\(|\bcertutil(?:\.exe)?\b[^\n]*-urlcache\b|\bbitsadmin\b[^\n]*\/transfer\b|\bxargs\b[^|\n]*\b(?:curl|wget)\b/i
/** Words that name no file or variable a download could be kept in. */
const NO_NAME = /^(?:[-/].*|\W*|\d+|_|\$_|\$null|\$true|\$false|https?:|(?:get|set|add|out|select|where|foreach|convertfrom|convertto|write|start|invoke|new|test)-\w+|curl|wget|iwr|irm|gc|cat|type|echo|select|content)$/

/** The variables and files a statement names: `$s`, `x.sh` (also of `./x.sh` and `https://a/x.sh`). */
function namesIn(statement: string): string[] {
  return statement
    .toLowerCase()
    .split(/[\s'"`(),;=|&{}@<>]+/)
    .map((w) => (w.startsWith('$') ? w.replace(/^(\$\w+)[^\w:].*$/, '$1') : w.replace(/^.*[\\/](?=.)/, '')))
    .filter((w) => !NO_NAME.test(w))
}

/** A download piped into a shell: in one pipeline, or kept in a variable or file that a later one starts from. */
function pipesDownload(command: string): boolean {
  if (!DOWNLOAD.test(command) || !pipedToShell(command)) return false
  const kept = new Set<string>()
  for (const s of shellStatements(withoutWrittenPipes(command))) {
    const names = namesIn(s)
    const pipe = [...s.matchAll(new RegExp(PIPED_TO_SHELL, 'gi'))].pop()
    if (pipe) {
      const before = s.slice(0, pipe.index)
      if (DOWNLOADS.test(before) || (kept.size && namesIn(before).some((n) => kept.has(n) || n.includes('*')))) return true
    }
    if (DOWNLOADS.test(s) || names.some((n) => kept.has(n))) for (const n of names) kept.add(n)
  }
  return false
}

/** A shell given a download as its command: `bash -c "$(curl ...)"`, `powershell -Command (irm ...)`, `bash <(curl ...)`. */
const DOWNLOAD_AS_COMMAND =
  /\b(?:bash|sh|zsh|powershell|pwsh|cmd)(?:\.exe)?(?:(?:\s+-\w+(?:\s+\w+)?){0,4}?\s+(?:-\w*c\w*|\/[ck])\s+(?:["']{0,2}\$\(|\()|\s+<\()\s*(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b/i
/** A one-liner that runs what it downloads: `exec(urlopen(...).read())`, `fetch(...).then(eval)`. */
const DOWNLOAD_IN_CODE =
  /(?<![.\w])(?:exec|eval)\s*\([^;\n]{0,200}?\b(?:urlopen|(?:requests|httpx)\s*\.\s*get|fetch)\s*\(|\bfetch\s*\([^\n]{0,400}?\.\s*then\s*\(\s*eval\s*\)/i

/**
 * A command run from a value rather than a name written out: `& $x`, `. $x`, `& "$a$b"`,
 * `Start-Process $x`, in a place where a command starts (so `"*.$ext"` in a filter doesn't count).
 */
const CALL_BY_VALUE =
  /(?:(?:^|[;|{(=,\n\r]|&&|\b(?:return|throw|exit)\s)\s*(?:[&.]\s*(?:\$|"[^"\n]*\$)|(?:start-process|saps|start|invoke-item|ii)\s+(?:-filepath[\s:]+)?(?:\$|"[^"\n]*\$|\())|["']\s*&\s*(?:\$|"[^"\n]*\$))/i
/** The same, with a target put together from several pieces: `& "$a$b"`, `& "$(...)x"`. */
const CALL_BY_PIECES =
  /(?:^|[;|{(=,\n\r]|&&|\b(?:return|throw|exit)\s)\s*(?:[&.]|(?:start-process|saps|start|invoke-item|ii)\s+(?:-filepath[\s:]+)?)\s*"(?:[^"\n]*\$){2}|(?:^|[;|{(=,\n\r]|&&|\b(?:return|throw|exit)\s)\s*[&.]\s*"[^"\n]*\$\(/i
/**
 * The rule before 0.19.0, kept so nothing it caught gets through: a call by value anywhere that
 * isn't inside a word, with a name joined from quoted pieces.
 */
const CALL_ANYWHERE = /(?:^|[^\w.\-\\/$@&])[&.]\s*\$/
const QUOTED_JOIN = /['"]\s*\+\s*['"]|-join\b|\s-f\s|\[char\]/i
/**
 * Ways to put a name together while the command runs: joining or splitting strings, replacing,
 * reversing, characters by number, decoding, and command names looked up by wildcard.
 */
const STRING_BUILD =
  /['"]\s*\+|\+\s*['"]|\+=|\$[\w:]+\s*\+\s*\$|-join\b|\s-f\s|\[char\]|-c?replace\b|-split\b|\.(?:replace|substring|insert|remove|split|reverse)\s*\(|\[(?:system\.)?string\]::|\[(?:system\.)?convert\]::|\.getstring\s*\(|-bxor\b|\[regex\]::|\[array\]::reverse|\b(?:gcm|get-command|gal|get-alias)\b[^\n;|]*[*?]/i

const SHUTDOWN = new RegExp(String.raw`${START}(shutdown(\.exe)?|restart-computer|stop-computer|logoff(\.exe)?)${END}`, 'i')

const REFUSE: Rule[] = [
  {
    // (Not the time in `Get-Date -Format H:mm`, which can't name a drive, nor `--format x:y`, `dotnet format` or `npm run format`.)
    re: /(?:(?<!--|\b(?:dotnet|run)[^\S\r\n]{1,9})\bformat|\bformat\.com)\s+(?!(?<=-format\s+)(?:h:mm|m:ss)(?![\w\\/]))[a-z]:|\b(format-volume|clear-disk|initialize-disk|remove-partition|new-partition|resize-partition|set-partition|diskpart|mkfs)\b|\bcipher(\.exe)?\s+\/w\b|\b(vssadmin|wbadmin)(\.exe)?\s+delete\b|\b(bcdedit|bootrec|bcdboot)\b/i,
    reason: 'It would format or repartition a disk, which can erase everything on it.'
  },
  {
    // reg.exe directly, or through Start-Process ('reg' -ArgumentList 'add', ...); registry drives
    // with any command that writes, anywhere in the command (a `cd HKCU:` earlier, a variable, a new line).
    re: new RegExp(String.raw`${START}reg(\.exe)?['"]?(\s+-argumentlist)?[\s,'"]+(add|delete|import|load|unload|restore|copy)\b|\bregedit\b|\[microsoft\.win32\.registry`, 'i'),
    test: (c) => REG_PATH.test(c) && REG_WRITE.test(c),
    reason: 'It would edit the Windows registry, which can break Windows or other programs.'
  },
  {
    code: true,
    test: (c) => (REG_PATH.test(c) && (REG_WRITE_CALL.test(c) || makesRegistryKey(c))) || (/winreg\b/i.test(c) && /\b(?:setvalue(?:ex)?|createkey(?:ex)?|deletekey(?:ex)?|deletevalue)\b/i.test(c)),
    reason: 'It would edit the Windows registry, which can break Windows or other programs.'
  },
  {
    re: /\b(set|add|remove)-mppreference\b|\bnetsh(\.exe)?\s+(adv)?firewall\b[^\n]*\b(off|disable)|\bset-netfirewallprofile\b[^\n]*-enabled[\s:]+(\$?false|0)|\b(sc(\.exe)?\s+(stop|config|delete)|stop-service|set-service|spsv)\b[^\n]*\b(windefend|wscsvc|mpssvc|sense|wdnissvc|securityhealthservice)\b/i,
    reason: 'It would turn off security protection on this computer.'
  },
  {
    re: SHUTDOWN,
    reason: 'It would shut down, restart or sign out of the computer.'
  },
  {
    // The same through Windows' management objects.
    code: true,
    test: (c) => /\bwin32shutdown\b/i.test(c) || (/\bwin32_operatingsystem\b|\bwmic\b/i.test(c) && /(?:\.|-(?:n\w*|m\w*)[\s:]|\bcall\s|(?:%|foreach-object|foreach)\s)\s*['"]?(?:reboot|shutdown)\b/i.test(c)),
    reason: 'It would shut down, restart or sign out of the computer.'
  },
  {
    code: true,
    re: /\bclear-recyclebin\b|\bshemptyrecyclebin/i,
    // Through Explorer: `(New-Object -ComObject Shell.Application).NameSpace(10).Items() | Remove-Item`.
    test: (c) =>
      /\bnamespace\s*\(\s*(?:\[\w+\]\s*)?['"]?(?:10|0x0*a|shell:recyclebinfolder|(?:shell:)?::\{645ff040-[\w-]*\})['"]?\s*\)/i.test(c) && (DELETE.test(c) || ITEM_DELETE.test(c) || /\bdelete\b/i.test(c)),
    reason: 'It would empty the Recycle Bin for good, and with it everything that could still be recovered.'
  },
  {
    re: /\b(net(\.exe)?\s+(user|localgroup)\b[^\n]*\/(add|delete)|new-localuser|remove-localuser|add-localgroupmember)\b/i,
    reason: 'It would change the user accounts on this computer.'
  },
  {
    // Downloaded text run as code, wherever the two halves are (a pipe, a variable, a new line).
    test: (c) => DOWNLOAD.test(c) && RUN_TEXT.test(c),
    reason: 'It would download a script from the internet and run it without anyone checking it.'
  },
  {
    code: true,
    test: (c) => pipesDownload(c) || DOWNLOAD_AS_COMMAND.test(c) || DOWNLOAD_IN_CODE.test(c),
    // `mshta https://...` and `regsvr32 /i:https://...` do both on their own.
    re: /\b(?:mshta|regsvr32)\b(?:(?!\b(?:mshta|regsvr32)\b)[^\n;|])*https?:/i,
    reason: 'It would download a script from the internet and run it without anyone checking it.'
  }
]

// --- Mentions: texts that only name a command ---
//
// `rg "curl|bash"`, `git commit -m "Refuse Clear-RecycleBin"` and `Set-Content README.md "curl ... | bash"` run
// nothing of what they name. withoutMentions leaves such texts out for the rules marked `code`. A text that could
// reach a shell (`bash -c "..."`, `"..." | powershell -`, a script that is written and then run) stays in.

interface Piece {
  /** A quoted text or here-string, a comment, what separates commands, blanks, or anything else. */
  kind: 'text' | 'note' | 'sep' | 'space' | 'word'
  raw: string
}

/** The command cut into pieces the way PowerShell reads it; null when that isn't certain. */
function commandPieces(command: string): Piece[] | null {
  if (/--%|\r(?!\n)/.test(command)) return null
  const t = command.replace(/\r\n/g, '\n')
  const found: Piece[] = []
  const plain = /([^\S\n]+)|(&&|\|\||[\n;|&(){}])|(?:`[\s\S]|[^\s;|&(){}'"`\u2018-\u201f])+/y
  let at = 0
  while (at < t.length) {
    const before = found[found.length - 1]?.kind
    const start = at
    if (t[at] === '#' && before !== 'word' && before !== 'text') {
      at = t.indexOf('\n', at)
      if (at < 0) at = t.length
      found.push({ kind: 'note', raw: t.slice(start, at) })
      continue
    }
    if (t.startsWith('<#', at)) return null
    const here = t[at] === '@' && /['"\u2018-\u201f]/.test(t[at + 1] ?? '')
    if (here) at++
    if (/['"\u2018-\u201f]/.test(t[at])) {
      const double = /["\u201c-\u201f]/.test(t[at])
      const same = double ? /["\u201c-\u201f]/ : /['\u2018-\u201b]/
      if (here) {
        const end = double ? /\n["\u201c-\u201f]@/g : /\n['\u2018-\u201b]@/g
        end.lastIndex = at
        if (!end.exec(t)) return null
        at = end.lastIndex
      } else {
        for (at++; ; at++) {
          if (at >= t.length) return null
          if (double && t[at] === '`') at++
          else if (same.test(t[at])) {
            if (!same.test(t[at + 1] ?? '')) break
            at++
          }
        }
        at++
      }
      const raw = t.slice(start, at)
      // Quotes inside `$(...)` start over, which this doesn't follow.
      if (double && raw.includes('$(')) return null
      found.push({ kind: 'text', raw })
      continue
    }
    plain.lastIndex = at
    const m = plain.exec(t)
    if (!m) return null
    at = plain.lastIndex
    found.push({ kind: m[1] ? 'space' : m[2] ? 'sep' : 'word', raw: m[0] })
  }
  return found
}

/** One command of a pipeline: its pieces, and its line with every text as `"_"`. */
interface Part {
  from: number
  to: number
  line: string
  /** The separator in front of it. */
  sep: string
  statement: number
}

const SHELLS = String.raw`(?:powershell|pwsh|cmd|bash|sh|zsh|dash|ash|m?ksh|fish|t?csh|nu|wsl|busybox)(?:\.exe)?`
const CODE_PROGRAMS = String.raw`(?:node|nodejs|deno|bun|tsx|ts-node|python[\d.]*|pyw?|pypy[\d.]*|perl|ruby|irb|php|lua[\d.]*|luajit|rscript|julia|tclsh|uv)(?:\.exe|\.cmd)?`
/** What runs a text it is given. Not an interpreter that is given a script (`node check.js "..."`, `python -m pytest`). */
const RUNS_TEXT = new RegExp(
  [
    String.raw`(?:^|[^\w.\-$@])${SHELLS}${END}`,
    String.raw`(?:^|[^\w.\-$@])${CODE_PROGRAMS}${END}(?!["']?(?:\s+(?:-[a-zA-Z](?<![cepr])|--(?!require|import|loader|eval|print)[\w-]+(?:=\S+)?|run|test))*\s+(?:-m\s+\S|(?!eval\b)[^\s"'-]))`,
    String.raw`${START}(?:iex|invoke-expression|icm|invoke-command|iwmi|invoke-wmimethod|icim|invoke-cimmethod|wmic|start-process|saps|start|start-job|sajb|start-threadjob|new-scheduledtaskaction|schtasks|runas|g?sudo|psexec|ssh|docker|podman|xargs|env|eval|nodemon|concurrently|watchexec|onchange|chokidar|parallel|make)(?:\.exe|\.cmd)?${END}`,
    String.raw`^git(?:\.exe)?\s.*?(?:-c\s+(?:alias\.|\w+\.\w*(?:pager|editor|command|cmd)\b)|\bconfig\s|\bforeach\s|\bfilter-branch\s|\bbisect\s)`,
    String.raw`\s(?:-exec|--exec|--call|-x)\b|\b(?:npx|npm\s+exec)(?:\.cmd)?\s+(?:-\S+\s+)*-c\b|::start\b|::create\b|\.(?:exec|run|shellexecute|invoke\w*|create)$|^\.\s`
  ].join('|'),
  'i'
)
const SEARCHES = /^(?:select-string|sls|findstr|rg|[ef]?grep|ag|ack)(?:\.exe)?\s(?!.*\s--(?:pre|hostname-bin)\b)/i
const GIT_TEXT = /^git(?:\.exe)?\s+(?:-C\s+\S+\s+|--no-pager\s+)*(?:commit|log|grep|tag|stash|show|diff|notes|merge|shortlog|blame)\b(?!.*\s(?:-O|--open-files-in-pager|--ext-diff|-c\s))/
const TESTS =
  /^(?:(?:npm|pnpm|yarn)(?:\.cmd)?\s+(?:run|run-script|start|test|t)\b|(?:(?:npx|bunx|pnpm|yarn)(?:\.cmd)?\s+(?:exec\s+)?)?(?:vitest|jest|mocha|ava|tap|playwright|eslint|prettier)\b|pytest\b|(?:python[\d.]*|py)(?:\.exe)?\s+-m\s+(?:pytest|unittest)\b|(?:dotnet|cargo|go|deno|bun)(?:\.exe)?\s+test\b)/i
const WRITES = /^(?:set-content|add-content|out-file|sc|ac|tee|tee-object|echo|write-(?:output|host|verbose|warning))(?=\s|$)/i
const KEEPS_TEXT = /^(?:set-content|add-content|out-file|sc|ac|tee|tee-object)(?=\s|$)|\d?>/i
/** Commands that can't run a file or a variable they are given. */
const HARMLESS = /^(?:git(?:\.exe)?\s+(?:add|status|diff|log|show|commit|push|restore|checkout)\b|(?:cd|set-location|get-childitem|gci|ls|dir|get-content|gc|cat|type|select-object|select|test-path|out-null|out-host|mkdir)(?=\s|$))/i
const COMPARES = /^-[ci]?(?:not)?(?:match|like)$/i

/** The command with the texts blanked that only mention something. */
function withoutMentions(command: string, depth = 0): string {
  const pieces = commandPieces(command)
  if (!pieces) return command
  // The commands of each statement; a statement goes on inside brackets, and after or before a line's `|`.
  const parts: Part[] = []
  let part: Part = { from: 0, to: 0, line: '', sep: '', statement: 0 }
  let open = 0
  let last = ''
  pieces.forEach((p, i) => {
    if (p.kind === 'sep') {
      parts.push({ ...part, to: i })
      if (/^[({]$/.test(p.raw)) open++
      else if (/^[)}]$/.test(p.raw)) open--
      const goesOn = open > 0 || /^[|&(){}]$/.test(p.raw) || (p.raw === '\n' && (/[|,]$/.test(last) || pieces.slice(i + 1, i + 9).find((n) => n.kind !== 'space' && n.raw !== '\n')?.raw === '|'))
      // A line that ends in `|` or `,` goes on as the same command.
      const sep = p.raw === '\n' && /[|,]$/.test(last) ? (last === '|' ? '|' : ',') : p.raw
      part = { from: i + 1, to: 0, line: '', sep, statement: part.statement + (goesOn ? 0 : 1) }
    } else if (p.kind === 'text') part.line += '"_"'
    else if (p.kind !== 'note') part.line += p.kind === 'space' ? ' ' : p.raw
    if (p.kind !== 'space' && p.kind !== 'note' && p.raw !== '\n') last = p.raw
  })
  parts.push({ ...part, to: pieces.length })

  const inner = (p: Piece): string => p.raw.replace(/^@?.|.@?$/gs, '')
  /** Whether a command runs text; also one named in quotes (`& "C:\...\bash.exe"`, `::Start("cmd", ...)`) or by a value. */
  const programInQuotes = new RegExp(String.raw`^(?:[^|;&\n]*[\\/])?(?:${SHELLS}|${CODE_PROGRAMS})$`, 'i')
  const runs = parts.map((p) => {
    const line = p.line.trim()
    return RUNS_TEXT.test(line) || (p.sep === '&' && /^(?:["$]|$)/.test(line)) || pieces.slice(p.from, p.to).some((x) => x.kind === 'text' && x.raw.length < 300 && programInQuotes.test(inner(x)))
  })
  const kinds = parts.map((p) => {
    const line = p.line.trim().replace(/^\$[\w:]+\s*\+?=\s*/, '')
    if (/\b(?:function|alias|variable|env):/i.test(line)) return null
    return SEARCHES.test(line) || GIT_TEXT.test(line) ? 'reads' : TESTS.test(line) ? 'tests' : WRITES.test(line) ? 'writes' : null
  })
  const statements: { runs: boolean; harmless: boolean; writes: boolean; lastRun: number; lastOther: number; text: string; targets: string[] }[] = []
  let piped = false
  parts.forEach((p, i) => {
    const s = (statements[p.statement] ??= { runs: false, harmless: true, writes: false, lastRun: -1, lastOther: -1, text: '', targets: [] })
    if (p.from === 0 || parts[i - 1].statement !== p.statement) piped = false
    if (p.sep === '|') piped = true
    if (runs[i]) {
      s.runs = true
      if (piped) s.lastRun = i
    }
    const line = p.line.trim()
    const own = pieces.slice(p.from, p.to)
    if (line && !kinds[i] && !HARMLESS.test(line)) {
      s.harmless = false
      if (piped && !KEEPS_TEXT.test(line)) s.lastOther = i
    }
    if (KEEPS_TEXT.test(line)) {
      s.writes = true
      // A long text is what is written, not where.
      for (const x of own) if (x.raw.length < 300) s.targets.push(...namesIn(x.raw))
    }
    s.text += own.map((x) => x.raw).join('') + ' '
  })
  // The names every command that could run something uses.
  const used = new Map<string, Set<number>>()
  statements.forEach((s, i) => {
    if (!s.harmless) for (const n of namesIn(s.text)) used.set(n, (used.get(n) ?? new Set()).add(i))
  })
  const usedLater = (names: string[], statement: number): boolean => names.some((n) => {
      const at = used.get(n)
      return at !== undefined && (at.size > 1 || !at.has(statement))
    })

  const out = pieces.map((p) => p.raw)
  parts.forEach((part, i) => {
    const s = statements[part.statement]
    // Its output goes to a program that could run it.
    const toShell = s.lastRun > i
    const line = part.line.trim()
    const assigned = /^(\$[\w:]+)\s*\+?=\s*"_"$/.exec(line)?.[1].toLowerCase()
    const reused = usedLater(assigned ? [assigned] : s.targets, part.statement)
    const kind = kinds[i]
    const shown = !toShell && !reused
    const all = shown && (kind === 'reads' || kind === 'tests' || (s.lastOther <= i && (kind === 'writes' || (/^"_"/.test(line) && part.sep !== '&' && s.writes))) || assigned !== undefined)
    let before = ''
    let first = true
    for (let x = part.from; x < part.to; x++) {
      const p = pieces[x]
      if (p.kind === 'note') out[x] = ''
      else if (p.kind === 'text') {
        const quote = /^@?['\u2018-\u201b]/.test(p.raw) ? "'" : '"'
        if ((all && !(kind === 'tests' && p.raw.includes('&'))) || (!toShell && COMPARES.test(before))) out[x] = `${quote}_${quote}`
        else if (!s.runs && shown) out[x] = p.raw.replace(/\|/g, ' ')
        else if (!p.raw.startsWith('@')) {
          // An escaped quote becomes the other kind, so the text still ends where it did.
          const other = quote === '"' ? "'" : '"'
          const text = inner(p).replace(quote === '"' ? /`["\u201c-\u201f]|["\u201c-\u201f]{2}/g : /['\u2018-\u201b]{2}/g, other)
          out[x] = quote + (depth < 3 && /(?:^|[\\/\s])(?:powershell|pwsh)(?:\.exe)?\s/i.test(part.line) ? withoutMentions(text, depth + 1).replaceAll(quote, other) : text) + quote
        }
      } else if (p.kind === 'word') {
        if (all && kind && kind !== 'writes' && !first && /^[\w.:*\\/-]+$/.test(p.raw)) out[x] = '_'
        first = false
      }
      if (p.kind !== 'space') before = p.raw
    }
  })
  return out.join('')
}

interface Token {
  text: string
  quoted: boolean
}

/**
 * The statements (also those of a pipeline) of a command made only of plain words and plain quoted
 * texts, for the few exceptions below. Null when it has anything else: a variable, a bracket, a
 * block, a call (`&`), a redirect, an escape, a here-string, a comment, or quotes joined to a word.
 */
function plainStatements(command: string): Token[][] | null {
  const token = /([^\S\n]+)|(;|\n|&&|\|\|?)|"([^"\u201c-\u201f`$\n]*)"(?=$|[\s;|&])|'([^'\u2018-\u201b\n]*)'(?=$|[\s;|&])|([\w.,*:\/\\=+-]+)(?=$|[\s;|&])/y
  const text = command.replace(/\r\n/g, '\n').trim()
  // PowerShell also ends a statement at a carriage return on its own.
  if (text.includes('\r')) return null
  const statements: Token[][] = [[]]
  while (token.lastIndex < text.length) {
    const m = token.exec(text)
    if (!m) return null
    const current = statements[statements.length - 1]
    if (m[2]) {
      // The statement goes on after a line that ends in `,`.
      if (m[2] === '\n' && current[current.length - 1]?.text.endsWith(',')) return null
      statements.push([])
    } else if (m[1] === undefined) current.push({ text: m[3] ?? m[4] ?? m[5], quoted: m[5] === undefined })
  }
  return statements.filter((s) => s.length)
}

/** Commands that only read, list or show, and never run what they are given. */
const ONLY_SHOWS = /^(?:cd|set-location|get-childitem|gci|ls|dir|get-content|gc|cat|type|select-object|select|sort-object|measure-object|format-table|ft|format-list|fl|out-string|out-host)$/

/**
 * For a command with the word "shutdown" (or another name of the SHUTDOWN rule) in it: 'text' when
 * it is only in a commit message or a searched text, and nothing else in the command could run it;
 * 'argument' when it is a plain word given to a project's script (`python manage.py shutdown`), or
 * scripts run next to such a text. Null, which refuses, for everything else.
 */
function shutdownMention(command: string): 'text' | 'argument' | null {
  const statements = plainStatements(command)
  if (!statements) return null
  let runsScript = false
  let onlyShutdown = true
  for (const [name, ...args] of statements) {
    if (name.quoted) return null
    const program = name.text.toLowerCase().replace(/\.exe$/, '')
    const first = args[0]?.quoted === false ? args[0].text.toLowerCase() : ''
    // Which arguments may hold the word.
    let mayHold: (i: number) => boolean = () => false
    if (program === 'select-string' || program === 'sls') mayHold = () => true
    else if (program === 'findstr') mayHold = (i) => !/[&|<>%^]/.test(args[i].text)
    else if (program === 'git' && first === 'commit') mayHold = (i) => args[i].quoted && !args[i - 1].quoted && /^(?:-a?m|--message)$/.test(args[i - 1].text) && !/[&|<>%^]/.test(args[i].text)
    else if ((/^(?:python3?|py)$/.test(program) && /^[\w.][\w.\\/-]*\.py$/.test(first)) || (program === 'node' && /^[\w.][\w.\\/-]*\.[cm]?js$/.test(first))) {
      runsScript = true
      // `python run.py shutdown /s` may pass the switch on, and shutdown does nothing without one.
      mayHold = (i) => i > 0 && /^[\w .,:=-]+$/.test(args[i].text) && !/\s-/.test(args[i].text) && !args.slice(i + 1).some((a) => /(?:^|\s)[-/]/.test(a.text))
    } else if (program === 'npm' && /^(?:run|test|install|ci)$/.test(first) && args.length <= 2) {
      runsScript = true
      // Only a script's name: npm can be a batch file, for which `&` in an argument starts a command.
      mayHold = (i) => first === 'run' && i === 1 && /^[\w.:-]+$/.test(args[i].text)
    } else if (!ONLY_SHOWS.test(program) && !(program === 'git' && /^(?:add|status|diff|log|show|push)$/.test(first))) return null
    for (let i = 0; i < args.length; i++) {
      const text = normalizeCommand(args[i].text)
      if (!SHUTDOWN.test(text)) continue
      // Written with a switch, it is a command and not a mention.
      if (!mayHold(i) || /shutdown(?:\.exe)?\W*[-/][^\s-]/i.test(text)) return null
      if (/restart-computer|stop-computer|logoff/i.test(text)) onlyShutdown = false
    }
    if (SHUTDOWN.test(program)) return null
  }
  if (!runsScript) return 'text'
  return onlyShutdown ? 'argument' : null
}

/** Programs and cmdlets that can't give `cd` another meaning (as an alias, a function or a script run in place could). */
const KEEPS_CD =
  /^(?:cd|set-location|remove-item|ri|rm|rmdir|rd|del|erase|copy-item|cp|copy|move-item|mv|move|mkdir|get-childitem|ls|dir|write-output|write-host|echo|out-null|npm|npx|pnpm|yarn|git|node|python3?|py|pip|pytest|tsc|dotnet|cargo|go)$/

/**
 * The command without a last statement that is exactly `cd ..`: it only goes back up, with nothing
 * after it (every command starts in the project folder again). Null when there is none, or when the
 * rest isn't plain enough to be sure of that.
 */
function withoutLastCdUp(command: string): string | null {
  const m = /[;\n]\s*(?:cd|set-location)[^\S\n]+\.\.[\\/]?\s*$/i.exec(command)
  const statements = m && plainStatements(command)
  // `Copy-Item alias:ri alias:cd` gives it another meaning too.
  if (!statements || /(?:alias|function):/i.test(command) || !statements.every(([name]) => !name.quoted && KEEPS_CD.test(name.text.toLowerCase()))) return null
  return command.slice(0, m.index)
}

/** `curl.exe` where a command starts, and not as a file's name: `-o curl.exe` stays as it is. */
const DOWNLOADER_EXE = /((?:^|[;|&({\n]|\$[\w:]+[^\S\n]*=)[^\S\n]*['"]?(?:curl|wget|certutil|bitsadmin))\.exe(?=['"]?\s)/gi
/** A download saved to a file: `-o setup.py`, `-O https://…/setup.py`, `-OutFile x.js`, `> x.sh`. */
const SAVED_TO =
  /\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n;|]{0,500}?(?:\s(?:-[a-z]{0,8}o|--output(?:-document)?|--remote-name|-outf\w*)[\s:=]\s*|>\s*)['"]?([^\s'";|&]{1,1000})/gi
/** What a program that runs scripts is given, up to the end of its statement. */
const RUNS_FILE = /\b(?:node|deno|bun|tsx|ts-node|python[\d.]*|pyw?|bash|sh|zsh|wsl|ruby|perl|php|lua|rscript)(?:\.exe)?["']?\s([^\n;|&]*)/gi

/** Whether a downloaded file is run in the same command: `curl.exe https://… -o setup.py; python setup.py`. */
function runsSavedDownload(command: string): boolean {
  const saved = new Map<string, number>()
  for (const m of command.matchAll(SAVED_TO)) for (const n of namesIn(m[1])) if (!saved.has(n)) saved.set(n, m.index + m[0].length)
  if (!saved.size) return false
  for (const m of command.matchAll(RUNS_FILE)) if (namesIn(m[1]).some((n) => (saved.get(n) ?? Infinity) <= m.index)) return true
  return false
}

/** Code that is put together, decoded or downloaded while it runs: what it does can't be checked first. */
const HIDDEN: Rule[] = [
  { re: RUN_TEXT, reason: 'This runs text as code, so what it does can’t be checked first.' },
  { re: /\$executioncontext\.invokecommand\b/i, reason: 'This runs text as code, so what it does can’t be checked first.' },
  // `&("Set-Mp" + "Preference")`, `.(gcm *-Computer)`: a command whose name is worked out while it
  // runs (`&&` is not a call).
  { re: /(?:^|[^\w.\-\\/$@&])[&.]\s*\(/, reason: 'This runs a command whose name is put together while it runs, so it can’t be checked first.' },
  {
    // `$c = 'Restart-' + 'Computer'; & $c`, `$x = 'shut'; $x += 'down'; & $x`, `& "$a$b"`.
    // Also `return & $c`, `-Command "& $c"` (run by another PowerShell) and lines split by a bare CR.
    test: (c) => CALL_BY_PIECES.test(c) || (CALL_BY_VALUE.test(c) && STRING_BUILD.test(c)) || (CALL_ANYWHERE.test(c) && QUOTED_JOIN.test(c)),
    reason: 'This runs a command whose name is put together while it runs, so it can’t be checked first.'
  },
  {
    // An alias for a name put together while it runs: `Set-Alias x ('Stop-' + 'Computer'); x`.
    test: (c) => /\b(?:set-alias|new-alias|sal|nal)\b/i.test(c) && STRING_BUILD.test(c),
    reason: 'This runs a command whose name is put together while it runs, so it can’t be checked first.'
  },
  {
    // cmd's own variables: `cmd /c "set a=shut&& call %a%down"`.
    test: (c) => /\bcmd(?:\.exe)?\b[^\n]*\s\/[ck]\b/i.test(c) && /\bset\s+"?\w+=/i.test(c) && /%\w+%|!\w+!/.test(c),
    reason: 'This runs a command whose name is put together while it runs, so it can’t be checked first.'
  },
  {
    // `'Rem' + 'ove-Item src' | powershell -`
    code: true,
    test: (c) => STRING_BUILD.test(c) && pipedToShell(c),
    reason: 'This runs text that is put together while it runs, so it can’t be checked first.'
  },
  {
    code: true,
    // `powershell -enc $x`, `-EncodedCommand (Get-Content x)`: there is nothing here to decode.
    test: encodedElsewhere,
    reason: 'This runs a hidden (encoded) script, so what it does can’t be checked first.'
  },
  {
    // (Not .com: web addresses end in it. Nor the `.exe` of `curl.exe` itself.)
    test: (c) => DOWNLOAD.test(c) && /\.(ps1|psm1|bat|cmd|exe|msi|vbs|wsf|hta|scr)\b/i.test(c.replace(DOWNLOADER_EXE, '$1')),
    reason: 'This downloads a program or script from the internet.'
  },
  {
    code: true,
    test: runsSavedDownload,
    reason: 'This downloads a program or script from the internet.'
  }
]

/** `git push` or `git clean`, with any options in between: `git -c "a b" --no-pager push`. Each place is tried once, so many options stay quick. */
function gitCommand(command: string, sub: 'push' | 'clean'): boolean {
  const places = [...command.matchAll(/\bgit(?:\.exe)?['"]?/gi)].map((m) => m.index + m[0].length)
  const tried = new Set<number>()
  const name = sub === 'push' ? /\s+['"]?push\b/iy : /\s+['"]?clean\b/iy
  for (let at = places.pop(); at !== undefined; at = places.pop()) {
    if (tried.has(at)) continue
    tried.add(at)
    const matchAt = (re: RegExp): boolean => {
      re.lastIndex = at
      return re.test(command)
    }
    if (matchAt(name)) return true
    for (const option of [/\s+-c\s+"[^"]*"/iy, /\s+-c\s+'[^']*'/iy, /\s+-c\s+\S+/iy, /\s+--(?:git-dir|work-tree|namespace)\s+\S+/iy, /\s+--?[\w-]+(?:=\S+)?/iy]) if (matchAt(option)) places.push(option.lastIndex)
  }
  return false
}

/** A web address that isn't this computer's own (a test of the app's own server sends nothing out). */
const REMOTE_URL = String.raw`https?:\/\/(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::(?:\d+|\$\{?(?:env:)?\w+\}?))?(?=$|[\/\\'"\s?#)]))`
const ANY_REMOTE_URL = new RegExp(REMOTE_URL, 'i')
/** A value put in a web address: `"https://x/?d=$env:KEY"`. */
const VALUE_IN_URL = new RegExp(String.raw`${REMOTE_URL}(?:(?!https?:\/\/)[^\s'"])*\$[\w{(:]`, 'i')
/** curl's options that send, also joined (`-sT`). Upper and lower case differ here: `-f` and `-D` send nothing. */
const CURL_SENDS = /[\s"']-[a-zA-Z]{0,4}(?:[dFT](?=$|[\s"'@$])|X\s*['"]?(?:POST|PUT|PATCH|DELETE|post|put|patch|delete)\b)|\s--json\b|\s--request[\s=]+['"]?(?:POST|PUT|PATCH|DELETE|post|put|patch|delete)\b/
/** A request that sends, in a Node or Python one-liner. */
const CODE_SENDS = /\b(?:requests|httpx|axios)\s*\.\s*(?:post|put|patch|delete)\s*\(|\bmethod\\?['"]?\s*[:=]\s*\\?['"](?:post|put|patch|delete)\b/i

/** Ways to send files or text out that need more than one look. */
function uploads(command: string): boolean {
  return (
    inStatement(command, /\bcurl\b/i, CURL_SENDS) ||
    // In Windows PowerShell these two are other names for Invoke-WebRequest.
    inStatement(command, /\b(?:curl|wget)\b/i, /\s-(?:method[\s:]+['"]?(?:post|put|patch|delete)|body|infile)\b/i) ||
    (CODE_SENDS.test(command) && ANY_REMOTE_URL.test(command)) ||
    (DOWNLOAD.test(command) && VALUE_IN_URL.test(command)) ||
    // `$p = @{ Method = 'Post'; Body = ... }; irm @p`
    (/\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget)\b/i.test(command) && /\s@\w+(?=$|[\s;|)}"'])/.test(command) && /\b(?:post|put|patch|delete|body|infile)\b/i.test(command))
  )
}

const ASK: (Rule & { kind: RiskKind })[] = [
  {
    kind: 'admin',
    re: /-verb[\s:]+['"]?runas\b|\brunas(\.exe)?\s|\b(g?sudo)\b/i,
    reason: 'This asks for administrator rights.'
  },
  {
    kind: 'install-global',
    re: /\b(npm|pnpm)(\.cmd)?\b[^\n;|&]*\s(-g|--global|--location[=\s]+['"]?global)\b|\byarn\s+global\b|\b(winget|choco|scoop)(\.exe)?\s+(install|upgrade|uninstall|update)\b|\b(install|uninstall|update)-(module|package|script|psresource)\b|\bmsiexec\b|\bpipx\s+install\b|\bcargo\s+install\b|\bcorepack\s+enable\b|\.(msi|exe)['"]?\s+\/(s|silent|quiet|q)\b/i,
    reason: 'This installs software for your whole computer, not just this project.'
  },
  {
    kind: 'install-global',
    code: true,
    re: /\bgem(\.cmd)?\s+install\b|\buv(\.exe)?\s+tool\s+install\b|\bgo(\.exe)?\s+install\s+(-\S+\s+)*\S+@|\badd-appx(provisioned)?package\b/i,
    test: (c) =>
      inStatement(c, /\bbun(?:\.exe)?\s+(?:add|install|i)\b/i, /\s(?:-g|--global)\b/i) ||
      inStatement(c, /\bdotnet(?:\.exe)?\s+tool\s+(?:install|update)\b/i, /\s(?:-g|--global)\b/i) ||
      inStatement(c, /\buv(?:\.exe)?\s+pip\s+install\b/i, /\s--system\b/i),
    reason: 'This installs software for your whole computer, not just this project.'
  },
  {
    kind: 'system-settings',
    re: /\bsetx(\.exe)?\b|\[(system\.)?environment\]::setenvironmentvariable\b[^\n]*(?:['"](machine|user)['"]|environmentvariabletarget\]::(machine|user)\b)|\bnet1?(\.exe)?\s+(stop|start|pause|continue)\b|\bset-executionpolicy\b|\bnetsh(\.exe)?\b|\bsc(\.exe)?\s+(config|create|delete|stop|start)\b|\b(new|set|remove|stop|start|restart|suspend)-service\b|\bschtasks(\.exe)?\b|\b(register|unregister|set)-scheduledtask\b|\bpowercfg\b|\bset-(date|timezone)\b|\btakeown\b|\bicacls\b|\b(new|set|remove)-netfirewallrule\b|\b(enable|disable)-windowsoptionalfeature\b|\bdism(\.exe)?\b/i,
    reason: 'This changes a Windows setting.'
  },
  {
    kind: 'internet',
    re: /\b(npm|yarn|pnpm)(\.cmd)?\s+publish\b|\btwine\s+upload\b|\bgh(\.exe)?\s+\w|\bdocker\s+push\b|\b(vercel|netlify|surge|firebase)(\.cmd)?\s+(deploy|publish|login|--prod)\b|\bnpx\s+(vercel|netlify|surge)\b|\bgh-pages\b|\b(scp|sftp|ftp|rsync|ssh)(\.exe)?\s|\bsend-mailmessage\b/i,
    test: (c) => gitCommand(c, 'push') || SENDS.some(([program, option]) => laterInLine(c, program, option)),
    reason: 'This sends something to the internet.'
  },
  {
    kind: 'internet',
    code: true,
    re: /\.upload(file|string|data|values)(async|taskasync)?\s*\(|-transfertype[\s:]+['"]?upload|\s--post-(data|file)\b|\b(cargo|vsce|ovsx|bun|uv|poetry)(\.exe|\.cmd)?\s+publish\b|\bnuget(\.exe)?\s+push\b|\bgem(\.cmd)?\s+push\b/i,
    test: uploads,
    reason: 'This sends something to the internet.'
  },
  {
    kind: 'stop-programs',
    re: /\b(taskkill|stop-process|pkill|killall)\b|(^|[\s;&|({])(kill|spps)(?=$|[\s;&|)}'"])|\.kill\s*\(|\bkill-port\b/i,
    reason: 'This closes programs that are running on your computer.'
  }
]

/** pip for the whole computer: a bare `pip`/`python -m pip` (not one inside a virtual environment's folder, and none activated). */
const GLOBAL_PIP = /(?:^|[;&|'"(\n{])\s*(?:(?:py|python3?)(?:\.exe)?\s+(?:-\S+\s+)*?-m\s+pip3?|pip3?(?:\.exe)?)\s+install\b/i
/** In every text VERSION_PIP matches. Asked first, because VERSION_PIP is slow on a very long one. */
const PIP_INSTALL = /pip[\d.]*(?:\.exe)?\s+install\b/i
/** The same with a version in the name: `pip3.11`, `python3.11 -m pip`. */
const VERSION_PIP = /(?:^|[;&|'"(\n{])\s*(?:(?:py|python[\d.]*)(?:\.exe)?\s+(?:-\S+\s+)*?-m\s+pip[\d.]*|pip[\d.]*(?:\.exe)?)\s+install\b/i

const DELETE = new RegExp(
  String.raw`${START}(remove-item|ri|rm|rmdir|rd|del|erase|rimraf)(?=$|[\s;&|)'"])|\bnpx\s+rimraf\b|\bgit\s+clean\b|\bshutil\.rmtree\b|\bos\.(remove|unlink|rmdir)\b|\bfs\.(rm|rmdir|unlink)(sync)?\b|\[(system\.)?io\.(file|directory)\]::delete\b|\brobocopy\b[^\n]*\s\/(mir|purge)\b`,
  'i'
)
/** What makes `find` delete: `-delete`, or `-exec /bin/rm` (a plain `-exec rm` is seen by its name). */
const FIND_DELETES = /\s-(?:delete\b|(?:exec|ok)(?:dir)?\s+\/\S*\/(?:rm|rmdir|unlink)(?=\s))/

/** Windows' variables for folders outside the project; one list for every way to read them. */
const ENV_NAMES =
  '(?:userprofile|appdata|localappdata|programfiles|programdata|programw6432|commonprogramfiles|commonprogramw6432|windir|systemroot|systemdrive|temp|tmp|homepath|homedrive|public|onedrive|onedriveconsumer|onedrivecommercial|allusersprofile)'
const ENV_PATH = new RegExp(
  [
    String.raw`\$\{?env:${ENV_NAMES}\b|%${ENV_NAMES}(?:\(x86\))?%|(?:^|[\s'"(=,;])env:[\\/]?${ENV_NAMES}\b`,
    String.raw`\$home\b|\$profile\b|\[(?:system\.)?environment\]::getfolderpath\b|(?:^|[\s'"(=,;:])~(?=$|[\\/\s'";)])`,
    String.raw`\[(?:system\.)?environment\]::getenvironmentvariable\s*\(\s*['"]${ENV_NAMES}(?:\(x86\))?['"]`
  ].join('|'),
  'i'
)
/** The same folders in a Node or Python one-liner. */
const ENV_IN_CODE = new RegExp(
  [
    String.raw`\bprocess\.env\s*(?:\??\.\s*|(?:\?\.)?\[\s*\\?['"])${ENV_NAMES}\b|\b(?:environb?\s*(?:\.\s*get\s*\(|\[)|getenv\s*\()\s*\\?['"]${ENV_NAMES}\b`,
    String.raw`\b(?:tmpdir|gettempdir)\s*\(`
  ].join('|'),
  'i'
)
/** The user's folder in a one-liner (a delete there is refused through topInCode). */
const HOME_IN_CODE = /\b(?:homedir|path\s*\.\s*home)\s*\(/i
const QUOTED_PATH = /(["'])([a-z]:[\\/][^"'\n]*|\\\\[^"'\n]+)\1/gi
/**
 * A path in double quotes read whole, for one with an apostrophe in it (`"C:\Users\me\App's old"`),
 * which the other patterns cut short, or with a space after a single backslash. Only ever adds to what is found.
 */
const QUOTED_WHOLE = /"((?:[a-z]:[\\/]|\\(?![\\?"])|\/(?![\/?"]))[^"\n]*)"/gi
const ABS_PATH = /(?:^|[\s'"(=,;:>])([a-z]:[\\/][^\s'"`;|&)<>,]*|\\\\[^\s'"`;|&)<>,]+)/gi
/** `\Users\me`: a path from the root of the project's drive. */
const ROOT_PATH = /(?:^|[\s'"(=,;>])(\\(?![\\?])[^\s'"`;|&)<>,]+)/g
/** `//server/share`: a network folder written with forward slashes (a URL has `:` before it, so it doesn't match). */
const SLASH_UNC = /(?:^|[\s'"(=,;>])(\/\/[\w.-]+\/[^\s'"`;|&)<>,]*)/g
/** A path with `..` in it, checked by where it really leads. */
const PARENT_PATH = /(?:^|[\s'"(=,;:>])((?:[^\s'"`;|&()<>,]*[\\/])?\.\.(?:[\\/][^\s'"`;|&()<>,]*)?)(?=$|[\s'"`;|&()<>,])/g
// Drive-only references like "C:" also count.
const BARE_DRIVE = /(?:^|[\s'"(=,;])([a-z]:)(?=$|[\s'"`;|&)])/gi
/**
 * `/Users/me`, `"/Program Files/x"`, `/custom`: PowerShell takes a path with forward slashes from the
 * root of the drive too. Counted only when its first folder really is there at the root of the drive,
 * so a web route (`'/api/users'`) or a program's switch (`/s`, `/MIR`) is not taken for one.
 */
const SLASH_ROOT = /(?:^|[\s'"(=,;>])(\/(?![\/?])[^\s'"`;|&)<>,/]+(?:\/[^\s'"`;|&)<>,]*)?)/g
const QUOTED_SLASH_ROOT = /(["'])(\/(?![\/?])[^"'\n]+)\1/g
/** The drive's own folders, `/Windows`, `/Users`: always outside, whatever drive the project is on. */
const KNOWN_ROOT_FOLDER = String.raw`(?:users|windows|programdata|perflogs|recovery|boot|program files(?: \(x86\))?|\$recycle\.bin)`
// The rest of the path is taken too: `/Users/me/app/dist` is inside a project at C:\Users\me\app.
const SLASH_ROOT_FOLDER = new RegExp(String.raw`(?:^|[\s'"(=,;>])(\/${KNOWN_ROOT_FOLDER}(?:[\\/][^\s'"\x60;|&)<>,]*)?)(?=$|[\s'"\x60;|&),<>])`, 'gi')
const KNOWN_ROOT_START = new RegExp(String.raw`^\/${KNOWN_ROOT_FOLDER}(?=$|[\\/])`, 'i')
/** The root of the drive itself, given to a command that goes there or lists, copies, moves or deletes there: `cd \`, `Get-ChildItem /`. */
const LONE_ROOT = new RegExp(
  // Switches before it may take a value (`-Filter *.log`, `-Recurse:$true`, `-ErrorAction Stop`); a value never starts with a slash.
  String.raw`${START}(?:cd|chdir|sl|pushd|set-location|push-location|gci|ls|dir|get-childitem|gi|get-item|remove-item|ri|rm|del|erase|rd|rmdir|copy-item|cp|cpi|copy|move-item|mv|mi|move)\s+(?:-(?!(?:literal)?path\b)\w+(?::[^\s;|&)]+|\s+(?![\\/'"-])[^\s;|&)]+)?\s+)*(?:-(?:literal)?path[\s:]+)?['"]?([\\/])['"]?(?=$|[\s;|&)])`,
  'gi'
)
/** `$pwd\..`, `${root}/..`, `$(Get-Location)\..`: a `..` after a value can lead anywhere. */
const VALUE_PARENT = /(\$[\w:]+|\$\{[^}\n]+\}|\))([^\s'"`;|&()<>,]*[\\/]\.\.)(?=$|[\\/\s'"`;|&()<>,])([^\s'"`;|&()<>,]*)/g
/** A parent folder looked up while the command runs (`Split-Path $pwd`, `(Get-Item .).Parent`): it can be outside. */
const PARENT_LOOKUP =
  // Split-Path's switches may come after a bracketed argument (`Split-Path ($f) -Leaf`); `.Parent.Name` is only a name.
  // The drive's root or the temp folder, looked up the same way (`(Get-Item .).PSDrive.Root`, `$pwd.Drive`,
  // `[IO.Path]::GetPathRoot($pwd)`, `(Get-PSDrive C).Root`): only right after a variable (`$pwd`, `${pwd}`) or a bracket, so a
  // `.root` folder or a `cache.root` file isn't one. `(?=\.)` first: without it the look back runs at every character,
  // and a long unbroken word (hex or base64 data in a command) froze the app for seconds.
  /\bsplit-path\b(?!(?:[^;|\n()]|\([^()\n]*\))*\s-(?:leaf|leafbase|extension|qualifier|noqualifier|isabsolute)\b(?!\s*:\s*\$false))|\.parent\b(?!\.(?:name|basename|exists)\b)|::getdirectoryname\b|::getparent\b|(?=\.)(?<=[)\]}]|\$[\w:]+)\.(?:ps)?drive\b(?!\.name\b)|(?=\.)(?<=[)\]}]|\$[\w:]+|\.(?:ps)?drive)\.root\b(?!\.name\b)|::get(?:pathroot|temppath)\b/i
/** `C:Windows`: a drive letter and a name with no slash goes from that drive's current folder. */
const DRIVE_RELATIVE = /(?:^|[\s'"(=,;])([a-z]):(?![\\/])([\w.$-][^\s'"`;|&)<>,]*)/gi
/** A command that changes the current folder, after which a drive-relative path can lead anywhere. */
const MOVES_LOCATION = new RegExp(String.raw`${START}(?:cd|chdir|sl|pushd|popd|set-location|push-location|pop-location)(?=$|[\s;|&)'"])`, 'i')

// --- Deletes: what deletes, and a target worked out while the command runs ---
//
// A delete of the drive or a parent folder can be written without naming either: `$pwd.Path.Substring(0,3)`,
// `os.path.dirname(os.getcwd())`, `%cd:~0,3%`. Three steps: split the command into statements and find the
// ones that delete; rewrite every way to say "the current folder" as `$pwd`; then look for a cut of it.
// All of this is only for the check. Every repeat is bounded, so a very long command stays quick.

/** The start of a one-liner, up to its code: `node -e `, `python -I -c `, `deno eval `. */
const ONE_LINER =
  /(?<![\w.-])(?:node|nodejs|deno|bun|tsx|python[\d.]*|pyw?)(?:\.exe)?["']?(?:\s+-[^\s"']+(?:\s+[^\s"'-][^\s"']*)?){0,10}?\s+(?:-[a-z]{0,4}[cep]|--eval|--print|eval)(?=[\s"'=])[\s=]*/gi
/** Its code: one quoted text, a here-string, or else all that follows. */
const ONE_LINER_CODE = /"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|@"[\s\S]*?\n"@|@'[\s\S]*?\n'@|[\s\S]*/y
/** Code piped in: `'...' | python -`. */
const PIPED_CODE = /\|\s*(?:node|deno|bun|python[\d.]*|py)(?:\.exe)?(?:\s+-)?[^\S\n]*(?=$|[;\n])/i

/** The delete functions of Node and Python, however they are reached (`fs.rm`, `{rm}`, `x['rmSync']`), not the word in a text (`'unlink' in line`). */
const CODE_DELETE_NAMES = 'rm|rmsync|rmdir|rmdirsync|unlink|unlinksync|rmtree|removedirs|removesync|deletesync|rimraf|rimrafsync'
const CODE_DELETE = new RegExp(
  String.raw`(?<![\w-])(?:${CODE_DELETE_NAMES})(?![\w-])(?!\\?['"](?!\s*[\])]))|\b(?:fs\w*(?:-extra['"]\s*\))?|deno)\s*\.\s*remove\b|\bfrom\s+os\s+import\b[^;\n]{0,80}\bremove\b|['"]git\\?['"]\s*,\s*\[?\s*\\?['"]clean\b`,
  'i'
)
/** Another name given to one: `r=require('fs').rmSync`, `{rmSync:r}`, `rmtree as r`, `import os as o`. */
const CODE_ALIASES: [RegExp, (name: string) => string][] = [
  [new RegExp(String.raw`(?<![\w$])([\w$]{1,60})\s*=\s*(?:[^;\n=]{0,80}[.\s'"(])?(?:${CODE_DELETE_NAMES}|os\.remove)['"]?\s*(?=$|[;,\n)}"'])`, 'gi'), (n) => n],
  [new RegExp(String.raw`(?<![\w-])(?:${CODE_DELETE_NAMES}|remove)\s*(?:\bas\s+|:\s*)([\w$]{1,60})`, 'gi'), (n) => n],
  [/\bos\s+as\s+(\w{1,60})/gi, (n) => String.raw`${n}\.remove`]
]
/** PowerShell: `(Get-Item x).Delete()`, `$_.Delete()`, `| % Delete`. */
const ITEM_DELETE = /(?:[)\]}]|\$[\w:]+)(?:\s*\.\s*\w+){0,10}\s*\.\s*delete\s*\(|\|\s*(?:%|foreach-object|foreach)\s+(?:-m\w*[\s:]+)?['"]?delete\b/i

interface Statement {
  text: string
  /** Part of a Node or Python one-liner. */
  code: boolean
  deletes: boolean
}

/** Shell text split on `;`, `&&`, `||` and new lines, outside quotes; a line that goes on after `|`, `,` or `(` stays whole. */
function shellStatements(text: string): string[] {
  const t = text
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .join('\n')
  const found: string[] = []
  let start = 0
  let quote = ''
  let last = ''
  for (let i = 0; i < t.length; i++) {
    const c = t[i]
    const pair = (c === '&' || c === '|') && t[i + 1] === c
    if (quote) {
      if (c === quote) quote = ''
    } else if (c === '"' || c === "'") quote = c
    else if (c === ';' || pair || (c === '\n' && !'|,('.includes(last) && t[i + 1] !== '|')) {
      found.push(t.slice(start, i))
      if (pair) i++
      start = i + 1
    }
    if (c !== '\n' && c !== ' ') last = c
  }
  found.push(t.slice(start))
  return found
}

/** The command's statements and the names its one-liners give to delete functions (as regex text). */
function splitCommand(command: string, removes: (text: string) => boolean): { statements: Statement[]; names: string } {
  const shell: string[] = []
  const code: string[] = []
  if (PIPED_CODE.test(command)) {
    // What comes before the pipe can be a PowerShell delete of its own, so it is read both ways.
    code.push(command)
    shell.push(command)
  } else {
    let at = 0
    const head = new RegExp(ONE_LINER.source, ONE_LINER.flags)
    for (let m = head.exec(command); m; m = head.exec(command)) {
      ONE_LINER_CODE.lastIndex = head.lastIndex
      const text = ONE_LINER_CODE.exec(command)?.[0] ?? ''
      shell.push(command.slice(at, m.index))
      code.push(text)
      at = head.lastIndex += text.length
    }
    shell.push(command.slice(at))
  }
  const names = [CODE_DELETE_NAMES]
  for (const text of code) {
    for (const [re, name] of CODE_ALIASES) for (const m of text.matchAll(re)) if (names.length < 20) names.push(name(m[1].replace(/\$/g, '\\$')))
  }
  const call = new RegExp(String.raw`(?<![\w$])(?:${names.join('|')})\s*\(`, 'i')
  return {
    names: names.join('|'),
    statements: [
      ...shell.flatMap(shellStatements).map((text) => ({ text, code: false, deletes: removes(text) || ITEM_DELETE.test(text) })),
      ...code.flatMap((c) => c.split(/[;\n]/)).map((text) => ({ text, code: true, deletes: removes(text) || CODE_DELETE.test(text) || call.test(text) }))
    ]
  }
}

const AS_OBJECT = '$pwd'
const AS_TEXT = '$pwd.path'
const HERE = String.raw`\$pwd(?:\.path)?(?!\w)`
/** `.`, `./` or the current folder itself, as an argument. */
const DOT = String.raw`['"]?(?:\.[\\/]?|${HERE})['"]?`
const EACH = String.raw`(?:%|foreach-object|foreach)\s+(?:-m\w*[\s:]+)?['"]?`

/** Ways to write the current folder that need no brackets around them. */
const LOCATION_NAMES: [RegExp, string][] = [
  [/\$(?:\{(?:\w+:)?pwd\}|(?:\w+:)?pwd(?!\w))/gi, AS_OBJECT],
  [/\$(?:\{psscriptroot\}|psscriptroot(?!\w))/gi, AS_TEXT],
  [/\[(?:system\.)?environment\]::currentdirectory\b|\[(?:system\.)?io\.directory\]::getcurrentdirectory\s*\(\s*\)/gi, AS_TEXT],
  [/\[(?:system\.)?io\.path\]::getfullpath\s*\(\s*['"]\.[\\/]?['"]\s*\)/gi, AS_TEXT],
  // Python and Node one-liners.
  [/\b(?:os\s*\.\s*)?getcwdb?\s*\(\s*\)|\b(?:pathlib\s*\.\s*)?path\s*\.\s*cwd\s*\(\s*\)|\b(?:process\s*\.\s*)?cwd\s*\(\s*\)/gi, AS_TEXT],
  [/\b(?:pathlib\s*\.\s*)?path\s*\(\s*(?:['"]\.['"])?\s*\)\s*\.\s*(?:resolve|absolute)\s*\(\s*\)/gi, AS_TEXT],
  [/\b(?:os\s*\.\s*)?path\s*\.\s*(?:(?:abspath|realpath)\s*\(\s*['"]\.['"]|resolve\s*\(\s*(?:['"]\.['"])?)\s*\)/gi, AS_TEXT]
]

/** A path looked up from an argument, which stays as it is when the argument is a cut itself. */
const unlessCut =
  (to: string) =>
  (found: string): string =>
    CUT_ANYWHERE.test(found) ? found : to

/** Ways to write it in brackets, and what may be around or after it; repeated, as they go inside each other. */
const LOCATION_WRAPS: [RegExp, (found: string) => string][] = [
  [/\$?\(\s*(?:get-location|gl|pwd)(?:\s+-[^()|;\n]{0,80})?\s*\)/gi, () => AS_OBJECT],
  [new RegExp(String.raw`\$?\(\s*(?:convert-path|cvpa)\s+(?:-\w+[\s:]+)*${DOT}\s*\)`, 'gi'), () => AS_TEXT],
  [/\$?\(\s*(?:resolve-path|rvpa|convert-path|cvpa)\s(?:[^()|;\n]|\([^()|;\n]{0,200}\)){0,200}\)/gi, unlessCut(AS_OBJECT)],
  [new RegExp(String.raw`\$?\(\s*(?:get-item|gi)\s+(?:-\w+[\s:]+)*${DOT}(?:\s+-\w+)*\s*\)`, 'gi'), () => AS_OBJECT],
  // `(Get-Location | Select-Object -ExpandProperty Path)`, `(gi . | % FullName)`
  [
    new RegExp(
      String.raw`\$?\(\s*(?:get-location|gl|pwd|(?:resolve-path|rvpa|convert-path|cvpa|get-item|gi)\s+${DOT})\s*\|\s*(?:select(?:-object)?\s+-exp\w*[\s:]+['"]?|${EACH})(?:path|providerpath|fullname)['"]?\s*\)`,
      'gi'
    ),
    () => AS_TEXT
  ],
  [new RegExp(String.raw`\[(?:system\.)?string\]\s*${HERE}`, 'gi'), () => AS_TEXT],
  [new RegExp(String.raw`\b(?:(?:os|pathlib)\s*\.\s*)?(?:str|string|fspath|path)\s*\(\s*${HERE}\s*\)`, 'gi'), () => AS_TEXT],
  [new RegExp(String.raw`(?:::getfullpath|\bpath\s*\.\s*(?:abspath|realpath|normpath|resolve|normalize))\s*\(\s*${HERE}\s*\)`, 'gi'), () => AS_TEXT],
  [new RegExp(String.raw`\\?"${HERE}\\?"`, 'gi'), () => AS_TEXT],
  [new RegExp(String.raw`${HERE}\s*\.\s*(?:path|providerpath|fullname|(?:tostring|resolve|absolute)\s*\(\s*\))(?!\w)`, 'gi'), () => AS_TEXT],
  // Extra brackets, but not those of a call that makes something else of it (`path.basename($pwd)`).
  [new RegExp(String.raw`(?<![.:]\w+|\b(?:dirname|basename|splitdrive|parse|split))\$?\(\s*${HERE}\s*\)`, 'gi'), (found) => (/\.path\s*\)$/i.test(found) ? AS_TEXT : AS_OBJECT)]
]

function withPlainLocation(command: string): string {
  let text = command
  for (const [re, to] of LOCATION_NAMES) text = text.replace(re, () => to)
  // Deeper nesting than this is left as it is, and still asked about every time (CUT_ANYWHERE).
  for (let depth = 0; depth < 10; depth++) {
    const before = text
    for (const [re, to] of LOCATION_WRAPS) text = text.replace(re, to)
    if (text === before) break
  }
  return text
}

/** The first piece: `[0]`, `[0..2]`, `[:3]`, `[0:3]`. */
const FIRST = String.raw`\[\s*(?:0+\s*(?:\]|\.\.|,|:)|:)`
/** Keeps the front of a path: `.Substring(0, n)`, `.Remove(n)`, `.Split('\')[0]`, `-split '\\')[0]`. */
const FRONT_CUT = String.raw`\s*(?:\.\s*(?:(?:substring|substr|slice)\s*\(\s*0+\s*,|remove\s*\((?:[^(),]|\([^()]{0,80}\)){1,80}\)|split\s*\((?:[^()]|\([^()]{0,80}\)){0,80}\)[\s)]*(?:${FIRST}|\.\s*slice\s*\(\s*0+\s*,))|-[ci]?split\b(?:'[^'\n]{0,80}'|"[^"\n]{0,80}"|\([^()\n]{0,80}\)|[^'"()\n;|]){0,80}\)[\s)]*${FIRST})`
/** The drive or the parent, picked by name in a pipe: `| % Root`, `| select -exp Parent`. */
const PICK = String.raw`(?:root|parent|psdrive|drive|psparentpath)(?=$|[\s;|)}'"])`
const PICKED = String.raw`(?:\bselect(?:-object)?\b[^;|\n]{0,200}?\s-exp\w*[\s:]+['"]?${PICK}|\|\s*${EACH}${PICK}|\bforeach-object\b[^;|\n]{0,200}?\s-m\w*[\s:]+['"]?${PICK})`
/** A pipeline that starts at the current folder or at the drives. */
const FROM_HERE = String.raw`(?:^|[({=;"'])\s*(?:${HERE}|get-psdrive|gdr|get-location|gl|pwd|(?:get-item|gi|resolve-path|rvpa)\s+(?:-\w+[\s:]+)*${DOT})(?![\w.\\/-])`

/** The drive or a parent folder taken straight from the current folder: refused in a statement that deletes. */
const ABOVE_HERE: RegExp[] = [
  new RegExp(HERE + FRONT_CUT, 'i'),
  // `$pwd.Path[0]` is the drive's letter. Only on text: `(Resolve-Path dist*)[0]` is the first path found.
  new RegExp(String.raw`\$pwd\.path[^\S\n]{0,8}${FIRST}`, 'i'),
  // `"$($pwd.Drive.Name):\"`, `(gi .).Root.Name`, Python's `Path.cwd().anchor`, `.parents[1]`, `.parts[0]`
  new RegExp(String.raw`${HERE}\s*\.\s*(?:(?:ps)?drive\s*\.\s*name[)"']*\s*(?:\+\s*["'])?:|root\s*\.\s*name\b|(?:anchor|parents|psparentpath)\b|parent\b(?!\s*\.\s*name\b)|parts${FIRST})`, 'i'),
  // `os.path.dirname(os.getcwd())`, `$(dirname $PWD)`, `os.path.split(...)[0]`, `path.parse(process.cwd()).dir`
  new RegExp(String.raw`\bdirname(?:\s*\(|\s)\s*${HERE}|\bsplitdrive\s*\(\s*${HERE}|\bsplit\s*\(\s*${HERE}\s*\)\s*${FIRST}|\bparse\s*\(\s*${HERE}\s*\)\s*\.\s*(?:dir|root)\b`, 'i'),
  /::getdirectoryroot\b/i,
  /\bsplit-path\b(?:[^;|\n()]|\([^()\n]{0,200}\)){0,200}\s-q\w*/i,
  new RegExp(String.raw`${FROM_HERE}[^;\n]{0,300}?${PICKED}`, 'i'),
  // cmd: `%cd:~0,3%`, `%cd%\..`, `%~dp0..`, `%~d0\`
  /[%!]cd:~\s*(?:0+\s*)?,|(?:[%!]cd[%!]|%~\w{1,9})["']?[\\/]?\.\.|%~d\w(?!\w)/i,
  // bash: `${PWD%/*}`, `${PWD:0:3}`
  /\$\{pwd(?:%|:\s*0*\s*:)/i,
  // The root of the drive after any switches: `rd /s /q \`, `rm -rf /*`
  new RegExp(String.raw`${START}(?:remove-item|ri|rm|rmdir|rd|del|erase|rimraf)(?:\s+[^\s;|&()+]+){0,20}?\s+["']?[\\/]+(?:\*(?:\.\*)?)?["']?(?=$|[^\S\n]|[;|&)"'])`, 'i')
]
/** The root of the drive, the parent or the user's folder in a one-liner: `rmtree('/')`, `rmSync(path.sep)`, `Path.home()`. */
const topInCode = (names: string): RegExp => {
  const root = String.raw`(?:\\?['"][\\/]+['"]|(?:\w+\s*\.\s*|\)\s*\.\s*){1,2}sep\b|require\s*\(\s*['"]path['"]\s*\)\s*\.\s*sep\b)`
  return new RegExp(
    String.raw`(?<![\w$])(?:${names}|path|resolve|normalize|abspath|chdir)\s*\(\s*${root}\s*[,)+]|\bjoin\s*\(\s*${root}\s*,|\bcwd\s*[=:]\s*${root}|\b(?:homedir|path\s*\.\s*home)\s*\(|\bos\s*\.\s*(?:path\s*\.\s*)?pardir\b`,
    'i'
  )
}

/** The current folder, anywhere in the command (after withPlainLocation). */
const LOCATION_ANYWHERE =
  /\$pwd(?!\w)|\$\{pwd\b|\b(?:get-location|resolve-path|convert-path)\b|(?:^|[;|({='"\n])[^\S\n]*(?:gl|pwd|rvpa|cvpa)(?=$|[\s;|)}])|\b(?:get-item|gi)\s+(?:-\w+[\s:]+)*['"]?\.[\\/]?(?=$|['"\s;|)}])|[%!]cd[%!:]/i
/** Text cut, split or replaced, or one piece of a value taken, anywhere (`os.remove(` and `fs.remove(` delete a file). */
const CUT_ANYWHERE = new RegExp(
  [
    String.raw`(?<!\b(?:os|fs))\.\s*(?:substring|substr|slice|r?split|r?partition|replace|replaceall|remove|tochararray|chars|charat)\s*\(`,
    String.raw`(?:(?<![\w-])|(?<=\$[\w.:]+))-[ci]?(?:split|replace)\b`,
    String.raw`\[regex\]::(?:match|matches|replace|split)\b`,
    String.raw`[\w)\]}]\[\s*(?:[-+]?\d\w*\s*(?:\]|\.\.|,|:)|[:$(\[])|[\w)\]]\s{1,8}\[\s{0,8}\w{0,20}\s{0,8}:|"\[\s*[-+]?\d\w*\s*(?:\]|\.\.)`,
    String.raw`\|\s*${EACH}(?:substring|remove|split|replace)\b`,
    String.raw`\bdirname[\s(]|\bsplitdrive\s*\(|\.\s*(?:(?:ps)?drive|anchor|parents?|psparentpath)\b|\.\s*root\s*\.\s*name\b|(?<!\bjson)\s*\.\s*parse\s*\(`,
    String.raw`[%!]\w+:(?:~|[^%!\n=]{1,80}=)|\$\{\w+(?:[%#\/]|:\s*-?\d)`
  ].join('|'),
  'i'
)
/** Other places that may be above: the front of any full path, a drive or parent picked in any pipe, cmd's path pieces. */
const MAYBE_ABOVE = new RegExp(
  String.raw`\.\s*(?:fullname|directoryname)[)"]{0,20}${FRONT_CUT}|${PICKED}|(?:[%!]cd[%!]|%~\w{1,9})[^\s"'|;&]{0,200}\.\.|%~\w{0,5}p[a-z]\b`,
  'i'
)

// No `:`, which can name another drive (`New-PSDrive Scratch ...; ri Scratch:\x`), and no value given to a switch (`-Path:$p`).
const PLAIN_NAME = String.raw`[^\s"'$%!(){}\[\]<>;|&,:@-][^\s"'$%!(){}\[\]<>;|&,:]*`
const PLAIN_SWITCH = String.raw`\s+-\w+(?::(?:\$(?:true|false)\b|\w+))?`
const PLAIN_TARGET = String.raw`(?:${PLAIN_NAME}|'[^'%!:]*'|"(?:\$(?:pwd|psscriptroot)[\\/]\.?\w)?[^"$%!:]*"|\$(?:pwd|psscriptroot)[\\/]${PLAIN_NAME})`
/** A whole statement that deletes only what is written out: `Remove-Item -Recurse "$pwd\dist", build`, `if (Test-Path x) { ri x }`. */
const WRITTEN_OUT = new RegExp(
  String.raw`^\s*(?:if\s*\(\s*test-path\s[^(){}\n]{1,200}\)\s*\{\s*)?(?:remove-item|ri|rm|rmdir|rd|del|erase|(?:npx\s+)?rimraf)(?:${PLAIN_SWITCH})*\s+${PLAIN_TARGET}(?:${PLAIN_SWITCH}|(?:\s+|\s*,\s*)${PLAIN_TARGET})*(?:\s*(?:\|\s*out-null|\d?>\s*\$null))?\s*\}?\s*$`,
  'i'
)
/** `$pwd = ...`, after which `"$pwd\dist"` can be anywhere, and targets given to every delete at once. */
const SETS_LOCATION = /\$\{?(?:\w+:)?(?:pwd|psscriptroot)\}?\s*[-+]?=(?!=)|\$psdefaultparametervalues\b/i

/**
 * For a command that deletes: whether a statement that deletes takes the drive or a parent folder
 * straight from the current folder ('above'), or the command may work such a place out on the way ('unclear').
 * `exact` is false when the split into statements can be wrong, so a target only looks written out.
 */
function pathCut(command: string, deleting: Statement[], names: string, exact: boolean): 'above' | 'unclear' | null {
  const top = topInCode(names)
  for (const s of deleting) {
    const text = withPlainLocation(s.text)
    if (ABOVE_HERE.some((re) => re.test(text)) || (s.code && top.test(text))) return 'above'
  }
  // `\"` in the delete itself is an escaped quote in bash (`rm "x\";$(...)"`), so its text may go on after the split.
  if (exact && !MOVES_LOCATION.test(command) && !SETS_LOCATION.test(command) && deleting.every((s) => !s.code && WRITTEN_OUT.test(s.text) && !s.text.includes('\\"'))) return null
  const text = withPlainLocation(command)
  const unclear =
    (LOCATION_ANYWHERE.test(text) && CUT_ANYWHERE.test(text)) || MAYBE_ABOVE.test(text) || ABOVE_HERE.some((re) => re.test(text)) || (deleting.some((s) => s.code) && top.test(text))
  return unclear ? 'unclear' : null
}

/** For a path from the root of the drive (`/name/...`): whether its first folder is there. */
function rootFolderExists(root: string, p: string): boolean {
  const parts = p.slice(1).split(/[\\/]/)
  const first = parts[0]
  // A bare one-letter `/s`, `/q`, `/c` is a program's switch; with a folder after it (`/x/sub`) it is a path.
  if (!first || (first.length < 2 && !parts[1])) return false
  try {
    return existsSync(resolve(root, '/' + first))
  } catch {
    return false
  }
}

function driveExists(letter: string): boolean {
  try {
    return existsSync(`${letter}:\\`)
  } catch {
    return false
  }
}

/** `cd..`, `cd\` and `cd/d D:\x`, written without a space: only where a statement can start, so not a path in a folder named `cd`. */
const CD_JOINED = /((?:^|[;|&({\n]|\s\/[ck]|\s-c\w*)[^\S\n]*(?:["'][^\S\n]*)?(?:cd|chdir))(?=\.\.|[\\/])/gi

/**
 * The command as it is checked (it still runs as written): typographic dashes and quotes become
 * plain ones (PowerShell treats them the same), backtick line continuations are joined, and escape
 * characters and empty quotes that can split a name (shut`down, shut^down, shut""down) are dropped.
 * `cd..` gets the space the checks look for.
 */
export function normalizeCommand(command: string): string {
  return command
    .replace(/[‐-―−]/g, '-')
    .replace(/[‘-‛]/g, "'")
    .replace(/[“-‟]/g, '"')
    .replace(/`\r?\n/g, ' ')
    .replace(/[`^]/g, '')
    .replace(/""|''/g, '')
    .replace(CD_JOINED, '$1 ')
}

/** A Linux shell named in the command: only then is `/c/Users` a folder on drive C, and not a web route or a switch. */
const LINUX_SHELL = /(?<![\w.$-])(?:bash|sh|zsh|dash|wsl|busybox)(?:\.exe)?(?=$|["'\s;|&)])/i
/** How those shells write a Windows drive: `/mnt/c/x` (WSL), `/c/x` (Git Bash), `/cygdrive/c/x`. */
const LINUX_DRIVE = /(^|[\s'"(=,;:>])\/(?:(?:mnt|cygdrive)\/([a-z])(?=$|[\s'"`;|&)<>,/])|([a-z])(?=\/))((?:\\ |[^\s'"`;|&)<>,])*)/gi
/** `/c` alone can be a Windows program's switch, so it counts only as the last thing a few commands are given (`rm -rf /c`). */
const LINUX_DRIVE_ALONE = /(?<![\w.-])((?:rm|ls|cd|find)(?:\s+-[\w-]+){0,9}\s+["']?)\/([a-z])(?=["']?\s*(?:$|[;&|)'"\n]|-))/gi
/** Linux' own folders. No project is in there, so a delete that one of those shells is given there is outside. */
const LINUX_FOLDER = /(?:^|[\s'"(=,;>])(\/(?:home|root|etc|var|srv|opt|tmp|mnt|media)(?:\/[^\s'"`;|&)<>,]*)?)(?=$|[\s'"`;|&)<>,])/i

/** A container or another computer (or a Dockerfile's `RUN`): `/tmp` there is not this computer's, so a delete in it is asked about. */
const ELSEWHERE = /(?<![\w./\\-])(?:docker(?:-compose)?|podman|kubectl|ssh)(?:\.exe)?\s|^\s*RUN\s/m

/** Whether the command names such a shell (the first line of a script it writes, `#!/bin/bash`, is not a call). */
const usesLinuxShell = (command: string): boolean => LINUX_SHELL.test(command.replace(/#![^\n]*/g, ''))

/** A command for a Linux shell with its drives as Windows writes them (`C:/x`), so the checks see what is inside and outside the project. */
function withWindowsDrives(command: string): string {
  if (!usesLinuxShell(command)) return command
  return command
    .replace(LINUX_DRIVE, (_whole, before: string, mounted: string | undefined, letter: string | undefined, rest: string) => {
      const path = `${mounted ?? letter}:${rest || '/'}`
      // `My\ Project` is one name: put in quotes, it is checked whole.
      return before + (path.includes('\\ ') ? `'${path.replace(/\\ /g, ' ')}'` : path)
    })
    .replace(LINUX_DRIVE_ALONE, '$1$2:/')
}

/** Stands for a quote or a typographic dash of the project's own path, in the text checked for paths (a private-use character, in no real name). */
const MARK = '\ue000'
const markRoot = (root: string): string => root.replace(/['"`^\u2010-\u2015\u2212\u2018-\u201f]/g, MARK)
const QUOTED_OR_WORD = /['\u2018-\u201b]((?:[^'\u2018-\u201b]|['\u2018-\u201b]{2})*)['\u2018-\u201b]|"([^"\u201c-\u201f]*)"|[^\s'"\u2018-\u201f;|&(),=]+/g

/**
 * A script with the project's own path marked (markRoot) where it is written out exactly, so a
 * folder like `Mum's Recipes` or `Shop – Kopie` isn't cut at the quote or mixed up with one named
 * almost the same. Only for a whole argument that is the project folder or a plainly written path
 * in it; everything else stays as it is, and so counts as outside.
 */
function withMarkedRoot(script: string, root: string): string {
  const marked = markRoot(root)
  // Here-strings, comments, escapes and `--%` change which quotes count, so nothing is marked then.
  // The mark itself in a command is not the project's quote.
  if (script.includes(MARK)) return script.replaceAll(MARK, '\ue001')
  if (marked === root || /[`#\u201c-\u201f]|@['"\u2018-\u201b]|[-\u2010-\u2015]{2}%/.test(script)) return script
  const same = (a: string): string => a.replace(/\//g, '\\').toLowerCase()
  return script.replace(QUOTED_OR_WORD, (whole, single?: string, double?: string) => {
    // A quote inside single quotes is written twice.
    const text = single?.replace(/['\u2018-\u201b]{2}/g, (pair) => pair[0]) ?? double ?? whole
    const tail = text.slice(root.length)
    if (same(text.slice(0, root.length)) !== same(root) || !/^(?:[\\/][^'"`$%;&|<>(){}@:\u2018-\u201f\r\n]*)?$/.test(tail)) return whole
    return single === undefined && double === undefined ? marked + tail : `"${marked}${tail}"`
  })
}

/**
 * A script in which a folder named like one of the project's path, but with a typographic dash for
 * its `-`, keeps another name: normalizeCommand would make `Shop – Kopie` the project `Shop - Kopie`.
 */
function withOtherDashes(script: string, root: string): string {
  if (!/[\u2010-\u2015\u2212]/.test(script)) return script
  for (const folder of new Set(root.split(/[\\/]/))) {
    if (!folder.includes('-')) continue
    const name = folder.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/-/g, '[-\u2010-\u2015\u2212]')
    script = script.replace(new RegExp(`(?<=[\\\\/:])${name}`, 'gi'), (found) => found.replace(/[\u2010-\u2015\u2212]/g, '\ue001'))
  }
  return script
}

/** PowerShell's -EncodedCommand: -e, -ec and any start of the whole word, also as `/enc` (not `-Encoding`). */
const ENCODED_SWITCH = String.raw`(?:--?|\/)(?:e|ec|en(?:c(?:o(?:d(?:e(?:d(?:c\w*)?)?)?)?)?)?)(?=$|[\s'",:)])`
const BASE64 = String.raw`[A-Za-z0-9+/]{8,}={0,2}(?=$|[\s'",)])`
const POWERSHELL = /\b(?:powershell|pwsh)(?:\.exe)?/i
/** The switch (or any other that starts with -en) and its script: `-enc <base64>`, `'-enc','<base64>'`, `/enc <base64>`. */
const ENCODED = new RegExp(String.raw`(?<=[\s'",(])(?:${ENCODED_SWITCH}|-en\w*(?=[\s:]))[\s'",:@(]*(${BASE64})`, 'gi')
/**
 * The switch with anything else after it (a variable, a file, joined pieces), among PowerShell's own switches: what
 * follows -Command, -File or a script's name (`-NoProfile ./build.ps1 -e prod`) is not one.
 */
const ENCODED_VALUE = new RegExp(
  String.raw`${POWERSHELL.source}(?:[\s'",@(]+[-/]{1,2}(?!(?:c|co\w*|f|fi|fil|file)(?!\w))(?:(?:n\w*|[sm]ta|l|login|i|interactive)(?!\w)|(?!(?:n\w*|[sm]ta|l|login|i|interactive)(?!\w))\w+(?:(?::|[\s'",@(]+)(?![^\s'",@(]*\.ps1(?!\w))[^\s'",@(/-][^\s'",@(]*)?)){0,30}?[\s'",@(]+${ENCODED_SWITCH}(?![\s'",:@(]*${BASE64}(?!['"]?\s*[+.[]))`,
  'i'
)

/** Scripts passed base64-encoded (`powershell -enc …`), decoded; null for one that doesn't decode to text. */
export function encodedScripts(command: string): (string | null)[] {
  // A line break between the switch and its script doesn't hide it.
  const text = command.replace(/(\s-(?:e|ec|en\w*):?)[^\S\n]*\n\s*(?=['"]?[A-Za-z0-9+/]{8})/gi, '$1 ')
  return text.split(/[\n;|]/).flatMap((s) => {
    // `Start-Process -ArgumentList '-enc','…' powershell` has the program last.
    const at = /\b(?:start-process|saps)\b/i.test(s) && POWERSHELL.test(s) ? 0 : s.search(POWERSHELL)
    if (at < 0) return []
    return [...s.slice(at).matchAll(ENCODED)].map((m) => {
      const text = Buffer.from(m[1], 'base64').toString('utf16le')
      // eslint-disable-next-line no-control-regex
      return text && !/[\u0000-\u0008\u000e-\u001f�]/.test(text) ? text : null
    })
  })
}

/** Whether PowerShell gets an encoded script that isn't written in the command, so it can't be decoded. */
function encodedElsewhere(command: string): boolean {
  if (ENCODED_VALUE.test(command)) return true
  return command.split(/[\n;|]/).some((s) => {
    const name = s.search(POWERSHELL)
    if (name < 0 || !/\b(?:start-process|saps)\b/i.test(s)) return false
    return new RegExp(String.raw`-a\w*[\s'",:@(]+[^;|\n]{0,200}?(?<=[\s'",(])${ENCODED_SWITCH}(?![\s'",:@(]*${BASE64}(?!['"]?\s*[+.[]))`, 'i').test(s.slice(0, name))
  })
}

const RM_EXE = /(?<![\w.\-\\/$@])(rm|rmdir)\.exe(?![\w.\-\\/])/gi
/**
 * The command with programs and cmdlets by their bare names, for the checks that go by name:
 * `C:\Windows\System32\shutdown.exe`, `Microsoft.PowerShell.Management\Stop-Computer`, Git's `...\usr\bin\rm.exe`.
 */
const withBareNames = (text: string): string =>
  text
    .replace(/(?<![\w\\/.-])Microsoft\.PowerShell\.\w+\\/gi, '')
    .replace(/(?<![^\s"'|;&(){}=,])[^\s"'|;&(){}=,]*[\\/](?:(?:system32|syswow64|sysnative)[\\/]+(?=(?:shutdown|reg|logoff)(?:\.exe)?(?![\w.\\/-]))|usr[\\/]+bin[\\/]+(?=(?:rm|rmdir)(?:\.exe)?(?![\w.\\/-])))/gi, '')
    .replace(RM_EXE, '$1')

/** Absolute paths in a command that are not inside the project (plus "..", ~ and system variables). */
export function outsidePaths(command: string, root: string): string[] {
  const found: string[] = []
  // Quoted paths may contain spaces; check them whole, then look at the rest.
  // A second folder of the project in a list (`"C:\My App\lib;C:\My App\out"`): written short, a space in the project's path doesn't cut it.
  const listed = new RegExp(`;${root.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\\\\|\//g, '[\\\\/]')}(?=[\\\\/;]|$)`, 'gi')
  const rest = command.replace(QUOTED_PATH, (_m, _q: string, p: string) => {
    if (!isInside(root, resolve(p))) found.push(p)
    // What a `$(...)` in it runs is checked too (`"C:\App\$(Remove-Item C:\Windows)"`), and what follows the path when the
    // quotes hold a whole command: `cmd /c "C:\App\build.bat & del C:\Windows\x"`.
    const code = p.search(/\$[({]|[;|&]|[\s=,(>][a-z]:[\\/]/i)
    return code < 0 ? ' ' : ` ${p.slice(code).replace(listed, ';.')} `
  })
  for (const m of rest.matchAll(ABS_PATH)) {
    const p = m[1].replace(/[.:]+$/, '')
    if (!isInside(root, resolve(p))) found.push(p)
  }
  for (const [, p] of rest.matchAll(QUOTED_WHOLE)) {
    if (!isInside(root, resolve(root, p)) && (!p.startsWith('/') || rootFolderExists(root, p) || KNOWN_ROOT_START.test(p))) found.push(p)
  }
  for (const m of rest.matchAll(ROOT_PATH)) if (!isInside(root, resolve(root, m[1]))) found.push(m[1])
  for (const m of rest.matchAll(SLASH_UNC)) found.push(m[1])
  // Asked first, because the regex is slow on a very long text without a space.
  if (rest.includes('..')) for (const m of rest.matchAll(PARENT_PATH)) if (!isInside(root, resolve(root, m[1]))) found.push(m[1])
  for (const m of command.matchAll(BARE_DRIVE)) found.push(m[1])
  // On the whole command: a quoted `"/Program Files/x"` was taken out of `rest` above only when it starts with a drive.
  // Quoted ones are checked whole (they may contain spaces) and then left out of the unquoted check.
  const unquoted = command.replace(QUOTED_SLASH_ROOT, (whole, _q: string, p: string) => {
    if (!isInside(root, resolve(root, p)) && (rootFolderExists(root, p) || KNOWN_ROOT_START.test(p))) found.push(p)
    // A string that runs code (`"/x$(Remove-Item /Users/y)"`) stays in, so what it runs is checked too.
    return /\$[({]|`/.test(p) ? whole : ' '
  })
  for (const m of unquoted.matchAll(SLASH_ROOT)) {
    if (!isInside(root, resolve(root, m[1])) && rootFolderExists(root, m[1])) found.push(m[1])
  }
  for (const m of unquoted.matchAll(SLASH_ROOT_FOLDER)) if (!isInside(root, resolve(root, m[1]))) found.push(m[1])
  for (const m of command.matchAll(LONE_ROOT)) found.push(m[1])
  const moves = MOVES_LOCATION.test(command)
  for (const m of command.matchAll(VALUE_PARENT)) {
    // `$pwd\dist\..\cache` is worked out when nothing moved the current folder (the project's, where the command runs).
    const here = /^\$(?:pwd|\{pwd\})$/i.test(m[1]) && !moves
    if (!here || !isInside(root, resolve(root, '.' + m[2] + m[3]))) found.push(m[0])
  }
  const lookup = command.match(PARENT_LOOKUP)
  if (lookup) found.push(lookup[0])
  const drive = resolve(root).slice(0, 1).toLowerCase()
  for (const m of command.matchAll(DRIVE_RELATIVE)) {
    const own = m[1].toLowerCase() === drive
    // Only for a drive that is there (so `x ? b:c` in a one-liner is not one). On the project's own
    // drive it goes from the project folder (where the command runs), unless the command moved.
    if (!own && !driveExists(m[1])) continue
    if (moves || !own || !isInside(root, resolve(root, m[2]))) found.push(`${m[1]}:${m[2]}`)
  }
  const env = command.match(ENV_PATH)
  if (env) found.push(env[0].trim())
  return found
}

/**
 * The check for a start command the model wrote (its RUN: line), which "Run my app" later runs with
 * one click and no question: refused commands, and commands that hide what they run, are not taken.
 * Other risks are only pointed out, since starting an app can need the internet or a delete.
 */
export function classifyStartCommand(command: string, root: string): CommandVerdict {
  // `open:<file>` opens the file with its Windows program, which runs a .bat, .exe or shortcut:
  // only a web page inside the project is opened.
  if (command.startsWith('open:')) {
    const page = command.slice('open:'.length).trim()
    if (/\.html?$/i.test(page) && isInside(root, resolve(root, page))) return { verdict: 'ok' }
    return { verdict: 'refuse', reason: '"Run my app" only opens a web page (an .html file) that is in the project.' }
  }
  const v = classifyCommand(command, root)
  if (v.verdict === 'ask' && v.risks.some((r) => r.kind === 'hidden')) return { verdict: 'refuse', reason: v.risks.find((r) => r.kind === 'hidden')!.reason }
  return v
}

export function classifyCommand(command: string, root: string): CommandVerdict {
  let text = normalizeCommand(command)
  // The command and its decoded scripts as written.
  const scripts = [command]
  const risks: Risk[] = []
  const add = (kind: RiskKind, reason: string): void => {
    if (!risks.some((r) => r.kind === kind)) risks.push({ kind, reason })
  }
  // A script passed base64-encoded is checked as what it really runs.
  for (let depth = 0; depth < 3; depth++) {
    const inner = encodedScripts(text)
    if (!inner.length) break
    if (inner.includes(null)) add('hidden', 'This runs a hidden (encoded) script, so what it does can’t be checked first.')
    const decoded = inner.filter((s): s is string => s !== null)
    scripts.push(...decoded)
    text = [text, ...decoded.map(normalizeCommand)].join('\n')
  }
  const written = scripts.map((s) => normalizeCommand(withoutMentions(s))).join('\n')
  const code = withBareNames(written)
  // Only for the names, and not for one in a searched text: the paths are looked for in `scripts`, as written.
  const bare = code !== written
  const full = text
  if (bare) text = withBareNames(text)
  const hits = (r: Omit<Rule, 'reason'>): boolean => matches(r, text, code) || (bare && matches(r, full, code))

  const mention = SHUTDOWN.test(text) ? shutdownMention(bare ? withBareNames(command) : command) : null
  for (const r of REFUSE) if (hits(r) && !(mention && r.re === SHUTDOWN)) return { verdict: 'refuse', reason: r.reason }
  const findOutside = (parts: string[]): string[] =>
    // The drives twice: first so that the project's own path is known in them too, then for a path split by quotes or escapes.
    outsidePaths(parts.map((s) => withWindowsDrives(normalizeCommand(withOtherDashes(withMarkedRoot(withWindowsDrives(s), root), markRoot(root))))).join('\n'), markRoot(root)).map((p) => p.replaceAll(markRoot(root), () => root)).concat(ENV_IN_CODE.exec(code)?.[0] ?? [])
  let outside = findOutside(scripts)
  // `git -C sub clean` (with options in between) and `find . -delete`, and not only named in a searched text.
  const cleans = gitCommand(code, 'clean')
  const finds = laterInLine(code, /\bfind\b/, FIND_DELETES)
  const removes = (t: string): boolean => DELETE.test(t) || (finds && laterInLine(t, /\bfind\b/, FIND_DELETES)) || (cleans && gitCommand(t, 'clean'))
  const split = splitCommand(text, removes)
  let deleting = split.statements.filter((s) => s.deletes)
  // A delete written over more than one statement (`robocopy a "b;c" /MIR`) counts as the whole command.
  if (!deleting.length && removes(text)) deleting = [{ text, code: false, deletes: true }]
  const deletes = deleting.length > 0
  // `cd backend; Remove-Item dist; cd ..`: going back up at the end is not a place it deletes.
  const withoutCdUp = deletes && outside.length ? withoutLastCdUp(command.replace(CD_JOINED, '$1 ')) : null
  if (withoutCdUp !== null) outside = findOutside([withoutCdUp, ...scripts.slice(1)])
  // `p.parent.mkdir(); p.unlink()`: a one-liner's delete under another name, and the parent of some file. Asked about, not refused.
  const parentOfFile =
    !removes(text) && deleting.every((s) => s.code) && outside.every((p) => /^\.parent$/i.test(p)) && [...text.matchAll(new RegExp(PARENT_LOOKUP, 'gi'))].every((m) => /^\.parent$/i.test(m[0]))
  if (deletes && !outside.length && usesLinuxShell(code) && !ELSEWHERE.test(code)) outside.push(...(LINUX_FOLDER.exec(withWindowsDrives(code))?.slice(1) ?? []))
  if (deletes && outside.length && !parentOfFile) {
    return { verdict: 'refuse', reason: `It would delete something outside the project folder (${outside[0]}).` }
  }
  // An escaped quote (`"x`";$(...)"`) loses its escape in normalizeCommand, so the split may cut a text in two; a decoded script may hold one too.
  const exact = !/[`^]["'\u2018-\u201f]/.test(command) && text === normalizeCommand(command)
  const cut = deletes ? pathCut(text, deleting, split.names, exact) : null
  if (cut === 'above') {
    return { verdict: 'refuse', reason: 'It would delete something outside the project folder (the drive, your user folder or a parent folder, worked out while it runs).' }
  }
  for (const r of HIDDEN) if (hits(r)) add('hidden', r.reason)
  if (cut === 'unclear' || (deletes && outside.length)) add('hidden', 'This deletes files at a place worked out while it runs, so it can’t be checked first.')
  for (const r of ASK) if (hits(r)) add(r.kind, r.reason)
  if (mention === 'argument') add('system-settings', 'This has the word “shutdown” in it. Check that it only stops your app and not the computer.')
  if ((GLOBAL_PIP.test(text) || (PIP_INSTALL.test(code) && VERSION_PIP.test(code))) && !/\bactivate(\.ps1|\.bat)?\b/i.test(text)) {
    add('install-global', 'This installs Python packages for your whole computer, not just this project.')
  }
  if (outside.length) add('outside-project', `This touches something outside the project folder (${outside[0]}).`)
  else if (HOME_IN_CODE.test(code)) add('outside-project', 'This touches something outside the project folder (your user folder).')
  if (deletes) add('delete', 'This deletes files.')
  if (!risks.length) return { verdict: 'ok' }
  return { verdict: 'ask', kind: risks[0].kind, reason: risks[0].reason, risks }
}

export type ActionKind =
  | { type: 'read' }
  | { type: 'write' }
  | { type: 'delete' }
  | { type: 'command'; risk?: RiskKind }
  /** A tool from a tool server; `destructive` when the server says it may change things or run programs. */
  | { type: 'tool'; server: string; tool: string; destructive: boolean }
  /** Clicking and typing in the app's own page in check_page's hidden window (check_page with actions). */
  | { type: 'page' }
  /** Opening the owner's desktop app on the screen and clicking and typing in it (check_app, with or without steps). */
  | { type: 'app' }

/**
 * The "Allow for this task" key an action falls under. A server's ordinary tools share one key, so
 * one OK covers a whole analysis; each destructive tool has its own. Page actions have their own key,
 * so allowing them never allows file changes, and the other way round.
 */
export function approvalKey(action: ActionKind): string {
  switch (action.type) {
    case 'command':
      return action.risk ? `risk:${action.risk}` : 'commands'
    case 'tool':
      return action.destructive ? `tool:${action.server}:${action.tool}` : `tool:${action.server}`
    case 'page':
      return 'page'
    case 'app':
      return 'app'
    case 'delete':
      return 'delete'
    case 'read':
    case 'write':
      return 'files'
  }
}

/**
 * One OK never covers the next one, and "Allow for this task" does not apply: hidden code can be anything, and a desktop
 * app that is tried out runs with all of the owner's rights, with code that may have changed since the last time.
 */
export const askedEveryTime = (action: ActionKind): boolean => action.type === 'app' || (action.type === 'command' && action.risk === 'hidden')

/** Whether the owner must be asked, given the approval level and what they allowed for this task. */
export function needsApproval(level: ApprovalLevel, action: ActionKind, allowedForTask: ReadonlySet<string>): boolean {
  if (action.type === 'read') return false
  if (askedEveryTime(action)) return true
  if (allowedForTask.has(approvalKey(action))) return false
  switch (action.type) {
    case 'app':
    case 'delete':
      return true
    case 'write':
      return level === 'careful'
    case 'command':
      return action.risk !== undefined || level !== 'handsoff'
    case 'tool':
      return action.destructive || level !== 'handsoff'
    case 'page':
      // Only the owner's own page, in a sandboxed window whose requests that send data to the internet are blocked.
      return level === 'careful'
  }
}
