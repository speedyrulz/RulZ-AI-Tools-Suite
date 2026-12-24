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
  reason: string
}

const matches = (rule: Pick<Rule, 're' | 'test'>, command: string): boolean => (rule.re ? rule.re.test(command) : false) || (rule.test?.(command) ?? false)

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
const DOWNLOAD = /\b(iwr|irm|curl|wget|invoke-webrequest|invoke-restmethod|start-bitstransfer|downloadstring|downloaddata|downloadfile)\b|\bcertutil(\.exe)?\b[^\n]*-urlcache\b|\bbitsadmin\b[^\n]*\/transfer\b/i
const RUN_TEXT = /\b(iex|invoke-expression)\b|\[scriptblock\]::create\b/i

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
    // (Not the time in `Get-Date -Format H:mm`, which can't name a drive.)
    re: /\bformat(\.com)?\s+(?!(?<=-format\s+)(?:h:mm|m:ss)(?![\w\\/]))[a-z]:|\b(format-volume|clear-disk|initialize-disk|remove-partition|new-partition|resize-partition|set-partition|diskpart|mkfs)\b|\bcipher(\.exe)?\s+\/w\b|\b(vssadmin|wbadmin)(\.exe)?\s+delete\b|\b(bcdedit|bootrec|bcdboot)\b/i,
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
    re: /\b(set|add|remove)-mppreference\b|\bnetsh(\.exe)?\s+(adv)?firewall\b[^\n]*\b(off|disable)|\bset-netfirewallprofile\b[^\n]*-enabled[\s:]+(\$?false|0)|\b(sc(\.exe)?\s+(stop|config|delete)|stop-service|set-service|spsv)\b[^\n]*\b(windefend|wscsvc|mpssvc|sense|wdnissvc|securityhealthservice)\b/i,
    reason: 'It would turn off security protection on this computer.'
  },
  {
    re: SHUTDOWN,
    reason: 'It would shut down, restart or sign out of the computer.'
  },
  {
    re: /\b(net(\.exe)?\s+(user|localgroup)\b[^\n]*\/(add|delete)|new-localuser|remove-localuser|add-localgroupmember)\b/i,
    reason: 'It would change the user accounts on this computer.'
  },
  {
    // Downloaded text run as code, wherever the two halves are (a pipe, a variable, a new line).
    test: (c) => DOWNLOAD.test(c) && RUN_TEXT.test(c),
    reason: 'It would download a script from the internet and run it without anyone checking it.'
  }
]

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
    // (Not .com: web addresses end in it.)
    test: (c) => DOWNLOAD.test(c) && /\.(ps1|psm1|bat|cmd|exe|msi|vbs|wsf|hta|scr)\b/i.test(c),
    reason: 'This downloads a program or script from the internet.'
  }
]

/** `git push`, with any options in between: `git -c "a b" --no-pager push`. Each place is tried once, so many options stay quick. */
function gitPush(command: string): boolean {
  const places = [...command.matchAll(/\bgit(?:\.exe)?/gi)].map((m) => m.index + m[0].length)
  const tried = new Set<number>()
  for (let at = places.pop(); at !== undefined; at = places.pop()) {
    if (tried.has(at)) continue
    tried.add(at)
    const matchAt = (re: RegExp): boolean => {
      re.lastIndex = at
      return re.test(command)
    }
    if (matchAt(/\s+push\b/iy)) return true
    for (const option of [/\s+-c\s+"[^"]*"/iy, /\s+-c\s+'[^']*'/iy, /\s+-c\s+\S+/iy, /\s+--?[\w-]+(?:=\S+)?/iy]) if (matchAt(option)) places.push(option.lastIndex)
  }
  return false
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
    kind: 'system-settings',
    re: /\bsetx(\.exe)?\b|\[(system\.)?environment\]::setenvironmentvariable\b[^\n]*(?:['"](machine|user)['"]|environmentvariabletarget\]::(machine|user)\b)|\bnet1?(\.exe)?\s+(stop|start|pause|continue)\b|\bset-executionpolicy\b|\bnetsh(\.exe)?\b|\bsc(\.exe)?\s+(config|create|delete|stop|start)\b|\b(new|set|remove|stop|start|restart|suspend)-service\b|\bschtasks(\.exe)?\b|\b(register|unregister|set)-scheduledtask\b|\bpowercfg\b|\bset-(date|timezone)\b|\btakeown\b|\bicacls\b|\b(new|set|remove)-netfirewallrule\b|\b(enable|disable)-windowsoptionalfeature\b|\bdism(\.exe)?\b/i,
    reason: 'This changes a Windows setting.'
  },
  {
    kind: 'internet',
    re: /\b(npm|yarn|pnpm)(\.cmd)?\s+publish\b|\btwine\s+upload\b|\bgh(\.exe)?\s+\w|\bdocker\s+push\b|\b(vercel|netlify|surge|firebase)(\.cmd)?\s+(deploy|publish|login|--prod)\b|\bnpx\s+(vercel|netlify|surge)\b|\bgh-pages\b|\b(scp|sftp|ftp|rsync|ssh)(\.exe)?\s|\bcurl(\.exe)?\b[^\n]*\s(-d|--data\S*|-F|--form|-T|--upload-file|-X\s*['"]?(POST|PUT|PATCH|DELETE))\b|\b(iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n]*(-method[\s:]+['"]?(post|put|patch|delete)\b|-body\b|-infile\b)|\b(iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget)\b[^\n]*https?:\/\/[^\s'"]*\$\(|\bsend-mailmessage\b/i,
    test: gitPush,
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

const DELETE = new RegExp(
  String.raw`${START}(remove-item|ri|rm|rmdir|rd|del|erase|rimraf)(?=$|[\s;&|)'"])|\bnpx\s+rimraf\b|\bgit\s+clean\b|\bshutil\.rmtree\b|\bos\.(remove|unlink|rmdir)\b|\bfs\.(rm|rmdir|unlink)(sync)?\b|\[(system\.)?io\.(file|directory)\]::delete\b|\brobocopy\b[^\n]*\s\/(mir|purge)\b`,
  'i'
)

const ENV_PATH =
  /\$\{?env:(userprofile|appdata|localappdata|programfiles|programdata|windir|systemroot|systemdrive|temp|tmp|homepath|homedrive|public|onedrive|allusersprofile)\b|%(userprofile|appdata|localappdata|programfiles|programdata|windir|systemroot|systemdrive|temp|tmp|homepath|homedrive|public|onedrive)%|\$home\b|\$profile\b|\[(system\.)?environment\]::getfolderpath\b|(^|[\s'"(=,;:])~(?=$|[\\/\s'";)])|\[(system\.)?environment\]::getenvironmentvariable\s*\(\s*['"](userprofile|appdata|localappdata|programfiles|programdata|windir|systemroot|systemdrive|temp|tmp|homepath|homedrive|public|onedrive|allusersprofile)['"]|(^|[\s'"(=,;])env:[\\/]?(userprofile|appdata|localappdata|programfiles|programdata|windir|systemroot|systemdrive|temp|tmp|homepath|homedrive|public|onedrive|allusersprofile)\b/i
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
function splitCommand(command: string): { statements: Statement[]; names: string } {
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
      ...shell.flatMap(shellStatements).map((text) => ({ text, code: false, deletes: DELETE.test(text) || ITEM_DELETE.test(text) })),
      ...code.flatMap((c) => c.split(/[;\n]/)).map((text) => ({ text, code: true, deletes: DELETE.test(text) || CODE_DELETE.test(text) || call.test(text) }))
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

/**
 * The command as it is checked (it still runs as written): typographic dashes and quotes become
 * plain ones (PowerShell treats them the same), backtick line continuations are joined, and escape
 * characters and empty quotes that can split a name (shut`down, shut^down, shut""down) are dropped.
 */
export function normalizeCommand(command: string): string {
  return command
    .replace(/[‐-―−]/g, '-')
    .replace(/[‘-‛]/g, "'")
    .replace(/[“-‟]/g, '"')
    .replace(/`\r?\n/g, ' ')
    .replace(/[`^]/g, '')
    .replace(/""|''/g, '')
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

/** `powershell -enc <base64>` (PowerShell takes -e, -ec and any start of -EncodedCommand). */
const ENCODED = /\b(?:powershell|pwsh)(?:\.exe)?['"]?[^\n;|]*?\s-(?:e|ec|en\w*)[\s:]+['"]?([A-Za-z0-9+/]{8,}={0,2})(?=$|[\s'"])/gi

/** Scripts passed base64-encoded (`powershell -enc …`), decoded; null for one that doesn't decode to text. */
export function encodedScripts(command: string): (string | null)[] {
  return [...command.matchAll(ENCODED)].map((m) => {
    const text = Buffer.from(m[1], 'base64').toString('utf16le')
    // eslint-disable-next-line no-control-regex
    return text && !/[\u0000-\u0008\u000e-\u001f�]/.test(text) ? text : null
  })
}

/** Absolute paths in a command that are not inside the project (plus "..", ~ and system variables). */
export function outsidePaths(command: string, root: string): string[] {
  const found: string[] = []
  // Quoted paths may contain spaces; check them whole, then look at the rest.
  const rest = command.replace(QUOTED_PATH, (_m, _q: string, p: string) => {
    if (!isInside(root, resolve(p))) found.push(p)
    // What a `$(...)` in it runs is checked too (`"C:\App\$(Remove-Item C:\Windows)"`).
    const code = p.search(/\$[({]/)
    return code < 0 ? ' ' : ` ${p.slice(code)} `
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
  for (const m of rest.matchAll(PARENT_PATH)) if (!isInside(root, resolve(root, m[1]))) found.push(m[1])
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

  const mention = SHUTDOWN.test(text) ? shutdownMention(command) : null
  for (const r of REFUSE) if (matches(r, text) && !(mention && r.re === SHUTDOWN)) return { verdict: 'refuse', reason: r.reason }
  const findOutside = (parts: string[]): string[] =>
    outsidePaths(parts.map((s) => normalizeCommand(withOtherDashes(withMarkedRoot(s, root), markRoot(root)))).join('\n'), markRoot(root)).map((p) => p.replaceAll(markRoot(root), () => root))
  let outside = findOutside(scripts)
  const split = splitCommand(text)
  let deleting = split.statements.filter((s) => s.deletes)
  // A delete written over more than one statement (`robocopy a "b;c" /MIR`) counts as the whole command.
  if (!deleting.length && DELETE.test(text)) deleting = [{ text, code: false, deletes: true }]
  const deletes = deleting.length > 0
  // `cd backend; Remove-Item dist; cd ..`: going back up at the end is not a place it deletes.
  const withoutCdUp = deletes && outside.length ? withoutLastCdUp(command) : null
  if (withoutCdUp !== null) outside = findOutside([withoutCdUp, ...scripts.slice(1)])
  // `p.parent.mkdir(); p.unlink()`: a one-liner's delete under another name, and the parent of some file. Asked about, not refused.
  const parentOfFile =
    !DELETE.test(text) && deleting.every((s) => s.code) && outside.every((p) => /^\.parent$/i.test(p)) && [...text.matchAll(new RegExp(PARENT_LOOKUP, 'gi'))].every((m) => /^\.parent$/i.test(m[0]))
  if (deletes && outside.length && !parentOfFile) {
    return { verdict: 'refuse', reason: `It would delete something outside the project folder (${outside[0]}).` }
  }
  // An escaped quote (`"x`";$(...)"`) loses its escape in normalizeCommand, so the split may cut a text in two; a decoded script may hold one too.
  const exact = !/[`^]["'\u2018-\u201f]/.test(command) && text === normalizeCommand(command)
  const cut = deletes ? pathCut(text, deleting, split.names, exact) : null
  if (cut === 'above') {
    return { verdict: 'refuse', reason: 'It would delete something outside the project folder (the drive, your user folder or a parent folder, worked out while it runs).' }
  }
  for (const r of HIDDEN) if (matches(r, text)) add('hidden', r.reason)
  if (cut === 'unclear' || (deletes && outside.length)) add('hidden', 'This deletes files at a place worked out while it runs, so it can’t be checked first.')
  for (const r of ASK) if (matches(r, text)) add(r.kind, r.reason)
  if (mention === 'argument') add('system-settings', 'This has the word “shutdown” in it. Check that it only stops your app and not the computer.')
  if (GLOBAL_PIP.test(text) && !/\bactivate(\.ps1|\.bat)?\b/i.test(text)) {
    add('install-global', 'This installs Python packages for your whole computer, not just this project.')
  }
  if (outside.length) add('outside-project', `This touches something outside the project folder (${outside[0]}).`)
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
