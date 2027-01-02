// Function triage (0.111.0): reads the pseudo-code REA's decompile_all wrote for every function of a program and ranks
// the functions by how likely they matter to the session's goal. Pure functions only: parsing one function file,
// the analysts' rules (API calls, strings and constants by topic), library detection and the ranking itself.
// The runner that asks REA for the files and caches them is in triage.ts.
// 0.112.0: strings Ghidra shows only as an address (0x140017368, DAT_140017368) are looked up in REA's string list,
// Ghidra's own "Library Function" comment and import stubs count as library code, comments are no longer read as code.

/** What one function's pseudo-code shows. */
export interface FnFeatures {
  address: string
  name: string
  /** Lines of pseudo-code (without REA's header). */
  lines: number
  /** Size of the function's body in bytes, from REA's index; null when unknown. */
  bytes: number | null
  /** Names the function calls, as written, each once. */
  calls: string[]
  /** String literals it uses, each once, cut to MAX_STRING characters. */
  strings: string[]
  /** Notable constants (unsigned, as hex text without 0x), each once. */
  constants: string[]
  /** XOR operators in the code. */
  xors: number
  /** Assignments of single characters (strings built on the stack). */
  charStores: number
  /** Addresses of data it refers to by label (DAT_00405010), as lowercase hex without 0x, each once. */
  refs: string[]
  /** Ghidra's function ID marked it as a known library function (its "Library Function" comment). */
  libraryMatch: boolean
}

export const MAX_STRING = 120
const MAX_STRINGS = 40
const MAX_CALLS = 80
const MAX_CONSTANTS = 64
const MAX_REFS = 64

// ---------- parsing ----------

const KEYWORDS = new Set(['if', 'while', 'for', 'switch', 'return', 'sizeof', 'case', 'do', 'else', 'goto', 'defined', 'alignof', '__alignof'])
/** Ghidra's own operators that look like calls. */
const GHIDRA_OPS = /^(CONCAT\d*|SUB\d*|ZEXT\d*|SEXT\d*|CARRY\d*|SCARRY\d*|SBORROW\d*|POPCOUNT|LZCOUNT|ABS|SQRT|NAN|ROUND|TRUNC|FLOAT\d*|halt_baddata|halt_unimplemented|software_bkpt|swi|trap|in|out|code|LOCK|UNLOCK|undefined\d*|bool|byte|char|short|int|long|uint|ulong|ushort|float|double|void)$/

function unescape(body: string): string {
  return body.replace(/\\(x[0-9a-fA-F]{1,4}|u[0-9a-fA-F]{4}|[0-7]{1,3}|.)/g, (_, e: string) => {
    if (e[0] === 'x' || e[0] === 'u') return String.fromCharCode(parseInt(e.slice(1), 16))
    if (/^[0-7]+$/.test(e)) return String.fromCharCode(parseInt(e, 8))
    return ({ n: '\n', r: '\r', t: '\t', '0': '\0' } as Record<string, string>)[e] ?? e
  })
}

const clip = (s: string): string => (s.length > MAX_STRING ? `${s.slice(0, MAX_STRING - 1)}…` : s)

/** An address as REA or Ghidra writes it (0x00405010, ram:00405010, 00405010) as lowercase hex without 0x or leading zeros. */
export function addressKey(text: string): string | null {
  const m = /([0-9a-fA-F]+)$/.exec(text.trim().replace(/^.*:/, '').replace(/^0x/i, ''))
  if (!m || m[1].length > 16) return null
  return BigInt(`0x${m[1]}`).toString(16)
}

/** The value of a hex or decimal number as unsigned 32-bit (or 64-bit for larger ones), as lowercase hex; null when too small to matter. */
export function constantKey(text: string): string | null {
  const neg = text.startsWith('-')
  const raw = neg ? text.slice(1) : text
  let v: bigint
  try {
    v = BigInt(raw)
  } catch {
    return null
  }
  if (neg) v = (v <= 0xffffffffn ? 0x100000000n : 0x10000000000000000n) - v
  if (v < 0x10000n || v > 0xffffffffffffffffn) return null
  return v.toString(16)
}

/** A function file of REA's decompile_all: its `//` header lines, then the pseudo-code. */
export function stripHeader(text: string): string {
  const lines = text.split(/\r?\n/)
  let i = 0
  while (i < lines.length && (lines[i].startsWith('//') || !lines[i].trim())) i++
  return lines.slice(i).join('\n')
}

/** Reads one function's pseudo-code (Ghidra's C-like output, as REA wrote it). */
export function parsePseudocode(code: string, fn: { address: string; name: string; bytes?: number | null }): FnFeatures {
  const strings = new Set<string>()
  // String literals ("…", L"…", u"…"), then taken out so their text is not read as code.
  const noStrings = code.replace(/(?:\b(?:L|u8|u|U))?"((?:[^"\\\n]|\\.)*)"/g, (_, body: string) => {
    const s = unescape(body).trim()
    if (s && strings.size < MAX_STRINGS) strings.add(clip(s))
    return '""'
  })
  // Ghidra's function ID names a known library function in a comment above it ("Library Function - Single Match").
  const libraryMatch = /\/\*[^*]*?\bLibrary Function\s*-/.test(noStrings)
  // Comments (Ghidra's warnings, plate comments) are not code: "Removing unreachable block (ram,0x…)" is no call.
  const noComments = noStrings.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, '')
  // Ghidra's labels for strings it did not inline: s_Trial_expired_00405010, u_Trial_expired_00405010.
  for (const m of noComments.matchAll(/\b[su]_([A-Za-z0-9_]+?)_[0-9a-fA-F]{6,16}\b/g)) {
    if (strings.size >= MAX_STRINGS) break
    const s = m[1].replace(/_/g, ' ').trim()
    if (s) strings.add(clip(s))
  }
  // Character literals: 'a' (strings built one byte at a time are a sign of hidden strings).
  let charStores = 0
  const code2 = noComments.replace(/=\s*'((?:[^'\\\n]|\\.){1,4})'\s*;/g, () => {
    charStores++
    return '= 0;'
  })
  const calls: string[] = []
  const seen = new Set<string>()
  const add = (name: string): void => {
    if (!name || seen.has(name) || calls.length >= MAX_CALLS) return
    seen.add(name)
    calls.push(name)
  }
  const lines = code2.split('\n')
  // The function's own name on its signature line is not a call.
  let signatureSkipped = false
  for (const line of lines) {
    // Calls through a pointer to a named import: (*_RegOpenKeyExW)(…) or (*__imp_send)(…).
    for (const m of line.matchAll(/\(\s*\*\s*(?:\(\s*\w+\s*\*+\s*\)\s*)?([A-Za-z_][\w:]*)\s*\)\s*\(/g)) {
      const n = m[1]
      if (!/^(?:pc|p|ppc|pp)?[A-Z]?Var\d+$|^param_\d+$|^local_\w+$|^[a-z]Stack_\w+$|^DAT_|^PTR_/.test(n)) add(n)
    }
    for (const m of line.matchAll(/(?<![\w.>~])(~?[A-Za-z_][\w:]*(?:<[^<>()]*>)?(?:::~?\w+)*)\s*\(/g)) {
      // ~name( is a destructor only with a class in front; ~FUN_1( is NOT of a call's result.
      const n = m[1].startsWith('~') && !m[1].includes('::') ? m[1].slice(1) : m[1]
      if (KEYWORDS.has(n) || GHIDRA_OPS.test(n)) continue
      if (!signatureSkipped && n === fn.name) {
        signatureSkipped = true
        continue
      }
      add(n)
    }
  }
  const constants = new Set<string>()
  for (const m of code2.matchAll(/(?<![\w.])(-?0x[0-9a-fA-F]+|-?\d{5,20})(?![\w.])/g)) {
    if (constants.size >= MAX_CONSTANTS) break
    const k = constantKey(m[1])
    if (k) constants.add(k)
  }
  const xors = (code2.match(/\^(?!\^)/g) ?? []).length
  const refs = new Set<string>()
  for (const m of code2.matchAll(/\bDAT_([0-9a-fA-F]{4,16})\b/g)) {
    if (refs.size >= MAX_REFS) break
    const k = addressKey(m[1])
    if (k) refs.add(k)
  }
  return {
    address: fn.address,
    name: fn.name,
    lines: lines.filter((l) => l.trim()).length,
    bytes: fn.bytes ?? null,
    calls,
    strings: [...strings],
    constants: [...constants],
    xors,
    charStores,
    refs: [...refs],
    libraryMatch
  }
}

/**
 * The function with the strings it refers to only by address (a number or a DAT_ label that is the address of a
 * string in REA's string list), after the ones written in its code. Unchanged when it has none.
 */
export function withAddressedStrings(fn: FnFeatures, table: ReadonlyMap<string, string>): FnFeatures {
  if (!table.size || fn.strings.length >= MAX_STRINGS) return fn
  const have = new Set(fn.strings)
  const add: string[] = []
  for (const k of [...fn.constants, ...(fn.refs ?? [])]) {
    const s = table.get(k)
    if (s === undefined) continue
    const t = clip(s.trim())
    if (!t || have.has(t)) continue
    have.add(t)
    add.push(t)
    if (fn.strings.length + add.length >= MAX_STRINGS) break
  }
  return add.length ? { ...fn, strings: [...fn.strings, ...add] } : fn
}

/** A callee name as an API name: no thunk_/__imp_ prefix, leading underscores, @N suffix or C++ scope. */
export function apiName(name: string): string {
  let n = name.replace(/^FID_conflict:/, '')
  const colon = n.lastIndexOf('::')
  if (colon >= 0) n = n.slice(colon + 2)
  n = n.replace(/^(?:thunk_)+/, '').replace(/^(?:__imp_|_imp__|imp_)/, '').replace(/@\d+$/, '').replace(/^_+/, '')
  return n
}

// ---------- library and runtime code ----------

const LIB_EXACT = new Set(
  (
    'memcpy memmove memset memcmp memchr strlen strnlen strcpy strncpy strcat strncat strcmp strncmp strchr strrchr strstr strdup ' +
    'wcslen wcsnlen wcscpy wcsncpy wcscat wcscmp wcsncmp wcschr wcsrchr wcsstr wmemcpy wmemset tolower toupper towlower towupper ' +
    'malloc calloc realloc free malloc_base free_base calloc_base realloc_base msize aligned_malloc aligned_free ' +
    'printf sprintf snprintf vsnprintf vsprintf fprintf vfprintf swprintf snwprintf vswprintf sscanf swscanf puts putchar ' +
    'atoi atol atoll strtol strtoul strtoll strtoull strtod atof itoa ltoa ultoa wtoi errno abort exit onexit atexit purecall ' +
    'initterm initterm_e terminate cexit c_exit amsg_exit getmainargs wgetmainargs set_app_type controlfp controlfp_s ' +
    'setusermatherr configthreadlocale p___argc p___argv p___wargv get_initial_narrow_environment get_initial_wide_environment ' +
    'set_fmode set_new_mode configure_narrow_argv configure_wide_argv initialize_narrow_environment initialize_wide_environment ' +
    'crt_atexit register_onexit_function execute_onexit_table initialize_onexit_table seh_filter_exe seh_filter_dll ' +
    'chkstk alloca_probe alloca_probe_8 alloca_probe_16 security_check_cookie security_init_cookie report_gsfailure ' +
    'GSHandlerCheck GSHandlerCheck_SEH C_specific_handler CxxFrameHandler CxxFrameHandler3 CxxFrameHandler4 CxxThrowException ' +
    'except_handler3 except_handler4 except_handler4_common EH_prolog local_unwind2 local_unwind4 global_unwind2 ' +
    'mainCRTStartup wmainCRTStartup WinMainCRTStartup wWinMainCRTStartup DllMainCRTStartup tmainCRTStartup ' +
    'pre_c_init pre_cpp_init invoke_main isa_available_init dyn_tls_init dyn_tls_dtor tlregdtor raise_securityfailure ' +
    'frame_dummy register_tm_clones deregister_tm_clones do_global_dtors_aux do_global_ctors_aux libc_csu_init libc_csu_fini ' +
    'stack_chk_fail stack_chk_fail_local cxa_atexit cxa_finalize cxa_allocate_exception cxa_throw cxa_begin_catch cxa_end_catch ' +
    'gxx_personality_v0 gmon_start start libc_start_main ' +
    'operator_new operator_delete'
  ).split(/\s+/)
)
const LIB_PREFIX = /^(?:security_|report_|scrt_|acrt_|vcrt_|crt_|crt|RTC_|std_|guard_|isa_|local_stdio|stdio_common|telemetry|mingw|gcc_|cxa_|gxx_|libc_|x86\.get_pc_thunk|stack_chk|FindPESection|ValidateImageBase|IsNonwritableInCurrentImage|IsProcessorFeaturePresent|Unwind@|Catch@|Catch_All@)/
const LIB_CONTAINS = /std::|__acrt|__crt_|__vcrt|Concurrency::|`(?:vftable|scalar|vector|eh vector|dynamic)|operator (?:new|delete)|\$LN\d|_RTC_/

/** Ghidra's name for an imported function's stub: VCRUNTIME140.DLL::__current_exception, libc.so.6::printf. */
const IMPORT_SCOPE = /^[\w.-]+\.(?:dll|drv|ocx|sys|exe|so(?:\.\d+)*|dylib)::/i

/** Does the name say this is compiler, runtime or C library code, or an import's stub? */
export function isLibraryName(name: string): boolean {
  if (/^thunk_/.test(name) || /^FID_conflict:/.test(name)) return true
  if (LIB_CONTAINS.test(name) || IMPORT_SCOPE.test(name)) return true
  // Two leading underscores are reserved for the compiler and its runtime (__dcrt_write_console); __imp_ is a call through an import.
  const colon = name.lastIndexOf('::')
  if (/^__(?!imp_)\w/.test(colon >= 0 ? name.slice(colon + 2) : name)) return true
  const n = apiName(name)
  return LIB_EXACT.has(n) || LIB_PREFIX.test(n) || LIB_PREFIX.test(name.replace(/^_+/, ''))
}

/** A name a decompiler made up (FUN_00401000), not one from the program's symbols. */
export const isGeneratedName = (name: string): boolean => /^(?:FUN|SUB|sub|fcn|func)_(?:0x)?[0-9a-fA-F]+$/.test(name) || /^thunk_FUN_/.test(name)

// ---------- the analysts' rules ----------

export interface Topic {
  id: string
  label: string
  /** Words in the goal that turn the topic on. */
  goal: RegExp
  /** API names (as apiName gives them) that count for it. */
  apis?: RegExp
  /** String literals that count for it. */
  strings?: RegExp
}

export const TOPICS: Topic[] = [
  {
    id: 'license',
    label: 'licence',
    goal: /\b(licen[cs]\w*|serials?|registration|register\w*|activat\w*|trial|product keys?|unlock\w*|keygen|crack\w*|validat\w*|passwords?|key checks?)\b/,
    // Not cpuid or GetSystemTimeAsFileTime: every MSVC program's start-up code calls them.
    apis: /^(GetVolumeInformation\w*|GetComputerName\w*|GetUserName\w*|GetSystemTime|GetLocalTime|GetDlgItemText\w*|GetWindowText\w*|SendDlgItemMessage\w*|lstrcmp\w*|CompareString\w*|GetAdaptersInfo|GetAdaptersAddresses|GetSystemFirmwareTable)$/i,
    strings: /licen[cs]e|serial|registration|registered|regist(?:er|ry) ?(?:code|key|name)|activat|trial|expire|evaluation|product key|invalid (?:key|code|serial|password)|wrong (?:key|serial|password|code)|incorrect|thank you for|purchase|unlock|demo version|full version|access denied|password/i
  },
  {
    id: 'crypto',
    label: 'crypto',
    goal: /\b(crypt\w*|encrypt\w*|decrypt\w*|hash\w*|cipher\w*|aes|des|rc4|md5|sha-?\d*|xor\w*|encod\w*|decod\w*|base64|checksums?|crc\d*|hmac|rsa|signatures?|random|key derivation|algorithms?)\b/,
    apis: /^(Crypt\w+|BCrypt\w+|NCrypt\w+|EVP_\w+|AES_\w+|SHA\d*_?\w*|MD5_?\w*|HMAC\w*|RAND_\w+|RSA_\w+|mbedtls_\w+|crypto_\w+|SystemFunction03[23]|RtlGenRandom|rand|srand)$/i,
    strings: /ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789|\b(?:aes|rijndael|sha-?\d+|md5|rc4|blowfish|chacha\d*|salsa20|crc-?\d*|base64|hmac|pbkdf2|bcrypt)\b|encrypt|decrypt|cipher/i
  },
  {
    id: 'hidden',
    label: 'hidden strings',
    goal: /\b(obfuscat\w*|deobfuscat\w*|hidden|hide|runtime|run time|stack strings?|decod\w*|decrypt\w*|packed|unpack\w*)\b/,
    apis: /^(VirtualAlloc\w*|VirtualProtect\w*|LoadLibrary\w*|GetProcAddress|LdrGetProcedureAddress|LdrLoadDll|GetModuleHandle\w*|RtlDecompressBuffer|CryptStringToBinary\w*)$/i
  },
  {
    id: 'network',
    label: 'network',
    goal: /\b(network\w*|hosts?|urls?|https?|sockets?|servers?|ports?|protocols?|download\w*|upload\w*|connect\w*|c2|beacon\w*|requests?|dns|ip|tcp|udp|web|internet|endpoints?|remote)\b/,
    apis: /^(WSA\w+|socket|connect|bind|listen|accept|send|sendto|recv|recvfrom|select|closesocket|shutdown|getaddrinfo|GetAddrInfo\w*|freeaddrinfo|gethostbyname|gethostbyaddr|gethostname|inet_\w+|Inet\w+|htons|htonl|ntohs|ntohl|Internet\w+|Http\w+|WinHttp\w+|URLDownloadTo\w+|URLOpen\w+|curl_\w+|SSL_\w+|BIO_\w+|DnsQuery\w*|getpeername|getsockname|setsockopt|ioctlsocket)$/i,
    strings: /https?:\/\/|ftp:\/\/|wss?:\/\/|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b[\w-]+\.(?:com|net|org|io|ru|cn|info|biz|xyz|top|de|uk|onion)\b|user-agent|\bhost:|^(?:GET|POST|PUT|DELETE|HEAD) |content-(?:type|length)|\bhttp\/1/i
  },
  {
    id: 'config',
    label: 'config',
    goal: /\b(config\w*|registry|settings?|environment|env|switch(?:es)?|options?|arguments?|command[- ]line|cli|ini|flags?|parameters?)\b/,
    apis: /^(Reg\w+|SHGetValue\w*|SHSetValue\w*|SHRegGet\w+|GetPrivateProfile\w+|WritePrivateProfile\w+|GetProfile\w+|GetEnvironmentVariable\w*|SetEnvironmentVariable\w*|ExpandEnvironmentStrings\w*|getenv|wgetenv|getenv_s|dupenv_s|GetCommandLine\w*|CommandLineToArgvW|p___argv|p___wargv|getopt\w*|SHGetFolderPath\w*|SHGetKnownFolderPath|SHGetSpecialFolderPath\w*)$/i,
    strings: /software\\|hkey_|\bhklm\b|\bhkcu\b|currentversion|^-{1,2}[a-z][\w-]{1,30}$|^\/[a-z?]{1,12}$|\.(?:ini|cfg|conf|json|xml|ya?ml|toml|reg)\b|%\w+%|appdata/i
  },
  {
    id: 'antidebug',
    label: 'anti-debugging',
    goal: /\b(debug\w*|anti[- ]?\w+|sandbox\w*|vm|virtual machines?|tamper\w*|protect\w*|detect\w*)\b/,
    apis: /^(IsDebuggerPresent|CheckRemoteDebuggerPresent|NtQueryInformationProcess|ZwQueryInformationProcess|NtSetInformationThread|ZwSetInformationThread|OutputDebugString\w*|QueryPerformanceCounter|NtQuerySystemInformation|FindWindow\w*|CreateToolhelp32Snapshot|Process32\w+|Module32\w+|BlockInput|SetUnhandledExceptionFilter|DebugActiveProcess|GetThreadContext|SetThreadContext|rdtsc|cpuid\w*|ptrace)$/i,
    strings: /ollydbg|x64dbg|x32dbg|windbg|\bida(?:q|w)?(?:64)?\.exe|ghidra|immunity|wireshark|procmon|process ?hacker|vmware|vbox|virtualbox|qemu|sandboxie|sbiedll|cuckoo|debugger|tracerpid/i
  },
  {
    id: 'file',
    label: 'files',
    // Not "read", "load" or "save" alone: settings are read from the registry too.
    goal: /\b(files?|file formats?|formats?|archives?|documents?|folders?|director(?:y|ies)|disk)\b/,
    apis: /^(CreateFile\w*|OpenFile|ReadFile\w*|WriteFile\w*|SetFilePointer\w*|GetFileSize\w*|CreateFileMapping\w*|MapViewOfFile\w*|DeleteFile\w*|CopyFile\w*|MoveFile\w*|FindFirstFile\w*|FindNextFile\w*|GetTempPath\w*|GetTempFileName\w*|fopen\w*|wfopen\w*|fread|fwrite|fseek|fseeki64|ftell|fgets|fputs|fclose|open|wopen|read|write|lseek|mmap)$/i,
    strings: /\.(?:dat|bin|sav|db|sqlite|zip|7z|rar|log|tmp|txt|csv|pak|bak)\b|^[a-z]:\\|^\\\\|\/(?:tmp|etc|var|home)\//i
  },
  {
    id: 'process',
    label: 'processes',
    goal: /\b(inject\w*|process\w*|persist\w*|services?|startup|spawn\w*|execut\w*|shell\w*|commands?|launch\w*|threads?|dlls?)\b/,
    apis: /^(CreateProcess\w*|ShellExecute\w*|WinExec|system|wsystem|popen|wpopen|exec\w*|fork|CreateRemoteThread\w*|VirtualAllocEx|WriteProcessMemory|ReadProcessMemory|OpenProcess|OpenThread|QueueUserAPC|NtCreateThreadEx|RtlCreateUserThread|SetWindowsHookEx\w*|CreateService\w*|OpenSCManager\w*|StartService\w*|ChangeServiceConfig\w*|OpenService\w*|TerminateProcess|ResumeThread|SuspendThread)$/i,
    strings: /\bcmd(?:\.exe)?\b|powershell|rundll32|regsvr32|schtasks|currentversion\\run|\\startup\\|svchost|\/bin\/sh|\/c /i
  },
  {
    id: 'ui',
    label: 'user interface',
    goal: /\b(dialogs?|windows?|ui|buttons?|message ?box(?:es)?|gui|menus?|forms?)\b/,
    apis: /^(MessageBox\w*|DialogBox\w*|CreateDialog\w*|CreateWindow\w*|GetDlgItem\w*|SetDlgItemText\w*|SetWindowText\w*|GetWindowText\w*|EndDialog|ShowWindow|RegisterClass\w*|DefWindowProc\w*|SendMessage\w*|PostMessage\w*)$/i
  }
]

/** Constants of well-known algorithms (unsigned hex, lowercase), with what they are. */
export const KNOWN_CONSTANTS: ReadonlyMap<string, string> = new Map([
  ['67452301', 'MD5/SHA-1 start value'],
  ['efcdab89', 'MD5/SHA-1 start value'],
  ['98badcfe', 'MD5/SHA-1 start value'],
  ['10325476', 'MD5/SHA-1 start value'],
  ['d76aa478', 'MD5 round constant'],
  ['c3d2e1f0', 'SHA-1 start value'],
  ['5a827999', 'SHA-1 round constant'],
  ['6ed9eba1', 'SHA-1 round constant'],
  ['8f1bbcdc', 'SHA-1 round constant'],
  ['ca62c1d6', 'SHA-1 round constant'],
  ['6a09e667', 'SHA-256 start value'],
  ['bb67ae85', 'SHA-256 start value'],
  ['428a2f98', 'SHA-256 round constant'],
  ['71374491', 'SHA-256 round constant'],
  ['6a09e667f3bcc908', 'SHA-512 start value'],
  ['428a2f98d728ae22', 'SHA-512 round constant'],
  ['edb88320', 'CRC-32 polynomial'],
  ['4c11db7', 'CRC-32 polynomial'],
  ['82f63b78', 'CRC-32C polynomial'],
  ['9e3779b9', 'TEA/XTEA delta'],
  ['c6ef3720', 'TEA sum'],
  ['811c9dc5', 'FNV-1 offset basis'],
  ['1000193', 'FNV prime'],
  ['cbf29ce484222325', 'FNV-1 64-bit offset basis'],
  ['100000001b3', 'FNV 64-bit prime'],
  ['cc9e2d51', 'MurmurHash3 constant'],
  ['1b873593', 'MurmurHash3 constant'],
  ['5bd1e995', 'MurmurHash2 constant'],
  ['9e3779b1', 'xxHash32 prime'],
  ['85ebca77', 'xxHash32 prime'],
  ['c2b2ae3d', 'xxHash32 prime'],
  ['9e3779b97f4a7c15', 'golden-ratio constant (64-bit hashing)'],
  ['243f6a88', 'Blowfish start value (pi)'],
  ['61707865', 'Salsa20/ChaCha constant "expa"'],
  ['3320646e', 'Salsa20/ChaCha constant "nd 3"'],
  ['79622d32', 'Salsa20/ChaCha constant "2-by"'],
  ['6b206574', 'Salsa20/ChaCha constant "te k"'],
  ['c66363a5', 'AES lookup table'],
  ['a56363c6', 'AES lookup table'],
  ['6c078965', 'Mersenne Twister constant'],
  ['9908b0df', 'Mersenne Twister constant'],
  ['41c64e6d', 'C rand() multiplier'],
  ['343fd', 'MSVC rand() multiplier'],
  ['269ec3', 'MSVC rand() increment']
])

/** The topics a goal asks about. */
export function topicsOf(goal: string): Topic[] {
  const g = goal.toLowerCase()
  return TOPICS.filter((t) => t.goal.test(g))
}

const STOP = new Set(
  'about after again also analyse analyze analysis and any are does each explain find from function functions have how into its look more most program show that the their them then there these this what when where which with would your code parts part built used uses using does work works make makes'.split(' ')
)

/** Rough stem, so "parsed" finds "parse" and "keys" finds "key". At least 3 letters stay: "p" of "ping" is in almost every name. */
const stem = (w: string): string => w.replace(/(?<=.{3})(?:ing|ed|es|s|er|ion|ions)$/, '')

/** The goal's own words worth looking for in names and strings (topic words and common words left out). */
export function goalWords(goal: string, topics: Topic[] = topicsOf(goal)): string[] {
  // A path or file name in the goal (the target) says nothing about which function.
  const text = goal.toLowerCase().replace(/[a-z]:\\\S*|\S*[\\/]\S*|\S+\.(?:exe|dll|sys|so|dylib|elf|bin|apk|jar|o|a|lib|out)\b/g, ' ')
  const words = text.match(/[a-z][a-z0-9_]{3,}/g) ?? []
  const out = new Set<string>()
  for (const w of words) {
    if (STOP.has(w) || topics.some((t) => t.goal.test(w))) continue
    out.add(stem(w))
  }
  return [...out].slice(0, 12)
}

// ---------- ranking ----------

export interface Ranked {
  fn: FnFeatures
  score: number
  library: boolean
  callers: number
  /** The calls, strings and constants that earned the score, for the reason line. */
  apis: string[]
  strings: string[]
  constants: string[]
  /** A high-ranked function this one calls, when that helped. */
  via: string | null
  similarity: number | null
}

export interface RankOptions {
  goal: string
  /** Cosine similarity of each function's summary to the goal (by index into the list), when an embedding model is used. */
  similarity?: (Float32Array | number[] | null)
}

/** Text that describes a function for the embedding model. */
export function summaryText(fn: FnFeatures): string {
  const parts = [isGeneratedName(fn.name) ? '' : `function ${fn.name}`]
  const apis = fn.calls.filter((c) => !isGeneratedName(c)).map(apiName).slice(0, 25)
  if (apis.length) parts.push(`calls ${apis.join(', ')}`)
  if (fn.strings.length) parts.push(`strings ${fn.strings.slice(0, 12).map((s) => JSON.stringify(s.slice(0, 60))).join(', ')}`)
  const known = fn.constants.map((c) => KNOWN_CONSTANTS.get(c)).filter((x): x is string => !!x)
  if (known.length) parts.push(`constants ${[...new Set(known)].join(', ')}`)
  if (fn.xors >= 3) parts.push('xor operations')
  return parts.filter(Boolean).join('; ').slice(0, 1500) || `function ${fn.name}`
}

const log2 = (x: number): number => Math.log(x) / Math.LN2

/** Ranks every function for the goal, best first. */
export function rankFunctions(fns: FnFeatures[], opts: RankOptions): Ranked[] {
  const topics = topicsOf(opts.goal)
  const words = goalWords(opts.goal, topics)
  // Callers by name: how many functions call each one.
  const callers = new Map<string, number>()
  for (const f of fns) for (const c of f.calls) callers.set(c, (callers.get(c) ?? 0) + 1)
  const byName = new Map<string, number>()
  fns.forEach((f, i) => byName.set(f.name, i))
  const sims = opts.similarity ?? null
  // Embedding similarity counts relative to the program's own spread: the median gives nothing, the 95th percentile the most.
  let p50 = 0
  let p95 = 1
  if (sims) {
    const sorted = Array.from(sims as ArrayLike<number>).filter((x) => Number.isFinite(x)).sort((a, b) => a - b)
    if (sorted.length) {
      p50 = sorted[Math.floor(sorted.length * 0.5)]
      p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]
    }
  }
  const base: Ranked[] = fns.map((fn, i) => {
    const library = fn.libraryMatch === true || isLibraryName(fn.name)
    const apis = fn.calls.map((c) => ({ raw: c, api: apiName(c) }))
    const hitApis = new Set<string>()
    const hitStrings = new Set<string>()
    const hitConstants = new Set<string>()
    let score = 0
    for (const t of topics) {
      let a = 0
      if (t.apis) for (const x of apis) if (t.apis.test(x.api) && a < 4) { hitApis.add(x.api); a++ }
      let s = 0
      if (t.strings) for (const x of fn.strings) if (t.strings.test(x) && s < 3) { hitStrings.add(x); s++ }
      score += a * 3 + s * 4
      if (t.id === 'crypto') {
        let k = 0
        for (const c of fn.constants) if (KNOWN_CONSTANTS.has(c) && k < 3) { hitConstants.add(c); k++ }
        score += k * 5 + Math.min(fn.xors, 10) * 0.2
      }
      if (t.id === 'hidden') {
        if (fn.xors >= 3) score += 2 + Math.min(fn.xors, 10) * 0.3
        if (fn.charStores >= 6) score += 3
      }
    }
    // The goal's own words in the function's name, calls or strings.
    if (words.length) {
      const hay = `${fn.name} ${apis.map((x) => x.api).join(' ')} ${fn.strings.join(' ')}`.toLowerCase()
      let w = 0
      for (const word of words) if (hay.includes(word) && w < 3) w++
      score += w * 2
    }
    // What makes any function worth a look: own API calls, strings, known constants, size, callers.
    const ownApis = new Set(apis.filter((x) => !isGeneratedName(x.raw) && !isLibraryName(x.raw)).map((x) => x.api))
    let known = 0
    for (const c of fn.constants) if (KNOWN_CONSTANTS.has(c)) known++
    const general =
      0.6 * Math.min(ownApis.size, 10) + 0.8 * Math.min(fn.strings.length, 6) + 3 * Math.min(known, 2) + 0.5 * log2(fn.lines + 1) + 0.5 * log2(1 + (callers.get(fn.name) ?? 0))
    score += topics.length || words.length ? 0.3 * general : general
    if (!topics.length && known) for (const c of fn.constants) if (KNOWN_CONSTANTS.has(c) && hitConstants.size < 2) hitConstants.add(c)
    let similarity: number | null = null
    if (sims) {
      const v = (sims as ArrayLike<number>)[i]
      if (Number.isFinite(v)) {
        similarity = v
        if (p95 > p50) score += 6 * Math.max(0, Math.min(1.5, (v - p50) / (p95 - p50)))
      }
    }
    if (fn.lines <= 3) score -= 1.5
    if (library) score = score * 0.15 - 2
    // Reason line: the hits first, then the function's other own calls and strings.
    const reasonApis = [...hitApis, ...[...ownApis].filter((a) => !hitApis.has(a))].slice(0, 3)
    const reasonStrings = [...hitStrings, ...fn.strings.filter((s) => !hitStrings.has(s))].slice(0, 2)
    return { fn, score, library, callers: callers.get(fn.name) ?? 0, apis: reasonApis, strings: reasonStrings, constants: [...hitConstants].slice(0, 2), via: null, similarity }
  })
  // A function that calls a high-scoring one shares a little of its score (the caller is often where the decision is made).
  const final = base.map((r) => {
    if (r.library) return r
    let best = 0
    let via: string | null = null
    for (const c of r.fn.calls) {
      const j = byName.get(c)
      if (j === undefined || base[j] === r || base[j].library) continue
      if (base[j].score > best) {
        best = base[j].score
        via = c
      }
    }
    const bonus = 0.35 * best
    return bonus > 0.5 ? { ...r, score: r.score + bonus, via } : r
  })
  return final.sort((a, b) => b.score - a.score || a.fn.address.localeCompare(b.fn.address))
}

/** One line per ranked function, for the model. */
export function formatRanked(r: Ranked, n: number): string {
  const size = r.fn.bytes != null ? `${r.fn.bytes} bytes` : `${r.fn.lines} lines`
  const bits = [`${size}, ${r.callers} caller${r.callers === 1 ? '' : 's'}`]
  if (r.library) bits.push('likely library, runtime or import code')
  if (r.apis.length) bits.push(`calls ${r.apis.join(', ')}`)
  if (r.strings.length) bits.push(`strings ${r.strings.map((s) => JSON.stringify(s.length > 48 ? `${s.slice(0, 47)}…` : s)).join(', ')}`)
  if (r.constants.length) bits.push(r.constants.map((c) => `0x${c} (${KNOWN_CONSTANTS.get(c)})`).join(', '))
  if (r.via) bits.push(`calls ${r.via}, ranked high`)
  return `${n}. ${r.fn.address} ${r.fn.name}: ${bits.join('; ')}`
}
