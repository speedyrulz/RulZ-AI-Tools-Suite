// Function triage (0.111.0): reading REA's decompile_all files, the analysts' rules, library detection, the ranking,
// and the runner that drives decompile_all and caches what it read.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import {
  addressKey,
  apiName,
  constantKey,
  formatRanked,
  goalWords,
  isLibraryName,
  parsePseudocode,
  rankFunctions,
  stripHeader,
  summaryText,
  topicsOf,
  TOPICS,
  withAddressedStrings,
  type FnFeatures
} from '../src/main/re/triageRank'
import { bodyBytes, FunctionTriage, isMissingTool, listAnswer, reaJson, stringRows, subjectOf, type ReaRawCall } from '../src/main/re/triage'
import type { Embedder } from '../src/main/rag/embedder'
import { cleanBatchOptions, DEFAULT_BATCH_OPTIONS } from '@shared/batch'
import { DEFAULT_RE_SETTINGS, RE_SYSTEM_PROMPT, reStarterTools, runsWithoutAsking, TRIAGE_PROMPT, TRIAGE_TOOL, withTriage } from '@shared/re'
import { availableToolsOf, toolRequestOf } from '@shared/toolSession'
import type { McpServerStatus } from '@shared/types'

const root = mkdtempSync(join(tmpdir(), 'rulz-triage-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))
let n = 0
const folder = (): string => {
  const d = join(root, `t${n++}`)
  mkdirSync(d, { recursive: true })
  return d
}

const header = (name: string, address: string): string =>
  ['// rea decompile_all', `// name: ${name}`, `// address: ${address}`, '// pseudocode: provider-specific; not original source', '// body: available', ''].join('\n')

/** A small program as Ghidra would show it. */
const PROGRAM: { address: string; name: string; code: string }[] = [
  {
    address: '0x00401230',
    name: 'FUN_00401230',
    code: `undefined4 __cdecl FUN_00401230(HWND param_1)

{
  int iVar1;
  WCHAR local_208 [256];

  GetDlgItemTextW(param_1,0x3e9,local_208,0x100);
  iVar1 = FUN_00401100(local_208);
  if (iVar1 == 0) {
    MessageBoxW(param_1,L"Invalid serial number",L"Registration",0x10);
    return 0;
  }
  MessageBoxW(param_1,L"Thank you for registering!",L"Registration",0x40);
  return 1;
}`
  },
  {
    address: '0x00401100',
    name: 'FUN_00401100',
    code: `int __cdecl FUN_00401100(wchar_t *param_1)

{
  uint uVar1;
  int iVar2;

  uVar1 = 0x811c9dc5;
  for (iVar2 = 0; param_1[iVar2] != L'\\0'; iVar2 = iVar2 + 1) {
    uVar1 = (uVar1 ^ (int)param_1[iVar2]) * 0x1000193;
  }
  return (uint)(uVar1 == 0x5eadbeef);
}`
  },
  {
    address: '0x00402000',
    name: 'FUN_00402000',
    code: `void FUN_00402000(void)

{
  SOCKET s;
  sockaddr local_20;
  WSADATA local_1b0;

  WSAStartup(0x202,&local_1b0);
  s = socket(2,1,6);
  local_20.sa_family = 2;
  local_20.sa_data._0_2_ = htons(0x1bb);
  inet_pton(2,"10.0.0.5",local_20.sa_data + 2);
  connect(s,&local_20,0x10);
  send(s,s_Update_check_failed_00405010,0x18,0);
  return;
}`
  },
  {
    address: '0x00403000',
    name: 'FUN_00403000',
    code: `void FUN_00403000(undefined4 *param_1)

{
  *param_1 = 0x67452301;
  param_1[1] = 0xefcdab89;
  param_1[2] = 0x98badcfe;
  param_1[3] = 0x10325476;
  param_1[4] = 0;
  return;
}`
  },
  {
    address: '0x00403100',
    name: 'FUN_00403100',
    code: `void FUN_00403100(uint *param_1,int *param_2)

{
  uint uVar1;
  uint uVar2;
  uint uVar3;
  int iVar4;

  uVar1 = *param_1;
  uVar2 = param_1[1];
  uVar3 = 0;
  iVar4 = 0x20;
  do {
    uVar3 = uVar3 + -0x61c88647;
    uVar1 = uVar1 + ((uVar2 << 4) + *param_2 ^ uVar2 + uVar3 ^ (uVar2 >> 5) + param_2[1]);
    uVar2 = uVar2 + ((uVar1 << 4) + param_2[2] ^ uVar1 + uVar3 ^ (uVar1 >> 5) + param_2[3]);
    iVar4 = iVar4 + -1;
  } while (iVar4 != 0);
  *param_1 = uVar1;
  param_1[1] = uVar2;
  return;
}`
  },
  {
    address: '0x00404000',
    name: 'FUN_00404000',
    code: `void FUN_00404000(HKEY param_1)

{
  LSTATUS LVar1;
  HKEY local_8;

  LVar1 = (*_RegOpenKeyExW)((HKEY)0x80000001,L"Software\\\\Acme\\\\Widget",0,0x20019,&local_8);
  if (LVar1 == 0) {
    RegQueryValueExW(local_8,L"InstallDir",(LPDWORD)0x0,(LPDWORD)0x0,(LPBYTE)0x0,(LPDWORD)0x0);
    (*pcVar2)(local_8);
  }
  return;
}`
  },
  { address: '0x00405000', name: '__security_check_cookie', code: 'void __fastcall __security_check_cookie(uintptr_t param_1)\n\n{\n  if (param_1 == DAT_00408004) {\n    return;\n  }\n  __report_gsfailure();\n  return;\n}' },
  { address: '0x00405100', name: '_memset', code: 'void * __cdecl _memset(void *_Dst,int _Val,size_t _Size)\n\n{\n  /* many lines */\n  *(int *)_Dst = _Val;\n  return _Dst;\n}' },
  { address: '0x00405200', name: 'thunk_FUN_00402000', code: 'void thunk_FUN_00402000(void)\n\n{\n  FUN_00402000();\n  return;\n}' }
]

const features = (): FnFeatures[] => PROGRAM.map((p) => parsePseudocode(p.code, { address: p.address, name: p.name }))
const byName = (fns: FnFeatures[], name: string): FnFeatures => fns.find((f) => f.name === name)!

describe('reading pseudo-code', () => {
  it('drops REA\'s header lines', () => {
    expect(stripHeader(`${header('FUN_1', '0x1')}int FUN_1(void)\n{\n}`)).toBe('int FUN_1(void)\n{\n}')
  })

  it('finds calls, strings and constants, and leaves out keywords, Ghidra operators and its own name', () => {
    const f = features()
    const lic = byName(f, 'FUN_00401230')
    expect(lic.calls).toEqual(['GetDlgItemTextW', 'FUN_00401100', 'MessageBoxW'])
    expect(lic.strings).toEqual(['Invalid serial number', 'Registration', 'Thank you for registering!'])
    const net = byName(f, 'FUN_00402000')
    expect(net.calls).toEqual(['WSAStartup', 'socket', 'htons', 'inet_pton', 'connect', 'send'])
    // Ghidra's label for a string it did not inline.
    expect(net.strings).toContain('Update check failed')
    expect(net.strings).toContain('10.0.0.5')
    const reg = byName(f, 'FUN_00404000')
    // A call through a pointer to a named import counts; a call through a variable does not.
    expect(reg.calls).toEqual(['_RegOpenKeyExW', 'RegQueryValueExW'])
    expect(reg.strings).toContain('Software\\Acme\\Widget')
  })

  it('reads constants as unsigned values, negative ones too', () => {
    expect(constantKey('0x811c9dc5')).toBe('811c9dc5')
    expect(constantKey('-0x61c88647')).toBe('9e3779b9')
    expect(constantKey('1732584193')).toBe('67452301')
    expect(constantKey('0x20')).toBeNull()
    expect(byName(features(), 'FUN_00403100').constants).toContain('9e3779b9')
    expect(byName(features(), 'FUN_00403100').xors).toBe(4)
  })

  it('counts characters stored one at a time', () => {
    const f = parsePseudocode("void FUN_1(void)\n{\n  local_10[0] = 'k';\n  local_10[1] = 'e';\n  local_10[2] = 'y';\n  local_10[3] = '\\0';\n}", { address: '0x1', name: 'FUN_1' })
    expect(f.charStores).toBe(4)
  })

  it('leaves comments, operators and LOCK out of the calls, and notes data labels and Ghidra\'s library comment', () => {
    const f = parsePseudocode(
      `/* Library Function - Single Match
    __isa_available_init

   Library: Visual Studio 2019 Release */

int __isa_available_init(void)

{
  /* WARNING: Removing unreachable block (ram,0x14000a2b1) */
  LOCK();
  DAT_140021000 = ~(uVar1 | 0x10);
  UNLOCK();
  memcpy_s(&DAT_140021010,8,&DAT_140021000,8);
  uVar1 = ~FUN_140001000(1);
  return 0;
}`,
      { address: '0x14000a200', name: '__isa_available_init' }
    )
    expect(f.calls).toEqual(['memcpy_s', 'FUN_140001000'])
    expect(f.refs).toEqual(['140021000', '140021010'])
    expect(f.libraryMatch).toBe(true)
    expect(parsePseudocode('void A::~A(void)\n{\n  B::~B(this);\n}', { address: '0x1', name: 'A::~A' }).calls).toEqual(['B::~B'])
    expect(byName(features(), 'FUN_00401230').libraryMatch).toBe(false)
  })

  it('reads addresses the way REA and Ghidra write them', () => {
    expect(addressKey('0x00405010')).toBe('405010')
    expect(addressKey('ram:140017368')).toBe('140017368')
    expect(addressKey('00405010')).toBe('405010')
    expect(addressKey('nothing')).toBeNull()
  })

  it('adds the strings a function refers to only by address', () => {
    const f = parsePseudocode('void FUN_1(void)\n{\n  FUN_2(0x140017368);\n  FUN_2(&DAT_140017380);\n  FUN_2(0x140099999);\n}', { address: '0x1', name: 'FUN_1' })
    const table = new Map([
      ['140017368', 'Invalid license key'],
      ['140017380', 'License accepted']
    ])
    expect(withAddressedStrings(f, table).strings).toEqual(['Invalid license key', 'License accepted'])
    expect(withAddressedStrings(f, new Map())).toBe(f)
  })

  it('turns callee names into API names', () => {
    expect(apiName('thunk_FUN_00401000')).toBe('FUN_00401000')
    expect(apiName('__imp_RegOpenKeyExW')).toBe('RegOpenKeyExW')
    expect(apiName('_send@16')).toBe('send')
    expect(apiName('std::basic_string<char>::append')).toBe('append')
  })
})

describe('library and runtime code', () => {
  it('knows compiler, runtime and C library names', () => {
    for (const n of ['__security_check_cookie', '_memset', 'memcpy', 'thunk_FUN_00402000', 'FID_conflict:_memcpy', 'std::basic_string<char>::append', 'Catch@00401000', '__scrt_common_main_seh', '_initterm', '__cxa_atexit', 'operator_new']) {
      expect(isLibraryName(n), n).toBe(true)
    }
    for (const n of ['FUN_00401230', 'CheckLicense', 'main', 'WinMain', 'entry', 'decrypt_config']) expect(isLibraryName(n), n).toBe(false)
  })

  it('knows names with two leading underscores and import stubs, but not calls through an import', () => {
    for (const n of ['__dcrt_write_console', '__isa_available_init', 'VCRUNTIME140.DLL::__current_exception', 'KERNEL32.DLL::GetSystemTimeAsFileTime', 'libc.so.6::printf']) {
      expect(isLibraryName(n), n).toBe(true)
    }
    for (const n of ['__imp_RegOpenKeyExW', '_RegOpenKeyExW', 'CheckLicense']) expect(isLibraryName(n), n).toBe(false)
  })

  it('counts Ghidra\'s "Library Function" comment as library code', () => {
    const fns = [
      parsePseudocode('/* Library Function - Multiple Matches */\nvoid FUN_1(void)\n{\n  GetVolumeInformationW(0,0,0,0,0,0,0,0);\n}', { address: '0x1', name: 'FUN_1' }),
      parsePseudocode('void FUN_2(void)\n{\n  GetVolumeInformationW(0,0,0,0,0,0,0,0);\n}', { address: '0x2', name: 'FUN_2' })
    ]
    const r = rankFunctions(fns, { goal: 'find the licence check' })
    expect(r.map((x) => [x.fn.name, x.library])).toEqual([
      ['FUN_2', false],
      ['FUN_1', true]
    ])
    expect(formatRanked(r[1], 2)).toContain('likely library, runtime or import code')
  })
})

describe('goals', () => {
  it('turns on the topics a goal names', () => {
    expect(topicsOf('How does it validate license keys or serial numbers? Explain the algorithm.').map((t) => t.id)).toEqual(['license', 'crypto'])
    expect(topicsOf('which hosts, ports, URLs and protocols does it use').map((t) => t.id)).toEqual(['network'])
    expect(topicsOf('What does it do, how is it built, and which parts are most interesting?')).toEqual([])
  })

  it('does not turn on files for "read" alone, and leaves start-up APIs out of the licence rules', () => {
    expect(topicsOf('where does it read its settings from the registry').map((t) => t.id)).toEqual(['config'])
    expect(topicsOf('where is the config file read').map((t) => t.id)).toEqual(['config', 'file'])
    const rule = (id: string) => TOPICS.find((t) => t.id === id)!.apis!
    expect(rule('license').test('GetSystemTimeAsFileTime')).toBe(false)
    expect(rule('license').test('cpuid_basic_info')).toBe(false)
    expect(rule('license').test('GetSystemTime')).toBe(true)
    expect(rule('antidebug').test('cpuid_basic_info')).toBe(true)
  })

  it('leaves the target\'s path and common words out of the goal\'s own words', () => {
    expect(goalWords('Analyze C:\\Users\\me\\Widget.exe: where is the update checked?')).toEqual(['update', 'check'])
  })
})

describe('ranking', () => {
  it('puts the licence check and its algorithm first for a licence goal, and library code last', () => {
    const r = rankFunctions(features(), { goal: 'Analyze C:\\apps\\widget.exe: how does it validate license keys or serial numbers?' })
    expect(r[0].fn.name).toBe('FUN_00401230')
    expect(r.slice(0, 3).map((x) => x.fn.name)).toContain('FUN_00401100')
    expect(r.slice(-3).every((x) => x.library)).toBe(true)
    const line = formatRanked(r[0], 1)
    expect(line).toMatch(/^1\. 0x00401230 FUN_00401230: /)
    expect(line).toContain('calls GetDlgItemTextW')
    expect(line).toContain('"Invalid serial number"')
  })

  it('finds the network code for a network goal', () => {
    const r = rankFunctions(features(), { goal: 'Which hosts, ports, URLs and protocols does it use?' })
    expect(r[0].fn.name).toBe('FUN_00402000')
  })

  it('finds the hash and cipher constants for a crypto goal', () => {
    const r = rankFunctions(features(), { goal: 'Which hashing, encryption or encoding routines does it contain?' })
    expect(r.slice(0, 3).map((x) => x.fn.name)).toEqual(expect.arrayContaining(['FUN_00403000', 'FUN_00403100']))
    expect(formatRanked(r.find((x) => x.fn.name === 'FUN_00403100')!, 1)).toContain('0x9e3779b9 (TEA/XTEA delta)')
  })

  it('finds config code for a config goal', () => {
    const r = rankFunctions(features(), { goal: 'Which config files, registry keys and command-line switches does it read?' })
    expect(r[0].fn.name).toBe('FUN_00404000')
  })

  it('ranks the program\'s own code above library code when no topic is named', () => {
    const r = rankFunctions(features(), { goal: 'What does it do?' })
    const firstLib = r.findIndex((x) => x.library)
    expect(r.slice(0, firstLib).length).toBe(6)
  })

  it('adds closeness to the goal from embeddings', () => {
    const fns = features()
    const sims = fns.map((f) => (f.name === 'FUN_00404000' ? 0.9 : 0.2))
    const r = rankFunctions(fns, { goal: 'What does it do?', similarity: sims })
    expect(r[0].fn.name).toBe('FUN_00404000')
    expect(r[0].similarity).toBeCloseTo(0.9)
  })

  it('describes a function for the embedding model without made-up names', () => {
    const text = summaryText(byName(features(), 'FUN_00401230'))
    expect(text).not.toContain('FUN_00401230')
    expect(text).toContain('GetDlgItemTextW')
    expect(text).toContain('"Invalid serial number"')
  })
})

// ---------- the runner ----------

const SHA = 'ab'.repeat(32)

type StringRow = { address: string; value: string }

/**
 * A fake REA: a program is open, decompile_all writes the files in pieces of `limit`, and list_strings answers with
 * `strings`: whole (`inline`), as a summary paged with inspect_analysis_view (`paged`), or like REA 7.2 with a list
 * over its size budget, refusing `detail` and answering {summary, delivery} (`budget`).
 */
function fakeRea(
  opts: { open?: boolean; failResume?: number; program?: typeof PROGRAM; strings?: StringRow[] | Error; paged?: boolean; budget?: boolean; pagesEmpty?: boolean } = {}
): { call: ReaRawCall; calls: { tool: string; args: Record<string, unknown> }[] } {
  const calls: { tool: string; args: Record<string, unknown> }[] = []
  let failResume = opts.failResume ?? 0
  const prog = opts.program ?? PROGRAM
  const call: ReaRawCall = async (tool, args) => {
    calls.push({ tool, args })
    if (tool === 'binary_overview' || tool === 'current_document') {
      if (opts.open === false) return { isError: true, content: [{ type: 'text', text: 'No document is open.' }] }
      return { structuredContent: { subject: { identity: { kind: 'file', sha256: SHA }, name: 'widget.exe', local_path: 'C:\\apps\\widget.exe' }, normalized_result: 'widget.exe' } }
    }
    if (tool === 'list_strings') {
      const rows = opts.strings ?? []
      if (rows instanceof Error) return { isError: true, content: [{ type: 'text', text: rows.message }] }
      if (opts.budget) {
        if (args.detail) return { isError: true, content: [{ type: 'text', text: 'Unrecognized key: "detail"' }] }
        return {
          structuredContent: {
            summary: { subject: {}, normalized_result: { kind: 'summary', parent_evidence_id: 'ev_strings', summary: { collection: 'strings', row_count: rows.length } } },
            delivery: { kind: 'agent-budget-summary', budget_bytes: 32768, complete_bytes: 43938, evidence_id: 'ev_strings', retained: 'session' }
          }
        }
      }
      if (opts.paged) return { structuredContent: { normalized_result: { parent_evidence_id: 'ev_strings', summary: { collection: 'strings', row_count: rows.length } } } }
      return { structuredContent: { normalized_result: rows } }
    }
    if (tool === 'inspect_analysis_view') {
      const rows = opts.strings instanceof Error || opts.pagesEmpty ? [] : (opts.strings ?? [])
      const view = args.view as { offset: number; limit: number }
      const page = rows.slice(view.offset, view.offset + view.limit).map((record, i) => ({ source_index: view.offset + i, record }))
      return { structuredContent: { normalized_result: { kind: 'native-inventory', rows: page } } }
    }
    if (tool !== 'decompile_all') return { isError: true, content: [{ type: 'text', text: 'unexpected' }] }
    const out = args.output_directory as string
    if (args.resume && failResume > 0) {
      failResume--
      return { isError: true, content: [{ type: 'text', text: 'journal identity mismatch' }] }
    }
    if (!args.resume && existsSync(out)) return { isError: true, content: [{ type: 'text', text: 'output directory exists' }] }
    mkdirSync(join(out, 'functions'), { recursive: true })
    const done = existsSync(join(out, 'functions')) ? readdirSync(join(out, 'functions')).length : 0
    const todo = prog.slice(done, done + (args.limit as number))
    for (const p of todo) writeFileSync(join(out, 'functions', `${p.address}.c`), header(p.name, p.address) + p.code)
    const written = prog.slice(0, done + todo.length)
    writeFileSync(
      join(out, 'decompile-index.json'),
      JSON.stringify({
        version: 1,
        functions: written.map((p, i) => ({
          address: p.address,
          name: p.name,
          status: 'written',
          relative_path: `functions/${p.address}.c`,
          sha256: String(i).padStart(64, '0'),
          body: { available: true, ranges: [{ start: p.address, end: `0x${(parseInt(p.address, 16) + 0x3f).toString(16)}` }], non_contiguous: false }
        }))
      })
    )
    const remaining = prog.length - written.length
    return { structuredContent: { normalized_result: { counts: { selected: prog.length, requested: todo.length, remaining } } } }
  }
  return { call, calls }
}

/** A program with the C runtime linked in: Ghidra shows its strings only as addresses. */
const LINKED: typeof PROGRAM = [
  {
    address: '0x140001010',
    name: 'FUN_140001010',
    code: 'void FUN_140001010(char *param_1)\n\n{\n  int iVar1;\n\n  iVar1 = FUN_140001100(param_1);\n  if (iVar1 == 0) {\n    FUN_140004770(0x140017368);\n    return;\n  }\n  FUN_140004770(0x140017380);\n  return;\n}'
  },
  { address: '0x140001100', name: 'FUN_140001100', code: 'int FUN_140001100(char *param_1)\n\n{\n  return (int)(*param_1 == 0x41);\n}' },
  { address: '0x140004770', name: 'FUN_140004770', code: 'void FUN_140004770(undefined8 param_1)\n\n{\n  FUN_140004800(&DAT_140017400,param_1);\n  return;\n}' },
  { address: '0x140004800', name: 'FUN_140004800', code: 'void FUN_140004800(undefined8 param_1,undefined8 param_2)\n\n{\n  __stdio_common_vfprintf(0,param_1,param_2);\n  return;\n}' },
  { address: '0x140005000', name: 'FUN_140005000', code: 'void FUN_140005000(void)\n\n{\n  GetSystemTimeAsFileTime(&local_10);\n  cpuid_basic_info(0);\n  QueryPerformanceCounter(&local_18);\n  return;\n}' }
]
const LINKED_STRINGS: StringRow[] = [
  { address: '140017368', value: 'Invalid license key' },
  { address: '0x140017380', value: 'License accepted' },
  { address: 'ram:140017400', value: '%s\n' }
]

describe('the rank_functions runner', () => {
  it('reads REA\'s answers', () => {
    expect(reaJson({ content: [{ type: 'text', text: '{"a":1}' }] })).toEqual({ a: 1 })
    expect(reaJson({ structuredContent: { b: 2 }, content: [] })).toEqual({ b: 2 })
    expect(subjectOf({ subject: { identity: { sha256: SHA }, local_path: 'C:\\x\\y.exe' } })).toEqual({ sha256: SHA, name: 'y.exe' })
    expect(subjectOf({ subject: { identity: { kind: 'session' } } })).toBeNull()
    // REA 6.x
    expect(subjectOf({ subject: { digest: { sha256: `sha256:${SHA}` }, name: 'w.exe' } })).toEqual({ sha256: SHA, name: 'w.exe' })
    expect(stringRows([{ address: '0x1', value: 'a' }, { address: 2 }])).toEqual([{ address: '0x1', value: 'a' }])
    expect(stringRows({ rows: [{ source_index: 0, record: { address: '0x2', value: 'b' } }] })).toEqual([{ address: '0x2', value: 'b' }])
    expect(isMissingTool('Tool call failed: MCP error -32602: Tool decompile_all not found', 'decompile_all')).toBe(true)
    expect(isMissingTool('REA has no tool "decompile_all" (it may be an older version).', 'decompile_all')).toBe(true)
    expect(isMissingTool('Ghidra could not decompile_all functions: out of memory', 'decompile_all')).toBe(false)
    // list_strings answers: inline, a summary to page, REA 7.2's over-budget answer, or something else.
    expect(listAnswer({ normalized_result: [{ address: '0x1', value: 'a' }] })).toEqual({ rows: [{ address: '0x1', value: 'a' }] })
    expect(listAnswer({ normalized_result: { parent_evidence_id: 'ev_1', summary: { row_count: 7 } } })).toEqual({ parent: 'ev_1', total: 7 })
    expect(listAnswer({ summary: { normalized_result: { parent_evidence_id: 'ev_2', summary: { row_count: 3 } } }, delivery: { kind: 'agent-budget-summary', evidence_id: 'ev_2' } })).toEqual({ parent: 'ev_2', total: 3 })
    expect(listAnswer({ summary: { normalized_result: { kind: 'summary' } }, delivery: { kind: 'agent-budget-summary', evidence_id: 'ev_3' } })).toEqual({ parent: 'ev_3', total: null })
    expect(listAnswer({ normalized_result: { kind: 'something else' } })).toBeNull()
    expect(listAnswer(null)).toBeNull()
    expect(bodyBytes({ available: true, ranges: [{ start: 'ram:00401000', end: 'ram:0040100f' }, { start: '0x2000', end: '0x2001' }] })).toBe(18)
    expect(bodyBytes({ available: false })).toBeNull()
  })

  it('asks for an open program first', async () => {
    const t = new FunctionTriage({ dir: folder })
    const r = await t.run({ goal: 'licence' }, fakeRea({ open: false }).call)
    expect(r.isError).toBe(true)
    expect(r.text).toContain('rea__open_binary')
    expect((await t.run({}, fakeRea().call)).text).toContain('Give a goal')
  })

  it('asks current_document which program is open when binary_overview does not say', async () => {
    const dir = folder()
    const rea = fakeRea()
    const calls: string[] = []
    const call: ReaRawCall = async (tool, args, signal) => {
      calls.push(tool)
      if (tool === 'binary_overview') return { structuredContent: { subject: { identity: { kind: 'session' } } } }
      return rea.call(tool, args, signal)
    }
    const r = await new FunctionTriage({ dir: () => dir }).run({ goal: 'licence' }, call)
    expect(r.isError).toBe(false)
    expect(calls.slice(0, 3)).toEqual(['binary_overview', 'current_document', 'decompile_all'])
  })

  it('shows what REA said when it names no open program', async () => {
    const said = 'binary_overview failed: no target is open in this session. '.repeat(8)
    const call: ReaRawCall = async (tool) => ({ isError: true, content: [{ type: 'text', text: tool === 'binary_overview' ? said : 'current_document is not supported by ghidra' }] })
    const r = await new FunctionTriage({ dir: folder }).run({ goal: 'licence' }, call)
    expect(r.isError).toBe(true)
    expect(r.text).toContain('rea__open_binary')
    // binary_overview's answer, not current_document's, and more than 300 characters of it.
    expect(r.text).toContain(said.trim().slice(0, 400))
    expect(r.text).not.toContain('not supported by ghidra')
  })

  it('says which REA it needs when decompile_all is missing', async () => {
    const rea: ReaRawCall = async (tool) =>
      tool === 'binary_overview'
        ? { structuredContent: { subject: { digest: { sha256: SHA }, name: 'w.exe' } } }
        : { isError: true, content: [{ type: 'text', text: 'Tool call failed: MCP error -32602: Tool decompile_all not found' }] }
    const r = await new FunctionTriage({ dir: folder }).run({ goal: 'licence' }, rea)
    expect(r.isError).toBe(true)
    expect(r.text).toContain('needs REA 6.8.0 or newer')
  })

  it('looks up strings the code refers to only by address, once per program', async () => {
    const dir = folder()
    const rea = fakeRea({ program: LINKED, strings: LINKED_STRINGS })
    const r = await new FunctionTriage({ dir: () => dir }).run({ goal: 'find the licence check', limit: 5 }, rea.call)
    expect(r.isError).toBe(false)
    expect(r.text).toMatch(/\n1\. 0x140001010 FUN_140001010: .*"Invalid license key"/)
    // Start-up code (the system time, cpuid) is no licence evidence.
    expect(r.text).not.toMatch(/\n1\. 0x140005000/)
    expect(rea.calls.filter((c) => c.tool === 'list_strings')).toHaveLength(1)
    const again = fakeRea({ program: LINKED, strings: LINKED_STRINGS })
    const r2 = await new FunctionTriage({ dir: () => dir }).run({ goal: 'find the licence check', limit: 1 }, again.call)
    expect(r2.text).toContain('"Invalid license key"')
    expect(again.calls.map((c) => c.tool)).toEqual(['binary_overview'])
  })

  it('pages a long string list', async () => {
    const rea = fakeRea({ program: LINKED, strings: LINKED_STRINGS, paged: true })
    const r = await new FunctionTriage({ dir: folder }).run({ goal: 'find the licence check', limit: 1 }, rea.call)
    expect(r.text).toContain('"Invalid license key"')
    const page = rea.calls.find((c) => c.tool === 'inspect_analysis_view')!
    expect(page.args).toMatchObject({ source: { kind: 'retained-evidence', evidence_id: 'ev_strings' }, view: { kind: 'native-inventory', offset: 0 } })
    expect(rea.calls.find((c) => c.tool === 'list_strings')!.args).toEqual({ detail: 'summary' })
  })

  it('reads REA 7.2\'s answer for a list over its size budget, and an REA that refuses detail', async () => {
    const rea = fakeRea({ program: LINKED, strings: LINKED_STRINGS, budget: true })
    const r = await new FunctionTriage({ dir: folder }).run({ goal: 'find the licence check', limit: 1 }, rea.call)
    expect(r.text).toMatch(/\n1\. 0x140001010 FUN_140001010: .*"Invalid license key"/)
    expect(rea.calls.filter((c) => c.tool === 'list_strings').map((c) => c.args)).toEqual([{ detail: 'summary' }, {}])
    expect(rea.calls.some((c) => c.tool === 'inspect_analysis_view')).toBe(true)
  })

  it('reads again a list 0.112.0 saved, and keeps none it could not read', async () => {
    const dir = folder()
    await new FunctionTriage({ dir: () => dir }).run({ goal: 'find the licence check' }, fakeRea({ program: LINKED, strings: LINKED_STRINGS }).call)
    const saved = join(dir, SHA.slice(0, 32), 'strings.json')
    expect(existsSync(saved)).toBe(true)
    // What 0.112.0 left behind for a list over 32 KB: an empty list.
    writeFileSync(saved, JSON.stringify({ version: 1, items: {} }))
    const again = fakeRea({ program: LINKED, strings: LINKED_STRINGS })
    const r = await new FunctionTriage({ dir: () => dir }).run({ goal: 'find the licence check', limit: 1 }, again.call)
    expect(r.text).toContain('"Invalid license key"')
    expect(again.calls.filter((c) => c.tool === 'list_strings')).toHaveLength(1)

    // An answer in no known form, or pages with none of the strings REA counted: a note, and nothing saved.
    const odd = folder()
    const weird: ReaRawCall = async (tool, args, signal) =>
      tool === 'list_strings' ? { structuredContent: { normalized_result: { kind: 'unknown' } } } : fakeRea({ program: LINKED }).call(tool, args, signal)
    const r2 = await new FunctionTriage({ dir: () => odd }).run({ goal: 'find the licence check' }, weird)
    expect(r2.text).toContain('its answer was in a form rank_functions does not read')
    expect(existsSync(join(odd, SHA.slice(0, 32), 'strings.json'))).toBe(false)
    const empty = folder()
    const r3 = await new FunctionTriage({ dir: () => empty }).run({ goal: 'find the licence check' }, fakeRea({ program: LINKED, strings: LINKED_STRINGS, paged: true, pagesEmpty: true }).call)
    expect(r3.text).toContain('REA listed 3 strings, but none could be read from its pages')
    expect(existsSync(join(empty, SHA.slice(0, 32), 'strings.json'))).toBe(false)
  })

  it('ranks without them, and says so, when the string list fails', async () => {
    const dir = folder()
    const t = new FunctionTriage({ dir: () => dir })
    const rea = fakeRea({ program: LINKED, strings: new Error('Ghidra string listing failed') })
    const r = await t.run({ goal: 'find the licence check' }, rea.call)
    expect(r.isError).toBe(false)
    expect(r.text).toContain("REA's string list failed: Ghidra string listing failed")
    expect(r.text).not.toContain('Invalid license key')
    // Asked in both forms once, and not again in this run of the app.
    expect(rea.calls.filter((c) => c.tool === 'list_strings')).toHaveLength(2)
    await t.run({ goal: 'find the licence check' }, rea.call)
    expect(rea.calls.filter((c) => c.tool === 'list_strings')).toHaveLength(2)
  })

  it('decompiles the program once, ranks it, and answers later calls from the cache', async () => {
    const dir = folder()
    const t = new FunctionTriage({ dir: () => dir })
    const rea = fakeRea()
    const r = await t.run({ goal: 'how does it check the serial number?', limit: 3 }, rea.call)
    expect(r.isError).toBe(false)
    expect(r.text).toContain(`Ranked ${PROGRAM.length} functions of widget.exe`)
    expect(r.text).toContain('looked for: licence')
    expect(r.text).toContain('3 look like library or runtime code')
    expect(r.text).toMatch(/\n1\. 0x00401230 FUN_00401230: 64 bytes, 0 callers; calls GetDlgItemTextW/)
    expect(r.text).toContain('Showing 1-3:')
    expect(rea.calls.filter((c) => c.tool === 'decompile_all')).toHaveLength(1)
    // A new runner (the app started again) reads what is on disk: no decompiling.
    const again = fakeRea()
    const r2 = await new FunctionTriage({ dir: () => dir }).run({ goal: 'network hosts', offset: 1, limit: 2 }, again.call)
    expect(r2.text).toContain('Showing 2-3:')
    expect(again.calls.map((c) => c.tool)).toEqual(['binary_overview'])
  })

  it('stops when time is up and goes on at the next call', async () => {
    const dir = folder()
    let clock = 0
    const rea = fakeRea()
    const slow: ReaRawCall = async (tool, args, signal) => {
      if (tool === 'decompile_all') clock += 300_000
      return rea.call(tool, { ...args, limit: Math.min(args.limit as number, 4) }, signal)
    }
    const t = new FunctionTriage({ dir: () => dir, now: () => clock, budgetMs: 60_000 })
    const r = await t.run({ goal: 'licence' }, slow)
    expect(r.text).toContain(`Only 4 of ${PROGRAM.length} functions are decompiled so far`)
    const r2 = await t.run({ goal: 'licence' }, slow)
    expect(r2.text).toContain(`Only 8 of ${PROGRAM.length}`)
    const r3 = await t.run({ goal: 'licence' }, slow)
    expect(r3.text).not.toContain('Only ')
    expect(rea.calls.filter((c) => c.tool === 'decompile_all').map((c) => c.args.resume)).toEqual([false, true, true])
  })

  it('starts the export again once when REA cannot continue it', async () => {
    const dir = folder()
    const rea = fakeRea({ failResume: 1 })
    mkdirSync(join(dir, SHA.slice(0, 32), 'export'), { recursive: true })
    const r = await new FunctionTriage({ dir: () => dir }).run({ goal: 'licence' }, rea.call)
    expect(r.isError).toBe(false)
    expect(rea.calls.filter((c) => c.tool === 'decompile_all').map((c) => c.args.resume)).toEqual([true, false])
  })

  it('reports an export REA refuses', async () => {
    const dir = folder()
    const rea: ReaRawCall = async (tool) =>
      tool === 'binary_overview'
        ? { structuredContent: { subject: { identity: { sha256: SHA }, name: 'w.exe' } } }
        : { isError: true, content: [{ type: 'text', text: 'Ghidra is not installed' }] }
    const r = await new FunctionTriage({ dir: () => dir }).run({ goal: 'licence' }, rea)
    expect(r.isError).toBe(true)
    expect(r.text).toContain('Ghidra is not installed')
  })

  it('uses the embedding model when one is chosen, and keeps the vectors', async () => {
    const dir = folder()
    const embedded: string[] = []
    const embedder: Embedder = {
      name: () => 'nomic-embed-text-v1.5',
      dispose: () => undefined,
      embed: async (texts) => {
        embedded.push(...texts)
        // The registry function and the goal point the same way; everything else elsewhere.
        return texts.map((t) => Float32Array.from(/RegOpenKey|installation/.test(t) ? [1, 0] : [0, 1]))
      }
    }
    const t = new FunctionTriage({ dir: () => dir, embedder: () => embedder })
    const r = await t.run({ goal: 'where is the installation folder kept?', limit: 1 }, fakeRea().call)
    expect(r.text).toMatch(/\n1\. 0x00404000 FUN_00404000/)
    expect(embedded.some((x) => x.startsWith('search_document: '))).toBe(true)
    expect(embedded.at(-1)).toBe('search_query: where is the installation folder kept?')
    // Library code and functions with nothing named in them are not embedded.
    expect(embedded.some((x) => x.includes('security_check_cookie'))).toBe(false)
    const docs = embedded.filter((x) => x.startsWith('search_document: ')).length
    expect(readdirSync(join(dir, SHA.slice(0, 32)))).toContain('vectors-nomic-embed-text-v1.5.json')
    embedded.length = 0
    await new FunctionTriage({ dir: () => dir, embedder: () => embedder }).run({ goal: 'registry' }, fakeRea().call)
    expect(embedded).toEqual(['search_query: registry'])
    expect(docs).toBeGreaterThan(0)
  })

  it('ranks by the rules alone when the embedding model fails', async () => {
    const dir = folder()
    const embedder: Embedder = { name: () => 'bge-small', dispose: () => undefined, embed: async () => Promise.reject(new Error('no server')) }
    const r = await new FunctionTriage({ dir: () => dir, embedder: () => embedder }).run({ goal: 'licence' }, fakeRea().call)
    expect(r.isError).toBe(false)
    expect(r.text).toContain('The embedding model could not be used (no server)')
  })
})

describe('the triage switch', () => {
  const rulz: McpServerStatus = {
    name: 'rulz',
    transport: 'builtin',
    state: 'connected',
    log: [],
    tools: ['rank_functions', 'load_skill', 'list_directory'].map((n) => ({ qualifiedName: `rulz__${n}`, server: 'rulz', name: n, description: n, inputSchema: { type: 'object', properties: {} } }))
  }
  const settings = { disabledTools: [], toolsEnabled: true, toolMode: 'all' as const, toolBudgetTokens: 6000, re: { toolBudgetTokens: 16000 } }

  it('is on for interactive sessions by default and off for batch runs', () => {
    expect(DEFAULT_RE_SETTINGS.triage).toBe(true)
    expect(DEFAULT_BATCH_OPTIONS.triage).toBeUndefined()
    expect(cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, triage: true }).triage).toBe(true)
    expect(cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, triage: false })).not.toHaveProperty('triage')
  })

  it('offers the tool, starts with it loaded and adds the prompt line only with triage on', () => {
    expect(availableToolsOf([rulz], settings, {}).map((t) => t.name)).toEqual(['list_directory'])
    expect(availableToolsOf([rulz], settings, { triage: true }).map((t) => t.name)).toEqual(['rank_functions', 'list_directory'])
    expect(toolRequestOf([rulz], settings, [], { re: true, triage: true })).toMatchObject({ triage: true })
    expect(toolRequestOf([rulz], settings, [], { re: true })).not.toHaveProperty('triage')
    expect(reStarterTools(false, true)).toContain(TRIAGE_TOOL)
    expect(reStarterTools(true)).not.toContain(TRIAGE_TOOL)
    expect(withTriage(RE_SYSTEM_PROMPT, true)).toBe(`${RE_SYSTEM_PROMPT}\n\n${TRIAGE_PROMPT}`)
    expect(withTriage(RE_SYSTEM_PROMPT, false)).toBe(RE_SYSTEM_PROMPT)
  })

  it('runs unasked as static analysis, and for a rented model only with an REA of its own or the program it opened', () => {
    const tool = { server: 'rulz', name: 'rank_functions', qualifiedName: TRIAGE_TOOL }
    const s = { confirmToolCalls: true, allowedTools: [], re: { autoApproveStatic: true } }
    expect(runsWithoutAsking(s, tool, true)).toBe(true)
    expect(runsWithoutAsking({ ...s, re: { autoApproveStatic: false } }, tool, true)).toBe(false)
    const call = (rea: 'private' | 'opened' | 'other') => ({ args: '{"goal":"C:\\\\Windows"}', roots: ['C:\\task'], rea })
    expect(runsWithoutAsking(s, tool, true, call('private'))).toBe(true)
    expect(runsWithoutAsking(s, tool, true, call('opened'))).toBe(true)
    expect(runsWithoutAsking(s, tool, true, call('other'))).toBe(false)
  })
})
