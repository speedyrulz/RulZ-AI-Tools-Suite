// What a report of a failed step hides and what it leaves readable (src/shared/flow/redact.ts). The keys here are made of
// pieces, so that no secret scanner takes this file for a leak.
import { describe, expect, it } from 'vitest'
import { BLOCK_HIDDEN, cleanError, cleanLine, cleanLines, LINE_HIDDEN, LINE_SHOWN, plain } from '../src/shared/flow/redact'

const HOME = 'C:\\Users\\Jeff'
const clean = (s: string, home = HOME): string => cleanLine(plain(s), home)

const BODY = 'a1B2c3D4e5F6g7H8i9J0'
const HF = 'hf_' + BODY + 'kLmN'
const SK = 'sk-' + BODY
const GHP = 'ghp_' + BODY
const HEX64 = '9f3a0c7e'.repeat(8)
const JWT = ['eyJ' + 'hbGciOiJIUzI1NiJ9', 'eyJ' + 'zdWIiOiIxIn0', 'c2lnbmF0dXJl'].join('.')

describe('the user\'s folder', () => {
  it.each([
    ['C:\\Users\\Jeff\\models\\a.safetensors', '%USERPROFILE%\\models\\a.safetensors'],
    ['c:\\users\\JEFF\\x', '%USERPROFILE%\\x'],
    ['C:/Users/Jeff/x', '%USERPROFILE%/x'],
    ['{"path": "C:\\\\Users\\\\Jeff\\\\x"}', '{"path": "%USERPROFILE%\\\\x"}'],
    ['/mnt/c/Users/Jeff/x and /c/Users/Jeff', '%USERPROFILE%/x and %USERPROFILE%'],
    ['file:///C:/Users/Jeff/x', 'file:///%USERPROFILE%/x'],
    ['C:\\Users\\Jeff is full. Free some space.', '%USERPROFILE% is full. Free some space.'],
    ['Cannot write to C:\\Users\\Jeff.', 'Cannot write to %USERPROFILE%.'],
    ['C:\\Users\\Jeff2\\x', 'C:\\Users\\%USERNAME%\\x'],
    ['C:\\Users\\Jeff2 is gone', 'C:\\Users\\%USERNAME% is gone'],
    ['D:\\Users\\Anna Smith\\pictures', 'D:\\Users\\%USERNAME%\\pictures'],
    ['C:\\Users\\Jeff Smith\\x', 'C:\\Users\\%USERNAME%\\x'],
    ['C:\\Users\\JEFFSM~1\\AppData', 'C:\\Users\\%USERNAME%\\AppData'],
    ['C:\\Users\\bob was not found, try again', 'C:\\Users\\%USERNAME% was not found, try again']
  ])('%s', (given, want) => expect(clean(given)).toBe(want))

  it('with a space in the name', () => {
    expect(clean('C:\\Users\\Jeff Smith\\x, C:\\Users\\Jeff Smith is full', 'C:\\Users\\Jeff Smith')).toBe('%USERPROFILE%\\x, %USERPROFILE% is full')
  })
})

describe('other spellings of a folder and a login', () => {
  it.each([
    ['{"path": "C:\\\\Users\\\\J\\u00fcrgen M\\u00fcller\\\\x"}', 'C:\\Users\\J\u00fcrgen M\u00fcller', '{"path": "%USERPROFILE%\\\\x"}'],
    ['C:\\Users\\\\u0418\\u0432\\u0430\\u043d\\x', 'C:\\Users\\\u0418\u0432\u0430\u043d', '%USERPROFILE%\\x'],
    ['/cygdrive/c/Users/Jeff Smith/x', 'C:\\Users\\Jeff Smith', '%USERPROFILE%/x'],
    ['GET /file?path=C%3A%5CUsers%5CJeff%20Smith%5Cx&n=1', 'C:\\Users\\Jeff Smith', 'GET /file?path=C%3A%5CUsers%5C%USERNAME%%5Cx&n=1'],
    ['curl -u jeff:Sup3rS3cretPw9 https://example.com/x', HOME, 'curl -u (hidden) https://example.com/x'],
    ['next?url=https%3A%2F%2Fjeff%3Apw%40host%2Fx', HOME, 'next?url=https%3A%2F%2F(hidden)%40host%2Fx']
  ])('%s', (given, home, want) => expect(clean(given, home)).toBe(want))

  it.each([
    "Command '['python', 'train.py', '--hf_token', 'abcd1234efgh']' returned non-zero exit status 1.",
    'os.environ["HF_TOKEN"] = "abcd1234efgh"',
    'secret_key=abcd1234efgh',
    'SECRET_KEY = "abcd1234efgh"',
    'token_value=abcd1234efgh'
  ])('%s', (given) => {
    expect(clean(given)).not.toContain('abcd1234')
    expect(clean(given)).toContain('(hidden)')
  })
})

describe('what is hidden', () => {
  it.each([
    [`Authorization: Bearer x`, 'x'],
    [`Authorization: Bearer ${BODY}`, BODY],
    [`sending Bearer ${BODY} to the host`, BODY],
    [`api_key=abc123def`, 'abc123def'],
    [`{"token": "plainword"}`, 'plainword'],
    [`{'password': 'two words here'}`, 'words here'],
    [`HF_TOKEN=${BODY}`, BODY],
    [`login --token ${BODY} --x`, BODY],
    [`using ${HF} now`, BODY],
    [`key ${SK}`, BODY],
    [`remote: ${GHP}`, BODY],
    [`cookie ${JWT}`, 'c2lnbmF0'],
    [`vast ${HEX64}`, HEX64],
    [`clone https://me:${BODY}@example.com/x.git`, BODY],
    [`GET https://example.com/a?sig=${BODY}`, BODY],
    [`with me:pass@host.example`, 'me:pass'],
    [`hook https://hooks.slack.com/services/T000/B000/abc`, 'T000'],
    [`hf_\u001b[31m${BODY}\u001b[0m and h\u200bf_${BODY}`, BODY]
  ])('%s', (given, secret) => {
    const out = clean(given)
    expect(out).not.toContain(secret)
    expect(out).toMatch(/hidden|\*\*\*/)
  })

  it('only the key where its form says where it is', () => {
    expect(clean(`using ${HF} now`)).toBe('using (hidden) now')
    expect(clean('HF_TOKEN=abc123def456 step 4')).toBe('HF_TOKEN=(hidden) step 4')
    expect(clean('Authorization: Bearer x')).toBe('Authorization: Bearer (hidden)')
    expect(clean('me:pass@host.example')).toBe(LINE_HIDDEN)
  })

  it('a private key over several lines, also when a part of it was cut off', () => {
    const begin = ['-----BEGIN ', 'PRIVATE ', 'KEY-----'].join('')
    const end = begin.replace('BEGIN', 'END')
    const body = ['MIIEvQIBADANBgkqhkiG9w0BAQEF', 'AASCBKcwggSjAgEAAoIBAQC7VJTU', 'Ab3=']
    expect(cleanLines(['before', begin, ...body, end, 'after'], HOME, 60)).toEqual(['before', BLOCK_HIDDEN, 'after'])
    expect(cleanLines([...body, end, 'after'], HOME, 60)).toEqual([BLOCK_HIDDEN, 'after'])
    expect(cleanLines(['before', begin, ...body], HOME, 60)).toEqual(['before', BLOCK_HIDDEN])
    // (the BEGIN is further up than the lines shown)
    expect(cleanLines([begin, ...Array(80).fill(body[0]), end, 'after'], HOME, 2)).toEqual([BLOCK_HIDDEN, 'after'])
  })

  it('leaves no piece of a key at the cut of a long line', () => {
    const long = 'x '.repeat(995) + HF
    expect(cleanLine(long, HOME)).not.toContain('hf_')
    const tail = `${HF} ${'y '.repeat(995)}`.slice(5)
    expect(cleanLine(tail, HOME, true)).not.toContain(BODY.slice(4))
  })

  it('in an error too', () => {
    expect(cleanError(`No file C:\\Users\\Jeff\\a\r\ntoken=${BODY}`, HOME)).toBe('No file %USERPROFILE%\\a\ntoken=(hidden)')
  })
})

describe('what stays', () => {
  it.each([
    'Loading sd_xl_base_1.0.safetensors (6.46 GB)',
    'RealisticVisionV60B1_v51HyperVAE.safetensors',
    'models\\hf_transformers\\config.json',
    'Caching latents: 100%|██████████| 240/240 [01:48<00:00,  2.21it/s]',
    'step 150/2000  loss 0.1234  lr 1.0e-04',
    'Traceback (most recent call last):',
    '  File "D:\\apps\\trainer\\venv\\Lib\\site-packages\\torch\\nn\\modules\\module.py", line 1532, in _wrapped_call_impl',
    '  File "/usr/lib/python3.11/site-packages/transformers/models/clip/modeling_clip.py", line 88, in forward',
    '    token = os.environ.get("HF_TOKEN")',
    'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB.',
    'pad_token: <pad>, eos_token_id=2, max_token_length: 225',
    'Invalid token: expired',
    'hub\\models--x\\snapshots\\' + '9f3a0c7e'.repeat(5) + '\\model.bin'
  ])('%s', (line) => expect(clean(line)).toBe(line))

  it('a long line is shown in part', () => {
    expect(clean('word '.repeat(400))).toHaveLength(LINE_SHOWN + 1)
  })
})

describe('the time it takes', () => {
  it('is well under a second for 100 of the worst lines', () => {
    const worst = ['a.', 'a:', 'token=', 'eyJ', 'C:\\Users\\a ', 'Bearer ', 'a1', 'hf_', 'a:/', 'http://', ' a', 'key: ', '-----BEGIN ']
    const lines = Array.from({ length: 100 }, (_, i) => worst[i % worst.length].repeat(20_000).slice(0, 20_000))
    const from = performance.now()
    cleanLines(lines, HOME, 100)
    expect(performance.now() - from).toBeLessThan(900)
  })
})
