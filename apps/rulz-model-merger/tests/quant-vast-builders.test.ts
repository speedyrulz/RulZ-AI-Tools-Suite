import { describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VAST, type QuantMeasureRequest } from '@shared/quant'
import { validateMeasureRequest } from '../src/main/quant/measure'
import {
  HIDDEN_LINE,
  makeMasker,
  mapUploads,
  normalizeRemoteSource,
  normalizeVastRequest,
  parseVastLine,
  parseVastOffer,
  parseVastTools,
  remoteSourceOk,
  maskJsonText,
  vastJobBlocks,
  vastAccountId,
  vastListsKey,
  vastSourceName
} from '../src/main/quant/vast'
import { keyEnv } from '../src/main/quant/winEngine'

const vreq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: 'C:\\w.json',
  prompts: ['a fox'],
  seeds: [1],
  device: { kind: 'gpu', index: 0 },
  target: 'vast',
  vast: { ...DEFAULT_VAST },
  ...over
})

describe('vast helpers', () => {
  it('parses the mqo offer', () => {
    expect(parseVastOffer('Offer 42: RTX 5090, $0.9/hour; estimate 2 hours, $1.8 (limit $3)')).toEqual({
      offerId: '42', gpuName: 'RTX 5090', dph: 0.9, estimateHours: 2, estimateUsd: 1.8, capUsd: 3
    })
    expect(parseVastOffer('Offer 7: RTX PRO 6000 WS, $1.234/hour; estimate 1.50 hours, $1.85 (limit $10.00)')?.gpuName).toBe('RTX PRO 6000 WS')
    expect(parseVastOffer('nothing here')).toBeNull()
  })

  it('keyEnv always sets all three names, a key that is not set as an empty string', () => {
    expect(keyEnv({ VAST_API_KEY: 'v' })).toEqual({ VAST_API_KEY: 'v', HF_TOKEN: '', CIVITAI_TOKEN: '' })
    expect(keyEnv({ VAST_API_KEY: 'v', HF_TOKEN: null, CIVITAI_TOKEN: 'c' })).toEqual({ VAST_API_KEY: 'v', HF_TOKEN: '', CIVITAI_TOKEN: 'c' })
    expect(keyEnv({})).toEqual({ VAST_API_KEY: '', HF_TOKEN: '', CIVITAI_TOKEN: '' })
  })

  it('masks every line that holds a stored key of 4 or more characters', () => {
    const mask = makeMasker(['abcdefgh1234', 'short', 'abcd', 'abc', null])
    expect(mask('ok line')).toBe('ok line')
    expect(mask('Bearer abcdefgh1234 here')).toBe(HIDDEN_LINE)
    expect(mask('a\nkey=abcdefgh1234\nb')).toBe(`a\n${HIDDEN_LINE}\nb`)
    expect(mask('short is fine')).toBe(HIDDEN_LINE)
    expect(mask('abcd here')).toBe(HIDDEN_LINE)
    expect(mask('abc stays')).toBe('abc stays')
  })

  it('maps the request to mqo job blocks', () => {
    const b = vastJobBlocks(vreq({ vast: { ...DEFAULT_VAST, excludeCountries: ['cn', 'RU'] }, build: { targets: [{ kind: 'vram_target', targetGb: 9, speedWeight: 0.5, tag: 't9' }], upload: 'hf-bucket:a/b' } }))
    expect((b.vast as Record<string, unknown>).exclude_countries).toEqual(['CN', 'RU'])
    expect(b.build).toEqual({ targets: [{ kind: 'vram_target', target_gb: 9, speed_weight: 0.5, tag: 't9' }], upload: 'hf-bucket:a/b' })
    expect(vastSourceName(vreq({ source: '', remoteSource: 'hf:o/r/sub/model.safetensors' }))).toBe('model.safetensors')
    expect(vastSourceName(vreq({ source: '', remoteSource: 'civitai:123' }))).toBe('123')
  })

  it('validates the vast request; a device is required and local memory fields do not apply', () => {
    expect(validateMeasureRequest(vreq({ device: null as never, memCapGb: -1 }))).toEqual(['Choose a GPU or the CPU.'])
    expect(validateMeasureRequest(vreq({ source: '', remoteSource: 'hf:o/r/x.safetensors' }))).toEqual([])
    expect(validateMeasureRequest(vreq({ source: '' }))).toContain('Choose the model file to measure.')
    expect(validateMeasureRequest(vreq({ target: 'moon' as never }))).toEqual(['Choose where the measurement runs.'])
    expect(validateMeasureRequest(vreq({ vast: null })).join(' ')).toMatch(/rental options/)
    expect(validateMeasureRequest(vreq({ vast: { ...DEFAULT_VAST, maxHours: 0 } })).join(' ')).toMatch(/time cap/)
    expect(validateMeasureRequest(vreq({ remoteSource: 'https://civitai.com/x?token=abc' })).join(' ')).toMatch(/model source/)
    expect(validateMeasureRequest(vreq({ extraSources: { 'vae/v.safetensors': 'file:///etc/passwd' } })).join(' ')).toMatch(/source of/)
    const all = (format: string): QuantMeasureRequest['build'] => ({ targets: [{ kind: 'all', format: format as 'w6a8' }], upload: 'hf-bucket:a/b' })
    expect(validateMeasureRequest(vreq({ vast: { ...DEFAULT_VAST, sendTokens: true }, build: all('w6a8') }))).toEqual([])
    expect(validateMeasureRequest(vreq({ build: all('bogus') }))).toContain('A build is either one format for all layers or a size target.')
    expect(validateMeasureRequest(vreq({ build: { targets: [{ kind: 'all', format: 'w6a8' }, { kind: 'all', format: 'w6a8' }], upload: 'hf-bucket:a/b' } })).join(' ')).toMatch(/same file/)
    expect(parseVastLine('[mqo] uploaded out/m_mqo_all_w6a8.safetensors')).toEqual({ kind: 'uploaded', name: 'm_mqo_all_w6a8.safetensors' })
    const dup = validateMeasureRequest(vreq({ build: { targets: [{ kind: 'all', format: 'nvfp4' }, { kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:a/b' } }))
    expect(dup.join(' ')).toMatch(/same file/)
    expect(validateMeasureRequest(vreq({ build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf:a/b' } })).join(' ')).toMatch(/bucket/)
    // The local check still runs for a local request.
    expect(validateMeasureRequest({ ...vreq(), target: 'local', device: null as never })).toContain('Choose a GPU or the CPU.')
  })

  it('accepts only the three remote source kinds', () => {
    expect(remoteSourceOk('hf:owner/repo/model.safetensors')).toBe(true)
    expect(remoteSourceOk('hf-bucket:owner/bucket/dir/model.safetensors')).toBe(true)
    expect(remoteSourceOk('civitai:123456')).toBe(true)
    expect(remoteSourceOk('hf:owner/repo/../x')).toBe(false)
    expect(remoteSourceOk('hf:owner/repo/a b')).toBe(false)
    expect(remoteSourceOk('/home/x.safetensors')).toBe(false)
    expect(remoteSourceOk('civitai:12?token=x')).toBe(false)
    expect(remoteSourceOk('hf:owner/repo@rev/path/model.safetensors')).toBe(true)
    expect(remoteSourceOk('hf:owner/repo@/file')).toBe(false)
    expect(remoteSourceOk('http://civitai.com/api/download/models/1')).toBe(false)
    expect(remoteSourceOk('https://evil.com/api/download/models/1')).toBe(false)
  })

  it('turns Civitai links into civitai:<id>, dropping the query (no token is kept)', () => {
    expect(normalizeRemoteSource('https://civitai.com/api/download/models/12345?token=abc')).toBe('civitai:12345')
    expect(normalizeRemoteSource('https://www.civitai.com/models/5/name?modelVersionId=8')).toBe('civitai:8')
    expect(normalizeRemoteSource('https://civitai.com/models/5/name')).toBeNull()
    const n = normalizeVastRequest(vreq({ remoteSource: 'https://civitai.com/api/download/models/9?token=zz', extraSources: { 'loras/a.safetensors': 'https://civitai.com/api/download/models/7', 'vae/v.safetensors': 'local' } }))
    expect(n.remoteSource).toBe('civitai:9')
    expect(n.extraSources).toEqual({ 'loras/a.safetensors': 'civitai:7', 'vae/v.safetensors': 'local' })
    expect(JSON.stringify(n)).not.toContain('token')
  })

  it('reads mqo vast lines', () => {
    expect(parseVastLine('Vast instance 555 created (mqo-measure-x-ab12cd34)')).toEqual({ kind: 'created', instanceId: 555, label: 'mqo-measure-x-ab12cd34' })
    expect(parseVastLine('Vast create response unclear; looking for instance labelled mqo-measure-x-ab12cd34')).toEqual({ kind: 'unclear', label: 'mqo-measure-x-ab12cd34' })
    // the engine after a stop, not an unclear answer of vast.ai
    expect(parseVastLine('Interrupted while renting; looking for instance labelled mqo-rmm-q-1-ab to destroy it')).toBeNull()
    expect(parseVastLine('RuntimeError: Vast create response was unclear and no instance labelled mqo-measure-x-ab12cd34 was found; check the vast.ai console')).toEqual({ kind: 'unclear', label: 'mqo-measure-x-ab12cd34' })
    expect(parseVastLine('mqo: error: Vast create response was unclear; destroyed instance(s) [5, 6] labelled mqo-rmm-q-1-ab')).toEqual({ kind: 'found', instanceIds: [5, 6] })
    expect(parseVastLine('Destroyed instance 7 (mqo-rmm-q-1-ab)')).toEqual({ kind: 'found', instanceIds: [7] })
    expect(parseVastLine('Could not destroy instance 8; run: vastai destroy instance 8')).toEqual({ kind: 'found', instanceIds: [8] })
    expect(parseVastLine('Instance rate $0.612/hour (used for the spend cap)')).toEqual({ kind: 'rate', rate: 0.612 })
    expect(parseVastLine('complete')).toEqual({ kind: 'status', status: 'complete' })
    expect(parseVastLine('Remote run reached its time or spend limit')).toEqual({ kind: 'capped' })
    expect(parseVastLine('Could not retrieve all remote results')).toEqual({ kind: 'notRetrieved' })
    expect(parseVastLine('[mqo] wrote /root/mqo-work/build/m_mqo_all_nvfp4.safetensors (123 bytes)')).toEqual({ kind: 'built', name: 'm_mqo_all_nvfp4.safetensors' })
    expect(parseVastLine('[mqo] uploaded out/m_mqo_all_nvfp4.safetensors')).toEqual({ kind: 'uploaded', name: 'm_mqo_all_nvfp4.safetensors' })
    expect(parseVastLine('[mqo] m_mqo_t9_mix.safetensors failed: RuntimeError: x')).toEqual({ kind: 'buildFailed', name: 'm_mqo_t9_mix.safetensors' })
    expect(parseVastLine('[mqo] wrote report.json')).toBeNull()
  })

  it('maps uploads.json', () => {
    expect(mapUploads({ files: [{ name: 'a', remote_path: 'p/a', bytes: 5, status: 'uploaded' }, { name: 'b', status: 'failed', error: 'E: x' }, { bad: 1 }] })).toEqual([
      { name: 'a', remotePath: 'p/a', bytes: 5, status: 'uploaded', error: null },
      { name: 'b', remotePath: null, bytes: null, status: 'failed', error: 'E: x' }
    ])
    expect(mapUploads(null)).toEqual([])
    const mask = makeMasker(['vastkey-0123456789abcdef'])
    const hidden = mapUploads(
      { files: [{ name: 'vastkey-0123456789abcdef.safetensors', remote_path: 'out/vastkey-0123456789abcdef', status: 'failed', error: 'upload failed vastkey-0123456789abcdef' }] },
      mask
    )
    expect(hidden).toEqual([{ name: HIDDEN_LINE, remotePath: HIDDEN_LINE, bytes: null, status: 'failed', error: HIDDEN_LINE }])
  })

  it('masks keys inside a JSON report without breaking it', () => {
    const KEY = 'hf_abcdEFGH1234"x\\y'
    const report = JSON.stringify({ model: `name ${KEY}`, [`k-${KEY}`]: 1, size: 12345678, list: ['ok', KEY] })
    const out = maskJsonText(report, [KEY, null, 'abc'])
    const parsed = JSON.parse(out) as Record<string, unknown>
    expect(out).not.toContain('hf_abcdEFGH1234')
    expect(parsed.model).toBe('name [hidden]')
    expect(parsed['k-[hidden]']).toBe(1)
    expect(parsed.size).toBe(12345678)
    expect(parsed.list).toEqual(['ok', '[hidden]'])
    // Keys that mask to the same name both stay; an own __proto__ key is kept as data.
    const clash = JSON.parse(maskJsonText('{"a-hf_abcdEFGH1234":1,"a-hf_zzzzEFGH9999":2,"__proto__":{"x":1}}', ['hf_abcdEFGH1234', 'hf_zzzzEFGH9999'])) as Record<string, unknown>
    expect(Object.keys(clash).sort()).toEqual(['__proto__', 'a-[hidden]', 'a-[hidden] (2)'])
    expect([clash['a-[hidden]'], clash['a-[hidden] (2)']].sort()).toEqual([1, 2])
    // No secret inside: the text comes back byte for byte, and a numeric-looking key never touches numbers.
    const plain = '{"a": 1234, "b": "x"}'
    expect(maskJsonText(plain, ['1234'])).toBe(plain)
    expect(maskJsonText(plain, [])).toBe(plain)
  })

  it('reads what ComfyUI\'s Python says about its packages; a cut answer is none', () => {
    expect(parseVastTools('RULZ_VCHK_REQUESTS=2.3\r\nRULZ_VCHK_HUB=1.5.0 1\r\n')).toEqual({ requests: '2.3', hub: '1.5.0', hubBuckets: true })
    expect(parseVastTools('RULZ_VCHK_REQUESTS=\nRULZ_VCHK_HUB=0.30.0 0\n')).toEqual({ requests: null, hub: '0.30.0', hubBuckets: false })
    expect(parseVastTools('RULZ_VCHK_REQUESTS=2.3\n')).toBeNull()
  })

  it('the account number of a key: a number only from a good answer, and never an error', async () => {
    const http = (status: number, text: string) => async (_m: string, url: string, headers: Record<string, string>) => {
      expect(url).toBe('https://console.vast.ai/api/v0/users/current/')
      expect(headers.Authorization).toBe('Bearer k')
      return { status, text }
    }
    expect(await vastAccountId('k', http(200, '{"id": 42, "api_key": "x"}'))).toBe('42')
    for (const [status, text] of [[403, '{"id": 42}'], [200, '<html>'], [200, '{"id": null}'], [200, 'null']] as const) expect(await vastAccountId('k', http(status, text))).toBeNull()
    expect(await vastAccountId('k', async () => Promise.reject(new Error('down')))).toBeNull()
  })

  it('finds the public key in a vast.ai listing', () => {
    const pub = 'ssh-ed25519 AAAAx/y+z rulz'
    expect(vastListsKey(JSON.stringify({ keys: [{ ssh_key: 'ssh-ed25519 AAAAx/y+z other-comment' }] }), pub)).toBe(true)
    expect(vastListsKey('[{"public_key":"ssh-ed25519 AAAAx\\/y+z"}]', pub)).toBe(true)
    expect(vastListsKey('[]', pub)).toBe(false)
  })
})
