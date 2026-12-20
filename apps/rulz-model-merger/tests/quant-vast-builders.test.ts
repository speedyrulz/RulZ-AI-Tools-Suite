import { describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VAST, type QuantMeasureRequest } from '@shared/quant'
import { DEFAULT_SETTINGS } from '@shared/types'
import { validateMeasureRequest } from '../src/main/quant/measure'
import {
  buildOpenRentalsScript,
  buildRentalCheckScript,
  buildVastScript,
  HIDDEN_LINE,
  makeMasker,
  mapUploads,
  maskRentalFields,
  normalizeRemoteSource,
  normalizeVastRequest,
  parseOpenRentals,
  parseRentalCheck,
  parseSshKey,
  parseVastCheck,
  parseVastLine,
  parseVastOffer,
  remoteSourceOk,
  rentalEnv,
  rentalVerdict,
  maskJsonText,
  vastJobBlocks,
  vastListsKey,
  vastSourceName
} from '../src/main/quant/vast'
import { buildQuantStopScript } from '../src/main/quant/scripts'
import { wslEnv } from '../src/main/server/wsl'

const S = { ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '' }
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

  it('preserves existing WSLENV entries and adds the extra variables', () => {
    const env = wslEnv({ env: { HF_TOKEN: 'value' }, wslenv: ['HF_TOKEN/u'] }, { WSLENV: 'OLD/p' })
    expect(env.WSLENV).toBe('OLD/p:HF_TOKEN/u')
    expect(env.HF_TOKEN).toBe('value')
    expect(env.WSL_UTF8).toBe('1')
    expect(wslEnv({ env: { A: 'b' }, wslenv: ['A/u'] }, {}).WSLENV).toBe('A/u')
    expect(wslEnv(undefined, { WSLENV: 'OLD/p' }).WSLENV).toBe('OLD/p')
  })

  it('rentalEnv always passes all three names, a key that is not set as an empty string', () => {
    // An absent name would let mqo's load_secrets read that token from its own .env file and send it to the machine.
    expect(rentalEnv({ VAST_API_KEY: 'k1234567', HF_TOKEN: null, CIVITAI_TOKEN: '' })).toEqual({
      env: { VAST_API_KEY: 'k1234567', HF_TOKEN: '', CIVITAI_TOKEN: '' },
      wslenv: ['VAST_API_KEY/u', 'HF_TOKEN/u', 'CIVITAI_TOKEN/u']
    })
    expect(rentalEnv({})).toEqual({ env: { VAST_API_KEY: '', HF_TOKEN: '', CIVITAI_TOKEN: '' }, wslenv: ['VAST_API_KEY/u', 'HF_TOKEN/u', 'CIVITAI_TOKEN/u'] })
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

  it('the vast script: no systemd-run, the pid line before exec ssh-agent, and the dry run without an agent', () => {
    const run = buildVastScript(S, { cwd: '/r/q-1', installDir: '/i', dryRun: false })
    expect(run).not.toContain('systemd-run')
    expect(run.indexOf('echo "RULZ_PID=$$"')).toBeLessThan(run.indexOf('exec ssh-agent -- bash -c'))
    expect(run).toContain("'run' 'job.json'")
    expect(run).not.toContain('--dry-run')
    expect(run).not.toMatch(/\n[^\n]*&\s*$/m)
    const dry = buildVastScript(S, { cwd: '/r/q-1', installDir: '/i', dryRun: true })
    expect(dry).toContain("'--dry-run'")
    expect(dry).not.toContain('ssh-agent')
  })

  it('reads mqo vast lines', () => {
    expect(parseVastLine('Vast instance 555 created (mqo-measure-x-ab12cd34)')).toEqual({ kind: 'created', instanceId: 555, label: 'mqo-measure-x-ab12cd34' })
    expect(parseVastLine('Vast create response unclear; looking for instance labelled mqo-measure-x-ab12cd34')).toEqual({ kind: 'unclear', label: 'mqo-measure-x-ab12cd34' })
    expect(parseVastLine('RuntimeError: Vast create response was unclear and no instance labelled mqo-measure-x-ab12cd34 was found; check the vast.ai console')).toEqual({ kind: 'unclear', label: 'mqo-measure-x-ab12cd34' })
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

  it('the rental check uses mqo’s own label lookup and prints no key', () => {
    const sc = buildRentalCheckScript(S, '/i', { dirs: ['/home/j/.rulz-model-merger/quant/q-1'], labels: ['mqo-x-1'], always: true })
    expect(sc).toContain('vast._find_by_label(')
    expect(sc).toContain('reaper._gone(')
    expect(sc).toContain('vast._label(')
    expect(sc).toContain("'dir=/home/j/.rulz-model-merger/quant/q-1' 'label=mqo-x-1' 'always'")
    expect(sc).toContain('os.environ.get("VAST_API_KEY"')
    expect(sc).toContain('instanceGone')
    expect(sc).toContain('.rulz-rental-confirmed')
    expect(sc).not.toMatch(/print\([^)]*key/)
    expect(sc).not.toContain('f.write("destroyed")')
    expect(sc).not.toMatch(/open\(marker,\s*"w"/)
    const open = buildOpenRentalsScript()
    expect(open).toContain('.rulz-rental-confirmed')
    expect(open).toContain('[ "$S" = destroyed ]')
  })

  it('a gone instance id is proof only when the label lookup worked', () => {
    const row = (listed: string): string =>
      `RULZ_RENTAL|{"dir":"/d","run":"r1","state":"active","label":"mqo-x-r1","listed":${listed},"alive":${listed},"instance":9,"instanceGone":true}`
    expect(rentalVerdict(parseRentalCheck(row('null')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck(row('[]')), true)).toEqual({ destroyed: true, alive: [] })
  })

  it('the rental check takes the instance id only for a real, matching label', () => {
    const s = buildRentalCheckScript(S, '/i', { dirs: ['/home/u/.rulz-model-merger/quant/q-1'], labels: [], always: false })
    expect(s).toContain('isinstance(out["label"], str) and out["label"] and rr.get("label") == out["label"]')
    expect(s).toContain('out.get("instanceGone") is True and isinstance(out.get("listed"), list)')
    expect(s).not.toMatch(/\.mqo-[^"']*\.state["'], ["']w["']/)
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

  it('parses check rows and turns them into a verdict', () => {
    const rows = parseRentalCheck('noise\nRULZ_RENTAL|{"dir":"/d","run":"r1","state":"active","label":"mqo-x-r1","listed":[1],"alive":[]}\n')
    expect(rows[0]).toMatchObject({ dir: '/d', label: 'mqo-x-r1', listed: [1], alive: [] })
    expect(rentalVerdict(rows, true)).toEqual({ destroyed: true, alive: [] })
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"state":"active","label":"l","listed":[3],"alive":[3]}'), true)).toEqual({ destroyed: false, alive: [3] })
    // API not reachable: the marker decides; an active marker is not confirmed.
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"state":"destroyed","label":"l","listed":null,"alive":null}'), true).destroyed).toBe(true)
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"state":"active","label":"l","listed":null,"alive":null}'), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"error":"mqo or requests could not be loaded"}'), true).destroyed).toBe(false)
    expect(rentalVerdict([], false).destroyed).toBeNull()
    expect(rentalVerdict([], true).destroyed).toBe(false)
    // An empty label list is not proof. A known instance that is not _gone is alive. Positive evidence still wins.
    const empty = parseRentalCheck('RULZ_RENTAL|{"state":"active","listed":[],"alive":[],"instance":null,"instanceGone":null}')
    expect(empty[0].instanceGone).toBeNull()
    expect(rentalVerdict(empty, true)).toEqual({ destroyed: false, alive: null })
    expect(rentalVerdict(empty, false)).toEqual({ destroyed: null, alive: null })
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"state":"active","listed":[],"alive":[],"instance":555,"instanceGone":true}'), true)).toEqual({ destroyed: true, alive: [] })
    expect(rentalVerdict(parseRentalCheck('RULZ_RENTAL|{"state":"destroyed","listed":[],"alive":[],"instance":555,"instanceGone":false}'), true)).toEqual({ destroyed: false, alive: [555] })
    const leaked = maskRentalFields(
      { dir: '/d', run: 'r', state: 'active', label: 'mqo-vastkey-0123456789abcdef', listed: [], alive: [], instance: null, instanceGone: null, cost: null, error: 'boom vastkey-0123456789abcdef' },
      makeMasker(['vastkey-0123456789abcdef'])
    )
    expect(leaked.label).toBe(HIDDEN_LINE)
    expect(leaked.error).toBe(HIDDEN_LINE)
    expect(leaked.dir).toBe('/d')
  })

  it('requires every marker and pending create to have positive evidence', () => {
    const row = (o: object) => `RULZ_RENTAL|${JSON.stringify(o)}`
    const gone = { run: 'a', state: 'destroyed' }
    const unknown = { run: 'b', state: 'active', listed: [], alive: [] }
    const label = { listed: [4], alive: [] }
    expect(rentalVerdict(parseRentalCheck([row(gone), row(unknown), row(label)].join('\n')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck([row(gone), row({ listed: [], alive: [] })].join('\n')), true).destroyed).toBe(true)
    expect(rentalVerdict(parseRentalCheck([row(gone), row({ state: 'pending', listed: [], alive: [] })].join('\n')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck(row(label)), true).destroyed).toBe(true)
    const check = buildRentalCheckScript(S, '/i', { dirs: ['/d'], labels: [], always: false })
    expect(check).toContain('re.fullmatch(r"[A-Za-z0-9._-]+", run_id)')
    expect(check).toContain('".rulz-rental-confirmed-" + run_id')
    expect(check).toContain('.rulz-rental-pending-confirmed')
    expect(check).toContain('re.fullmatch(r"mqo-[A-Za-z0-9._-]+", label)')
    const scan = buildOpenRentalsScript()
    expect(scan).toContain('.rulz-rental-confirmed-$R')
    expect(scan).toContain('.rulz-rental-pending-confirmed')
    expect(scan).toContain('RULZ_SCANERR|folder resolution failed')
    expect(scan).toContain('RULZ_SCANERR|marker read failed')
    expect(scan).toContain('exit "$ERR"')
  })

  it('parses the open rentals, the WSL tools and the SSH key', () => {
    expect(parseOpenRentals('RULZ_OPEN|/a/b\nRULZ_OPEN|/a/b\r\nx\n')).toEqual(['/a/b'])
    const f = parseVastCheck('RULZ_VCHK_SSH=1\nRULZ_VCHK_SCP=1\nRULZ_VCHK_AGENT=1\nRULZ_VCHK_ADD=0\nRULZ_VCHK_KEY=1\nRULZ_VCHK_REQUESTS=2.3\nRULZ_VCHK_HUB=1.5.0 1\n')
    expect(f).toEqual({ ssh: true, scp: true, agent: false, sshKey: true, requests: '2.3', hub: '1.5.0', hubBuckets: true })
    expect(parseSshKey('RULZ_SSH_PUB=ssh-ed25519 AAAA+/= c\nRULZ_SSH_FP=256 SHA256:x c (ED25519)\n')).toEqual({ exists: true, publicKey: 'ssh-ed25519 AAAA+/= c', fingerprint: '256 SHA256:x c (ED25519)', error: null })
    expect(parseSshKey('').exists).toBe(false)
  })

  it('prints RULZ_SENT only after the kill', () => {
    const s = buildQuantStopScript(4242, 'INT', '987654')
    expect(s).toContain('/proc/4242/stat')
    expect(s).toContain(`[ "$ST" = '987654' ]`)
    expect(s).toContain('kill -s INT 4242')
    expect(s).toContain('echo RULZ_SENT')
    expect(s).toContain('RULZ_GONE')
    expect(s).not.toContain('|| true')
    expect(s).not.toMatch(/\ntrue\n/)
  })

  it('finds the public key in a vast.ai listing', () => {
    const pub = 'ssh-ed25519 AAAAx/y+z rulz'
    expect(vastListsKey(JSON.stringify({ keys: [{ ssh_key: 'ssh-ed25519 AAAAx/y+z other-comment' }] }), pub)).toBe(true)
    expect(vastListsKey('[{"public_key":"ssh-ed25519 AAAAx\\/y+z"}]', pub)).toBe(true)
    expect(vastListsKey('[]', pub)).toBe(false)
  })
})
