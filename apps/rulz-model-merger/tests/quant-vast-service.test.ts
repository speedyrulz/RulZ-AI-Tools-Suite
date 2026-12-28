import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_VAST, type QuantKeyName, type QuantKeysStatus, type QuantMeasureJob, type QuantMeasureRequest } from '@shared/quant'
import { KeyStore, type KeyEncryption } from '../src/main/keys'
import type { QuantKeysApi } from '../src/main/quant/service'
import { pythonOf } from '../src/main/server/launch'
import {
  asks,
  called,
  codes,
  destroyed,
  ended,
  everything,
  FINGERPRINT,
  HELPERS,
  HF_KEY,
  last,
  PUB,
  records,
  rented,
  reportObj,
  setupVast,
  startRun,
  tick,
  TOKENS,
  until,
  VAST_KEY,
  vreq,
  type ShortCall,
  type VastFake,
  type VastOptions
} from './quant-vast-fakes'

// Measuring on a rented vast.ai GPU, through the service. Fakes only: no program is started, no network, made-up keys.
// The rental records, quitting, crashes and the page's buttons are in quant-rental-service.test.ts.

// Real files and many small steps: under a loaded PC five seconds are not always enough.
vi.setConfig({ testTimeout: 30_000 })

const made: VastFake[] = []
function setup(opts: VastOptions = {}): VastFake {
  const f = setupVast(opts)
  made.push(f)
  return f
}
afterEach(async () => {
  for (const f of made.splice(0)) {
    for (const r of f.rentals) r.close(1)
    await f.svc.dispose()
    f.tree.cleanup()
  }
})
const model = (f: VastFake, rel: string): string => win32.join(f.tree.models, ...rel.split('/'))
const drop = (f: VastFake, rel: string): void => rmSync(model(f, rel))
const packs = (list: object[], missing: string[] = []): { code: number; stdout: string } => ({
  code: 0,
  stdout: `ComfyUI said something\n${JSON.stringify({ schema: 'mqo/1', kind: 'node-packs', packs: list, missing, builtin: 11 }, null, 2)}\n`
})
const pack = (over: object = {}): object => ({ name: 'OkPack', path: 'C:\\c\\custom_nodes\\OkPack', method: 'git', files: 5, bytes: 100, classes: ['Ok'], modified: [], problem: null, ...over })

describe('rentals are on', () => {
  it('no entry point refuses a rental any more, and none of them starts the engine or touches the network by itself', async () => {
    const f = setup()
    expect(codes(await f.svc.checkMeasure(vreq(f)))).not.toContain('block:vast-unavailable')
    expect((await f.svc.vastDryRun(vreq(f))).offerId).toBe('77')
    expect((await f.svc.keysStatus()).sshKey).toEqual({ exists: true, publicKey: PUB, fingerprint: FINGERPRINT })
    expect(await f.svc.rentals()).toEqual({ open: [], strangers: [], problems: [], checking: false, checkedAt: null })
    await f.svc.checkOpenRentals()
    expect(f.rentals).toEqual([])
    expect(f.mjobs).toEqual([])
    expect(f.http.every((h) => h.method === 'GET')).toBe(true)
    expect(f.svc.isBusy()).toBe(false)
  })
})

describe('checkMeasure on vast.ai', () => {
  it('a good request: no device or memory checks, the token note to confirm, upload bytes, no engine run', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(f))
    expect(codes(c)).toEqual([`confirm:${TOKENS}`])
    // the model (3000) and two extra files (1000 each)
    expect(c.uploadBytes).toBe(5000)
    expect(f.rentals).toHaveLength(0)
    // a local file over 2 GiB is worth a note
    truncateSync(model(f, 'diffusion_models/x.safetensors'), 3e9)
    const big = await f.svc.checkMeasure(vreq(f))
    expect(codes(big)).toEqual([`confirm:${TOKENS}`, 'info:upload-large'])
    expect(big.uploadBytes).toBe(3000002000)
  })

  it('sends no tokens by default, so there is no token note to confirm', async () => {
    expect(DEFAULT_VAST.sendTokens).toBe(false)
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(f, { vast: { ...DEFAULT_VAST }, confirmed: [] }))
    expect(codes(c)).toEqual([])
  })

  it('a remote model and a remote extra file need no local file', async () => {
    const f = setup()
    drop(f, 'vae/sub/vae.safetensors')
    const c = await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } }))
    expect(codes(c)).toEqual([`confirm:${TOKENS}`])
    expect(c.uploadBytes).toBe(1000)
    // The local model file is not inspected.
    expect(called(f, 'inspect')).toHaveLength(0)
  })

  it('with no remote source and no local source, returns extraFiles from the workflow and blocks with model-source-missing', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: undefined }))
    expect(c.extraFiles).toEqual([
      { comfyFolder: 'text_encoders', name: 'enc.safetensors', found: true },
      { comfyFolder: 'vae', name: 'sub/vae.safetensors', found: true }
    ])
    const missing = c.issues.find((i) => i.level === 'block' && i.code === 'model-source-missing')
    expect(missing?.message).toBe("Give the model's remote source, or pick This file.")
    expect(c.issues.filter((i) => i.code === 'invalid-request')).toEqual([])
    expect(called(f, 'inspect')).toHaveLength(0)
    expect(called(f, 'node-packs')).toHaveLength(0)

    const cNull = await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: null }))
    expect(cNull.issues.some((i) => i.level === 'block' && i.code === 'model-source-missing')).toBe(true)
    expect(cNull.extraFiles).toEqual(c.extraFiles)

    await expect(f.svc.vastDryRun(vreq(f, { source: '', remoteSource: undefined }))).rejects.toThrow(/Give the model's remote source/)
    await expect(f.svc.startMeasure(vreq(f, { source: '', remoteSource: undefined }))).rejects.toThrow(/Give the model's remote source/)
  })

  it('blocks a missing key, SSH key, tools, requests, and builds without HF_TOKEN or bucket', async () => {
    const f = setup()
    f.keys = {}
    f.ssh.exists = false
    rmSync(win32.join(f.tree.dir, 'OpenSSH', 'scp.exe'))
    f.tools = 'RULZ_VCHK_REQUESTS=\nRULZ_VCHK_HUB=\n'
    const c = await f.svc.checkMeasure(vreq(f, { build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } }))
    expect(codes(c)).toEqual(expect.arrayContaining(['block:vast-key-missing', 'block:hf-token-missing', 'block:ssh-missing', 'block:ssh-key-missing', 'block:python-requests', 'block:hf-hub-missing']))
    expect(c.issues.find((i) => i.code === 'ssh-missing')!.message).toMatch(/OpenSSH Client.*Optional features/)
    // a Python that does not answer is not "requests is there"
    f.tools = 'Traceback'
    expect(codes(await f.svc.checkMeasure(vreq(f)))).toContain('block:python-tools')
    f.keys = { VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY }
    const bad = await f.svc.checkMeasure(vreq(f, { vast: { ...DEFAULT_VAST, sendTokens: false, maxTotalUsd: 0 }, build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'nope' } }))
    const msgs = bad.issues.filter((i) => i.code === 'invalid-request').map((i) => i.message).join(' ')
    expect(msgs).toMatch(/spend cap/)
    expect(msgs).toMatch(/bucket/)
    expect(msgs).toMatch(/tokens must be sent/)
  })

  it('requires confirmation for custom node packs with counts, sizes and modified files; dry run works without ticks, start requires confirmation', async () => {
    const f = setup()
    // An unused custom node: only the pruned workflow (without it) goes to node-packs.
    const flow = JSON.parse(readFileSync(f.workflowPath, 'utf8'))
    flow['99'] = { class_type: 'UnusedCustomNode', inputs: {} }
    writeFileSync(f.workflowPath, JSON.stringify(flow))
    const kj = 'C:\\ai\\ComfyUI\\custom_nodes\\ComfyUI-KJNodes'
    const rz = 'C:\\ai\\ComfyUI\\custom_nodes\\ComfyUI-RulZnodes'
    f.nodePacksOut = packs([
      pack({ name: 'ComfyUI-KJNodes', path: kj, files: 77, bytes: 5 * 1024 * 1024 }),
      pack({ name: 'ComfyUI-RulZnodes', path: rz, files: 74, bytes: 4096, modified: ['nodes/a.py', 'web/b.js'] })
    ])
    const c = await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } }))
    const confirm = c.issues.find((i) => i.code.startsWith('node-packs-'))!
    expect(confirm.code).toMatch(/^node-packs-[0-9a-f]{12}$/)
    expect(codes(c)).toEqual([`confirm:${TOKENS}`, `confirm:${confirm.code}`])
    expect(confirm.message).toBe(
      `Send these node packs to the rented machine and install them there: ComfyUI-KJNodes (77 files, 5.0 MB), ComfyUI-RulZnodes (74 files, 4.0 KB, 2 files changed since the last commit: "nodes/a.py", "web/b.js"). Only each pack's own files are sent (git-tracked files or the pack's registry file list); files that look like keys or passwords are refused.`
    )
    // 1000 (one local extra file) + 5 MiB + 4 KiB
    expect(c.uploadBytes).toBe(1000 + 5 * 1024 * 1024 + 4096)
    const np = called(f, 'node-packs')[0]
    expect(np.args).toEqual(['node-packs', '--comfy-root', f.tree.comfy, '--workflow', win32.join(np.spec.cwd!, 'workflow.json')])
    expect(np.files.workflow).not.toHaveProperty('99')
    // It loads the user's custom nodes: no GPU, and no key goes along.
    expect(np.spec.env).toMatchObject({ CUDA_VISIBLE_DEVICES: '-1', VAST_API_KEY: '', HF_TOKEN: '', CIVITAI_TOKEN: '' })
    // Its folder is gone again.
    expect(() => readFileSync(win32.join(np.spec.cwd!, 'workflow.json'))).toThrow(/ENOENT/)

    // Dry run works before the user ticks confirm boxes (finds an offer only) and writes custom_node_packs to job.json.
    const offer = await f.svc.vastDryRun(vreq(f, { confirmed: [] }))
    expect(offer.offerId).toBe('77')
    const wanted = [{ name: 'ComfyUI-KJNodes', source: kj }, { name: 'ComfyUI-RulZnodes', source: rz }]
    expect(called(f, 'dry-run')[0].files.job.custom_node_packs).toEqual(wanted)

    // Real start refuses without the pack list's code in confirmed.
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [TOKENS] }))).rejects.toThrow(/Confirm first/)
    // A tick for an older list does not cover a changed one: the code differs.
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [TOKENS, 'node-packs-000000000000'] }))).rejects.toThrow(/Confirm first/)
    expect(f.rentals).toHaveLength(0)

    // Real start succeeds with the list's code in confirmed and writes custom_node_packs to job.json.
    const { p } = await startRun(f, { confirmed: [TOKENS, confirm.code] })
    expect(p.atStart.job.custom_node_packs).toEqual(wanted)
    p.close(1)
    await ended(f)
  })

  it('caps listed modified files at 5 with "and N more" in the node-packs confirm message', async () => {
    const f = setup()
    f.nodePacksOut = packs([pack({ name: 'DirtyPack', files: 20, bytes: 10 * 1024, modified: ['a.py', 'b.py', 'c.py', 'd.py', 'e.py', 'f.py', 'g.py'] })])
    const c = await f.svc.checkMeasure(vreq(f))
    const confirm = c.issues.find((i) => i.level === 'confirm' && i.code.startsWith('node-packs-'))!
    expect(confirm.message).toContain('DirtyPack (20 files, 10.0 KB, 7 files changed since the last commit: "a.py", "b.py", "c.py", "d.py", "e.py", and 2 more)')
    expect(confirm.message).not.toContain('f.py')
  })

  it('blocks missing node classes, pack problems, oversized packs, and node-packs command failures (masking keys)', async () => {
    const f = setup()
    f.nodePacksOut = packs([pack()], ['MysteryNode'])
    const miss = await f.svc.checkMeasure(vreq(f))
    expect(codes(miss)).toContain('block:node-missing')
    expect(codes(miss).some((c) => c.startsWith('confirm:node-packs'))).toBe(false)
    expect(miss.issues.find((i) => i.code === 'node-missing')!.message).toBe('The workflow uses MysteryNode, which is not installed in your ComfyUI either, so a rented machine cannot run it.')

    f.nodePacksOut = packs([pack({ name: 'LeakyPack', problem: 'LeakyPack has an API token in config.json.' })])
    const prob = await f.svc.checkMeasure(vreq(f))
    expect(codes(prob)).toContain('block:pack-problem')
    expect(codes(prob).some((c) => c.startsWith('confirm:node-packs'))).toBe(false)
    expect(prob.issues.find((i) => i.code === 'pack-problem')!.message).toBe('LeakyPack has an API token in config.json.')

    f.nodePacksOut = packs([pack({ name: 'HugePack', files: 10, bytes: 801 * 1024 * 1024 })])
    const big = await f.svc.checkMeasure(vreq(f))
    expect(codes(big)).toContain('block:packs-too-large')
    expect(codes(big).some((c) => c.startsWith('confirm:node-packs'))).toBe(false)

    f.nodePacksOut = { code: 2, stdout: '', stderr: `mqo: error: bad workflow ${VAST_KEY}\n` }
    const fail = await f.svc.checkMeasure(vreq(f))
    expect(codes(fail)).toContain('block:node-packs-failed')
    const failMsg = fail.issues.find((i) => i.code === 'node-packs-failed')!.message
    expect(failMsg).not.toContain(VAST_KEY)
    // its output is left out entirely: a custom node's error could hold a key of its own that no masker knows
    expect(failMsg).not.toContain('bad workflow')
    expect(failMsg).toContain('exit code 2')

    f.nodePacksOut = { code: 0, stdout: 'garbage output' }
    expect(codes(await f.svc.checkMeasure(vreq(f)))).toContain('block:node-packs-failed')
  })

  it('an input file is uploaded only when its real path is inside ComfyUI: a link out of the input folder is refused', async () => {
    const f = setup()
    const input = win32.join(f.tree.comfy, 'input')
    const outside = win32.join(f.tree.dir, 'private')
    for (const d of [input, outside]) mkdirSync(d)
    writeFileSync(win32.join(input, 'fox.png'), 'png')
    writeFileSync(win32.join(outside, 'id_ed25519'), 'secret')
    symlinkSync(outside, win32.join(input, 'linked'), 'junction')
    const withImage = (image: string): void => {
      const flow = JSON.parse(readFileSync(f.workflowPath, 'utf8'))
      flow['20'] = { class_type: 'LoadImage', inputs: { image } }
      flow['21'] = { class_type: 'VAEEncode', inputs: { pixels: ['20', 0], vae: ['3', 0] } }
      flow['11'].inputs.latent_image = ['21', 0]
      writeFileSync(f.workflowPath, JSON.stringify(flow))
    }
    withImage('fox.png')
    expect(codes(await f.svc.checkMeasure(vreq(f)))).toEqual([`confirm:${TOKENS}`])
    const { p } = await startRun(f)
    expect(p.atStart.job.input_files).toEqual([{ source: win32.join(input, 'fox.png'), name: 'fox.png' }])
    p.close(1)
    await ended(f)
    withImage('linked/id_ed25519')
    expect(codes(await f.svc.checkMeasure(vreq(f)))).toContain('block:input-missing')
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(/id_ed25519/)
    expect(f.rentals).toHaveLength(1)
  })

  it('omits custom_node_packs and extra issues when the workflow uses no pack nodes', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: { 'vae/sub/vae.safetensors': 'hf:owner/repo/vae.safetensors' } }))
    expect(codes(c)).toEqual([`confirm:${TOKENS}`])
    const { p } = await startRun(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors' })
    expect(p.atStart.job).not.toHaveProperty('custom_node_packs')
    p.close(1)
    await ended(f)
  })
})

describe('source check before renting', () => {
  const MODEL = 'hf:Comfy-Org/MiniMax-H3/diffusion_models/m.safetensors'
  const VAE_NAME = 'vae/sub/vae.safetensors'
  const BAD_VAE = 'hf:Comfy-Org/MiniMax-H3/vae/vae/minimax_h3_sol_vae_int8_convrot.safetensors'
  const rq = (f: VastFake, over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest =>
    vreq(f, { source: '', remoteSource: MODEL, extraSources: { [VAE_NAME]: BAD_VAE }, vast: { ...DEFAULT_VAST }, confirmed: [], ...over })
  const on = (f: VastFake): QuantMeasureRequest => rq(f, { vast: { ...DEFAULT_VAST, sendTokens: true }, confirmed: [TOKENS] })
  const checks = (f: VastFake): ShortCall[] => called(f, 'check-sources')

  it('blocks a source that was not found, naming the file and the source', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    const c = await f.svc.checkMeasure(rq(f))
    expect(codes(c)).toEqual(['block:source-not-found'])
    expect(c.issues[0].message).toBe(`${VAE_NAME}: ${BAD_VAE} was not found (HTTP 404). Check the path.`)
    // the model is labelled "the model"
    const g = setup()
    g.sourceAnswers[MODEL] = { status: 'not-found', detail: 'HTTP 404' }
    const c2 = await g.svc.checkMeasure(rq(g))
    expect(c2.issues.map((i) => i.message)).toContain(`the model: ${MODEL} was not found (HTTP 404). Check the path.`)
  })

  it('runs even when another problem blocks, but not for an invalid request', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    rmSync(win32.join(f.tree.dir, 'OpenSSH', 'ssh.exe'))
    const c = await f.svc.checkMeasure(rq(f))
    expect(codes(c)).toEqual(expect.arrayContaining(['block:ssh-missing', 'block:source-not-found']))
    const g = setup()
    await g.svc.checkMeasure(rq(g, { prompts: [] }))
    expect(checks(g)).toHaveLength(0)
  })

  it('denied: blocks, and with tokens off and a token set adds the tick hint', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'denied', detail: 'HTTP 401' }
    const off = await f.svc.checkMeasure(rq(f))
    expect(codes(off)).toEqual(['block:source-denied'])
    expect(off.issues[0].message).toBe(`${VAE_NAME}: ${BAD_VAE} cannot be downloaded (HTTP 401). The rental gets no tokens: tick the box that sends your Hugging Face and Civitai tokens.`)
    // tokens on: no hint (cache is keyed by the token flag, so this probes again)
    const denied = (await f.svc.checkMeasure(on(f))).issues.find((i) => i.code === 'source-denied')!
    expect(denied.message).toBe(`${VAE_NAME}: ${BAD_VAE} cannot be downloaded (HTTP 401).`)
    // no matching token stored: no hint
    const g = setup()
    g.keys = { VAST_API_KEY: VAST_KEY }
    g.sourceAnswers[BAD_VAE] = { status: 'denied', detail: 'HTTP 401' }
    const none = await g.svc.checkMeasure(rq(g))
    expect(none.issues.find((i) => i.code === 'source-denied')!.message).not.toContain('tick the box')
  })

  it('invalid blocks', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'invalid', detail: 'no file name' }
    expect(codes(await f.svc.checkMeasure(rq(f)))).toEqual(['block:source-invalid'])
  })

  it('unreachable and a failed engine call give info only, masking keys and showing none of its output', async () => {
    const f = setup()
    f.sourceAnswers[MODEL] = { status: 'unreachable', detail: `timeout ${HF_KEY}` }
    const c = await f.svc.checkMeasure(rq(f))
    expect(codes(c)).toEqual(['info:source-unchecked'])
    expect(c.issues[0].message).toMatch(/could not be checked/)
    expect(c.issues[0].message).not.toContain(HF_KEY)
    const g = setup()
    g.sourceOut = { code: 3, stdout: '', stderr: `Traceback ${HF_KEY} secret` }
    const w = await g.svc.checkMeasure(rq(g))
    expect(codes(w)).toEqual(['info:source-unchecked'])
    expect(w.issues[0].message).toContain('exit code 3')
    expect(w.issues[0].message).not.toContain('Traceback')
    expect(w.issues[0].message).not.toContain(HF_KEY)
    const h = setup()
    h.sourceOut = { code: 0, stdout: 'not json' }
    expect(codes(await h.svc.checkMeasure(rq(h)))).toEqual(['info:source-unchecked'])
  })

  it('gives blank tokens when tokens are off, and HF_TOKEN without VAST_API_KEY when on; online, no GPU, no key in an argument', async () => {
    const f = setup()
    await f.svc.checkMeasure(rq(f))
    const off = checks(f)
    expect(off).toHaveLength(1)
    // All three names are always set, so the engine reads no key file of this PC to fill a gap.
    expect(off[0].spec.env).toMatchObject({ VAST_API_KEY: '', HF_TOKEN: '', CIVITAI_TOKEN: '', CUDA_VISIBLE_DEVICES: '-1' })
    expect(off[0].spec.env).not.toHaveProperty('HF_HUB_OFFLINE')
    expect(off[0].args).toEqual(['check-sources', MODEL, BAD_VAE])
    const g = setup()
    await g.svc.checkMeasure(on(g))
    const c = checks(g)[0]
    expect(c.args).toEqual(['check-sources', '--tokens', MODEL, BAD_VAE])
    expect(c.spec.env).toMatchObject({ VAST_API_KEY: '', HF_TOKEN: HF_KEY, CIVITAI_TOKEN: '' })
  })

  it('needs no vast.ai key', async () => {
    const f = setup()
    f.keys = {}
    expect(codes(await f.svc.checkMeasure(rq(f)))).toContain('block:vast-key-missing')
    expect(checks(f)).toHaveLength(1)
  })

  it('caches ok for 10 minutes and others for 45 seconds, probing only what is not cached', async () => {
    const f = setup()
    f.sourceAnswers[BAD_VAE] = { status: 'not-found', detail: 'HTTP 404' }
    await f.svc.checkMeasure(rq(f))
    await f.svc.checkMeasure(rq(f))
    expect(checks(f)).toHaveLength(1) // both answers are cached for the second call
    f.sourceAnswers[BAD_VAE] = { status: 'ok' }
    f.clock += 30000
    expect(codes(await f.svc.checkMeasure(rq(f)))).toEqual(['block:source-not-found'])
    expect(checks(f)).toHaveLength(1) // the 404 is still cached at 30 s
    f.clock += 20000
    expect(codes(await f.svc.checkMeasure(rq(f)))).toEqual([]) // expired at 50 s: probed again, now ok
    expect(checks(f)).toHaveLength(2)
    expect(checks(f)[1].args).toEqual(['check-sources', BAD_VAE]) // only the uncached source is probed
    f.clock += 9 * 60000
    await f.svc.checkMeasure(rq(f))
    expect(checks(f)).toHaveLength(2) // ok answers are still cached at 9.8 minutes
    f.clock += 60000
    await f.svc.checkMeasure(rq(f))
    expect(checks(f)).toHaveLength(3) // and expired after 10
    expect(checks(f)[2].args).toContain(MODEL)
  })

  it('does not share the cache between tokens off and on', async () => {
    const f = setup()
    await f.svc.checkMeasure(rq(f))
    await f.svc.checkMeasure(on(f))
    expect(checks(f)).toHaveLength(2)
  })

  it('with tokens on, an ok answer is not reused after a stored token changes, and is reused when nothing changed', async () => {
    const f = setup()
    await f.svc.checkMeasure(on(f))
    await f.svc.checkMeasure(on(f))
    expect(checks(f)).toHaveLength(1)
    f.keys = { ...f.keys, HF_TOKEN: 'hf_another_token_value' }
    await f.svc.checkMeasure(on(f))
    expect(checks(f)).toHaveLength(2)
    expect(checks(f)[1].spec.env?.HF_TOKEN).toBe('hf_another_token_value')
    await f.svc.checkMeasure(on(f))
    expect(checks(f)).toHaveLength(2)
    // the digest is never shown
    const c = await f.svc.checkMeasure(on(f))
    expect(JSON.stringify(c)).not.toMatch(/[0-9a-f]{16}/)
    // tokens off ignore the token values: a change does not matter there
    const g = setup()
    await g.svc.checkMeasure(rq(g))
    g.keys = { ...g.keys, HF_TOKEN: 'hf_another_token_value' }
    await g.svc.checkMeasure(rq(g))
    expect(checks(g)).toHaveLength(1)
  })

  it('a source path that holds a stored key is blocked and never looked up: it would be an argument of the lookup', async () => {
    const f = setup()
    const leaky = `hf:owner/${HF_KEY}/x.safetensors`
    const c = await f.svc.checkMeasure(rq(f, { extraSources: { [VAE_NAME]: leaky } }))
    expect(codes(c)).toEqual(['block:key-in-source'])
    expect(JSON.stringify(c)).not.toContain(HF_KEY)
    expect(checks(f).map((x) => x.args)).toEqual([['check-sources', MODEL]])
    expect(everything(f)).not.toContain(HF_KEY)
  })

  it('two quick checks share one probe', async () => {
    const f = setup()
    await Promise.all([f.svc.checkMeasure(rq(f)), f.svc.checkMeasure(rq(f))])
    expect(checks(f)).toHaveLength(1)
  })

  it('runs nothing when no source is hf: or civitai:', async () => {
    const f = setup()
    await f.svc.checkMeasure(vreq(f))
    await f.svc.checkMeasure(vreq(f, { source: '', remoteSource: 'hf-bucket:owner/b/x.safetensors' }))
    expect(checks(f)).toHaveLength(0)
  })

  it('checks civitai: sources too', async () => {
    const f = setup()
    f.sourceAnswers['civitai:123'] = { status: 'not-found', detail: 'HTTP 404' }
    const c = await f.svc.checkMeasure(rq(f, { extraSources: { [VAE_NAME]: 'civitai:123' } }))
    expect(codes(c)).toEqual(['info:civitai-token-unset', 'block:source-not-found'])
  })
})

describe('startMeasure on vast.ai', () => {
  it('requires the confirmed cap to equal vast.maxTotalUsd, each start', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(vreq(f, { confirmedCapUsd: null }))).rejects.toThrow(/spend cap/)
    await expect(f.svc.startMeasure(vreq(f, { confirmedCapUsd: 2.5 }))).rejects.toThrow(/up to \$3/)
    // The token note must be confirmed too.
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [] }))).rejects.toThrow(/Confirm first/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
  })

  it('writes the vast job.json (mqo names, remote sources, build, its own label), keeps keys out of every text and gives them in the environment only', async () => {
    const f = setup()
    const { p, runDir, id } = await startRun(f, {
      remoteSource: 'hf:owner/repo/x.safetensors',
      extraSources: { 'vae/sub/vae.safetensors': 'hf-bucket:me/b/vae.safetensors' },
      build: { targets: [{ kind: 'all', format: 'nvfp4' }, { kind: 'all', format: 'w6a8' }, { kind: 'vram_target', targetGb: 12.5, speedWeight: 0.25, tag: '12p5gb' }], upload: 'hf-bucket:me/bucket/out' }
    })
    const job = p.atStart.job
    expect(job.target).toBe('vast')
    expect(job.local).toBeUndefined()
    expect(job.model).toEqual({ source: 'hf:owner/repo/x.safetensors' })
    expect(job.output).toEqual({ dir: runDir })
    expect(runDir).toBe(win32.join(f.tree.base, 'quant', id))
    expect(job.extra_files).toEqual([
      { comfy_folder: 'text_encoders', name: 'enc.safetensors', source: model(f, 'text_encoders/enc.safetensors') },
      { comfy_folder: 'vae', name: 'vae.safetensors', source: 'hf-bucket:me/b/vae.safetensors' }
    ])
    expect(job.vast).toEqual({
      label: expect.stringMatching(new RegExp(`^mqo-rmm-${id}-[0-9a-f]{8}$`)),
      gpu_names: ['RTX 5090'], max_dph: 0.9, max_total_usd: 3, max_hours: 2, min_vram_gb: 32, min_ram_gb: 48, disk_gb: 100,
      exclude_countries: ['CN'], send_tokens: true, comfy_repo: 'https://github.com/speedyrulz/ComfyUI', comfy_ref: 'master', fetch_calibration: false
    })
    expect(job.build).toEqual({
      targets: [{ kind: 'all', format: 'nvfp4' }, { kind: 'all', format: 'w6a8' }, { kind: 'vram_target', target_gb: 12.5, speed_weight: 0.25, tag: '12p5gb' }],
      upload: 'hf-bucket:me/bucket/out'
    })
    // The run: the engine's launcher with exactly these arguments, in the run folder, no memory limit (it would end it).
    const python = pythonOf(f.tree.settings)
    expect(p.spec).toMatchObject({ python, helpersDir: HELPERS, target: [python, win32.join(HELPERS, 'mqo_run.py'), 'run', 'job.json'], cwd: runDir })
    expect(p.spec).not.toHaveProperty('memLimitBytes')
    const env = p.spec.env!
    // A token that is not set is passed as an empty string, never left out (mqo would read it from a key file of this PC).
    expect(env).toMatchObject({ VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY, CIVITAI_TOKEN: '' })
    expect(env).toMatchObject({ MQO_SSH_KEY: win32.join(f.userData, 'ssh', 'id_ed25519'), MQO_REAPER_MUST_OUTLIVE: '1', CUDA_VISIBLE_DEVICES: '-1' })
    expect(env.PATH).toMatch(/^[A-Z]:\\Windows\\System32\\OpenSSH(;|$)/i)
    expect(env).not.toHaveProperty('HF_HUB_OFFLINE')
    const started = last(f)
    expect(started.rental).toMatchObject({ offer: null, instanceId: null, destroyed: null })
    p.close(1)
    await ended(f)
    const all = everything(f)
    expect(all).not.toContain(VAST_KEY)
    expect(all).not.toContain(HF_KEY)
  })

  it('follows the stages forward only, tracks the rental and spend, stores the report with source null, confirms the destroy', async () => {
    const f = setup()
    const r = await startRun(f, { remoteSource: 'hf:owner/repo/x.safetensors', source: '', build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } })
    const { p } = r
    expect(last(f).stage).toBe('rent')
    asks(p)
    await until(() => last(f).rental?.offer?.offerId === '77', 'offer')
    f.vast.machines.push({ id: 555, label: r.label })
    p.out(`Vast instance 555 created (${r.label})\n`)
    await until(() => last(f).stage === 'upload', 'upload')
    expect(last(f).rental).toMatchObject({ instanceId: 555, label: r.label, rate: 0.62, rentedAt: 1000 })
    p.out('Instance rate $0.600/hour (used for the spend cap)\n')
    f.clock = 1000 + 3600000
    await until(() => last(f).rental?.spentUsd === 0.6, 'spend')
    p.out('starting\n')
    await until(() => last(f).stage === 'prepare', 'prepare')
    p.out('running\n[mqo] calibration run 1/1 seed=1\n[mqo] measured 3/10 layers\n')
    await until(() => last(f).stage === 'measure' && last(f).progress?.done === 3, 'measure')
    // The log tail comes again: old lines never move the stage back.
    p.out('running\n[mqo] calibration run 1/1 seed=1\n[mqo] measured 2/10 layers\n')
    await tick(20)
    expect(last(f).stage).toBe('measure')
    expect(last(f).progress?.done).toBe(3)
    p.out('[mqo] wrote /root/mqo-work/build/x_mqo_all_nvfp4.safetensors (10 bytes)\n')
    await until(() => last(f).stage === 'build', 'build')
    p.out('[mqo] uploaded out/x_mqo_all_nvfp4.safetensors\n')
    await until(() => last(f).progress?.done === 1, 'build progress')
    p.out('complete\n')
    await until(() => last(f).stage === 'fetch', 'fetch')
    writeFileSync(win32.join(r.runDir, 'report.json'), JSON.stringify(reportObj()))
    writeFileSync(win32.join(r.runDir, 'uploads.json'), JSON.stringify({ schema: 'mqo/1', kind: 'uploads', files: [{ name: 'x_mqo_all_nvfp4.safetensors', remote_path: 'out/x_mqo_all_nvfp4.safetensors', bytes: 10, status: 'uploaded' }] }))
    writeFileSync(win32.join(r.runDir, 'remote_run.json'), JSON.stringify({ label: r.label, instance_id: 555, cost_usd: 0.4321 }))
    destroyed(f, r, 0)
    await ended(f)
    const done = last(f)
    expect(done.status).toBe('done')
    expect(done.error).toBeNull()
    expect(done.reportId).toBe('r-1')
    expect(f.added[0].opts.source).toBeNull()
    expect(done.rental).toMatchObject({ destroyed: true, spentUsd: 0.4321, instanceId: 555 })
    expect(done.rental?.uploads).toEqual([{ name: 'x_mqo_all_nvfp4.safetensors', remotePath: 'out/x_mqo_all_nvfp4.safetensors', bytes: 10, status: 'uploaded', error: null }])
    // The check asked with the label and the number, the key in the environment only.
    const check = called(f, 'rental-check')
    expect(check).toHaveLength(1)
    expect(check[0].files.request).toEqual({ entries: [{ id: r.id, label: r.label, instances: [555] }], namespace: 'mqo-rmm-' })
    expect(check[0].spec.env).toMatchObject({ VAST_API_KEY: VAST_KEY, HF_TOKEN: '', CIVITAI_TOKEN: '', PYTHONPATH: 'C:\\app\\engine', CUDA_VISIBLE_DEVICES: '-1' })
    expect(everything(f)).not.toContain(VAST_KEY)
  })

  it('marks a run whose destroy is not confirmed', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    r.p.err('mqo: error: Remote job failed\n')
    r.p.close(2) // the machine is still listed
    await ended(f)
    const j = last(f)
    expect(j.status).toBe('error')
    expect(j.rental?.destroyed).toBe(false)
    expect(j.error).toMatch(/Remote job failed/)
    expect(j.error).toMatch(/not confirmed destroyed/i)
    expect(j.error).toMatch(/instance 555/)
  })

  it('nothing rented: destroyed stays null and no API check runs', async () => {
    const f = setup()
    const { p } = await startRun(f)
    p.err('mqo: error: No matching Vast offer\n')
    p.close(2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBeNull()
    expect(called(f, 'rental-check')).toHaveLength(0)
  })

  it('hides a key in log lines and in the error', async () => {
    const f = setup()
    const { p, runDir } = await startRun(f)
    p.err(`Traceback: Authorization: Bearer ${VAST_KEY}\n`)
    p.out(`token=${HF_KEY} leaked\n`)
    p.close(1)
    await ended(f)
    const j = last(f)
    expect(j.status).toBe('error')
    expect(j.error).toContain('[hidden]')
    expect(f.svc.log(j.id)).toContain('[hidden]')
    expect(f.svc.log(j.id)).not.toContain(VAST_KEY)
    expect(readFileSync(win32.join(runDir, 'run.log'), 'utf8')).toContain('[hidden]')
    const all = everything(f)
    expect(all).not.toContain(VAST_KEY)
    expect(all).not.toContain(HF_KEY)
  })

  it('cancel asks for the stop once, and nothing ends the run by force', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'stop')
    f.svc.cancelMeasure(r.id)
    await tick(80) // well past killMs
    expect(r.p.stops).toBe(1)
    expect(r.p.letGos).toBe(0)
    destroyed(f, r, 130)
    await ended(f)
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(true)
    expect(r.p.stops).toBe(1)
  })

  it('a cancel after the offer but before the request that rents is sent at once: nothing is rented for it', async () => {
    const f = setup()
    const r = await startRun(f)
    r.p.out('Offer 77: RTX 5090, $0.620/hour; estimate 1.40 hours, $0.87 (limit $3.00)\n')
    await until(() => last(f).rental?.offer !== null, 'offer')
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'stop')
    r.p.close(130)
    await ended(f)
    expect(last(f)).toMatchObject({ status: 'cancelled', error: null, rental: { destroyed: null } })
    expect(records(f)).toMatchObject([{ state: 'gone', instances: [] }])
    expect(called(f, 'rental-check')).toHaveLength(0)
  })

  it('a cancel while the create call is out waits for its answer before the stop', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    await until(() => last(f).rental?.offer !== null, 'offer')
    f.svc.cancelMeasure(r.id)
    await tick(30)
    expect(r.p.stops).toBe(0)
    r.p.out(`Vast instance 555 created (${r.label})\n`)
    await until(() => r.p.stops === 1, 'stop after create')
    await tick(400) // past createWaitMs: still only one
    expect(r.p.stops).toBe(1)
    r.p.close(130)
    await ended(f)
  })

  it('a stop that went out while the create call was out leaves the rental unconfirmed', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    await until(() => last(f).rental?.offer !== null, 'offer')
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'stop after the wait') // createWaitMs passed without an answer
    r.p.close(130)
    await ended(f)
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    expect(last(f).error).toMatch(/vast\.ai console/)
    expect(last(f).error).toContain(r.label)
  })

  it('a stop that could not be delivered can be sent again; still never by force', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    r.p.onStop = 'lost'
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'first try')
    await tick(20)
    expect(f.svc.log(r.id)).toMatch(/could not be delivered/)
    // The page hears of it, so its Cancel button can be pressed again (r-gaps-app-2).
    expect(last(f)).toMatchObject({ status: 'running', rental: { stopFailed: 1 } })
    r.p.onStop = 'sent'
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 2, 'second try')
    f.svc.cancelMeasure(r.id)
    await tick(40)
    expect(r.p.stops).toBe(2)
    expect(r.p.letGos).toBe(0)
    destroyed(f, r, 130)
    await ended(f)
  })

  it('a cancel before the host named the program is asked for once it is there', async () => {
    const f = setup()
    f.holdName = true
    const r = await startRun(f)
    f.svc.cancelMeasure(r.id)
    await tick(20)
    expect(r.p.stops).toBe(0)
    r.p.named()
    await until(() => r.p.stops === 1, 'stop')
    await tick(40)
    expect(r.p.stops).toBe(1)
    r.p.close(130)
    await ended(f)
  })

  it('dispose asks for the stop once, waits for the run to finish, and never lets go of it before', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    const disposing = f.svc.dispose()
    await until(() => r.p.stops === 1, 'stop')
    setTimeout(() => destroyed(f, r, 130), 50)
    await disposing
    expect(r.p.stops).toBe(1)
    expect(r.p.letGos).toBe(0)
    expect(last(f).status).toBe('cancelled')
    expect(last(f).rental?.destroyed).toBe(true)
  })

  it('dispose gives up waiting after its bound, lets go without force, and marks the rental unconfirmed', async () => {
    const f = setup({ over: { disposeWaitMs: 50 } })
    const r = await startRun(f)
    await rented(f, r)
    await f.svc.dispose()
    expect(r.p.stops).toBe(1)
    expect(r.p.letGos).toBe(1)
    expect(last(f).status).toBe('error')
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/vast\.ai console/)
    expect(records(f)[0]).toMatchObject({ id: r.id, state: 'open', instances: [555] })
  })

  it('refuses a vast request with no device before any run folder is made', async () => {
    const f = setup()
    await expect(f.svc.startMeasure(vreq(f, { device: null as never }))).rejects.toThrow(/GPU or the CPU/)
    expect(() => readFileSync(win32.join(f.tree.base, 'quant', 'q-vast-1', 'job.json'))).toThrow(/ENOENT/)
    expect(f.rentals).toHaveLength(0)
  })

  it('an unclear create stays unconfirmed when the label list is empty', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    r.p.out(`Vast create response unclear; looking for instance labelled ${r.label}\n`)
    r.p.err(`mqo: error: Vast create response was unclear and no instance labelled ${r.label} was found; check the vast.ai console and destroy it if present\n`)
    r.p.close(2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/unclear/)
    expect(last(f).error).toMatch(/cloud\.vast\.ai\/instances/)
    expect(last(f).error).not.toMatch(/is destroyed/)
    // The record that keeps it in view (it was a .rulz-rental-pending file in WSL).
    expect(records(f)).toMatchObject([{ id: r.id, label: r.label, state: 'open', instances: [] }])
    expect(JSON.stringify(records(f))).not.toContain(VAST_KEY)
  })

  it('masks every stored key occurrence in a remote report without damaging its JSON', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    writeFileSync(win32.join(r.runDir, 'report.json'), JSON.stringify({ ...reportObj(), note: `${VAST_KEY} before ${HF_KEY} and ${VAST_KEY}` }))
    destroyed(f, r, 0)
    await ended(f)
    expect(JSON.parse(f.added[0].text).note).toBe('[hidden] before [hidden] and [hidden]')
  })

  it('an empty label list after a create is not proof the machine is gone', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    f.vast.unknown = [555] // the list is empty, but the machine itself could not be looked up
    destroyed(f, r, 2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    expect(last(f).error).not.toMatch(/is destroyed/)
  })

  it('a known instance that vast.ai calls gone is destroyed, and one that is listed again is alive', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(true)
    f.vast.machines.push({ id: 555, label: r.label })
    const again = await f.svc.checkRental(r.id)
    expect(again).toMatchObject({ destroyed: false, instances: [555] })
    expect(last(f).rental?.destroyed).toBe(false)
  })

  it('masks a key in an upload error before it is stored', async () => {
    const f = setup()
    const r = await startRun(f, { build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } })
    await rented(f, r)
    const uploads = win32.join(r.runDir, 'uploads.json')
    writeFileSync(uploads, JSON.stringify({ schema: 'mqo/1', kind: 'uploads', files: [{ name: `x-${VAST_KEY}.safetensors`, remote_path: `out/${HF_KEY}`, bytes: 4, status: 'failed', error: `upload failed ${VAST_KEY}` }] }))
    destroyed(f, r, 0)
    await ended(f)
    expect(last(f).rental?.uploads).toEqual([
      { name: '[hidden] (this line held a key)', remotePath: '[hidden] (this line held a key)', bytes: 4, status: 'failed', error: '[hidden] (this line held a key)' }
    ])
    rmSync(uploads) // the rented machine's own file, written by this test
    expect(everything(f)).not.toContain(VAST_KEY)
    expect(everything(f)).not.toContain(HF_KEY)
  })

  it("a delivered stop is the only one: nothing later could cut mqo's destroy short", async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'stop')
    await tick(120)
    expect([r.p.stops, r.p.letGos]).toEqual([1, 0])
    destroyed(f, r, 130)
    await ended(f)
    expect([r.p.stops, r.p.letGos]).toEqual([1, 0])
  })
})

describe('vastDryRun', () => {
  it('refuses before any rental when the app SSH key is not on the vast.ai account, or ssh would not accept it', async () => {
    const f = setup()
    f.httpAnswer = () => ({ status: 200, text: '{"ssh_keys": []}' })
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/not on your vast.ai account/)
    expect(called(f, 'dry-run')).toHaveLength(0)
    expect(f.http.every((h) => h.method === 'GET')).toBe(true)
    f.ssh.problem = "Windows' ssh does not accept the app SSH key."
    f.http = []
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/does not accept/)
    expect(f.http).toEqual([])
  })

  it('returns the offer, with keys only in the environment, and leaves no folder and no rental record', async () => {
    const f = setup()
    const offer = await f.svc.vastDryRun(vreq(f))
    expect(offer).toEqual({ offerId: '77', gpuName: 'RTX 5090', dph: 0.62, estimateHours: 1.4, estimateUsd: 0.87, capUsd: 3 })
    const dry = called(f, 'dry-run')[0]
    expect(dry.args).toEqual(['run', 'job.json', '--dry-run'])
    expect(dry.spec.env?.VAST_API_KEY).toBe(VAST_KEY)
    // It rents nothing, so it has no label.
    expect(dry.files.job.vast).not.toHaveProperty('label')
    expect(() => readFileSync(win32.join(dry.spec.cwd!, 'job.json'))).toThrow(/ENOENT/)
    expect(records(f)).toEqual([])
    expect(f.rentals).toHaveLength(0)
    expect(everything(f)).not.toContain(VAST_KEY)
  })

  it('puts the ignored and favorite ids from one read into job.json', async () => {
    const f = setup()
    f.machineLists = { ignored: [12, 13], favorites: [20], error: null }
    await f.svc.vastDryRun(vreq(f))
    expect(called(f, 'dry-run')[0].files.job).toMatchObject({ ignore_machines: [12, 13], favorite_machines: [20] })
    const { p } = await startRun(f)
    expect(p.atStart.job).toMatchObject({ ignore_machines: [12, 13], favorite_machines: [20] })
  })

  // Old: "a list that cannot be read still prices, with empty lists and the error in the result" (two tests).
  it('a list of ignored machines that cannot be read stops everything before the price: check, price check and start', async () => {
    const f = setup()
    f.machineLists = { ignored: [], favorites: [], error: 'The vast.ai machine list could not be read: the file is not valid JSON' }
    const said = /^The list of ignored machines could not be read, so nothing was rented \(an ignored machine could be picked\)\..*the file is not valid JSON/
    const c = await f.svc.checkMeasure(vreq(f))
    expect(codes(c)).toContain('block:machine-list-unreadable')
    expect(c.issues.find((i) => i.code === 'machine-list-unreadable')!.message).toMatch(said)
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(said)
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(said)
    expect(called(f, 'dry-run')).toHaveLength(0)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
  })

  it('a list that breaks between the check and the start stops the start too', async () => {
    const f = setup()
    const broken = { ignored: [], favorites: [], error: 'The vast.ai machine list could not be read: EACCES' }
    let reads = 0
    ;(f.svc as unknown as { d: { machineLists: () => object } }).d.machineLists = () => (++reads === 1 ? { ignored: [], favorites: [], error: null } : broken)
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(/list of ignored machines could not be read.*EACCES/)
    reads = 0
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/list of ignored machines could not be read.*EACCES/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
  })

  it('the real list: a file that does not exist is an empty one, a damaged file is not', async () => {
    const f = setup({ over: { machineLists: undefined } })
    const file = process.env.RULZ_VAST_MACHINES_FILE!
    rmSync(file, { force: true })
    expect((await f.svc.vastDryRun(vreq(f))).offerId).toBe('77')
    try {
      writeFileSync(file, '{')
      const err = (await f.svc.vastDryRun(vreq(f)).catch((e: Error) => e)) as Error
      expect(err.message).toMatch(/list of ignored machines could not be read/)
      expect(err.message).toContain(file)
    } finally {
      rmSync(file, { force: true })
    }
  })

  it('says plainly when there is no offer, without the key', async () => {
    const f = setup()
    f.dryOut = { code: 2, stdout: '', stderr: 'mqo: error: No matching Vast offer\n' }
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/No vast\.ai offer matches/)
    f.dryOut = { code: 2, stdout: '', stderr: 'mqo: error: Every matching Vast offer (4) is on a machine on your ignored list. Un-ignore a machine or change the rental options.\n' }
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/\(4\) is on a machine on your ignored list/)
    f.dryOut = { code: 2, stdout: '', stderr: `mqo: error: bad thing ${VAST_KEY}\n` }
    const err = await f.svc.vastDryRun(vreq(f)).catch((e: Error) => e)
    expect((err as Error).message).not.toContain(VAST_KEY)
    f.keys = {}
    await expect(f.svc.vastDryRun(vreq(f))).rejects.toThrow(/vast\.ai API key/)
  })
})

describe('rental checks', () => {
  /** A finished run whose machine may still be there; the app is then started again on the same folders. */
  async function leftOpen(over: { unclear?: boolean } = {}): Promise<{ f: VastFake; id: string; label: string }> {
    const f = setup()
    const r = await startRun(f)
    if (over.unclear) {
      asks(r.p)
      r.p.out(`Vast create response unclear; looking for instance labelled ${r.label}\n`)
      r.p.close(2)
    } else {
      await rented(f, r)
      r.p.close(2)
    }
    await ended(f)
    return { f, id: r.id, label: r.label }
  }

  it('an unresolved request without a machine number stays open over a restart, and a machine found later is named', async () => {
    const { f, id, label } = await leftOpen({ unclear: true })
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    expect((await g.svc.rentals()).open).toMatchObject([{ id, label, state: 'unknown', canDismiss: true, canDestroy: false }])
    expect((await g.svc.checkRental(id)).destroyed).toBe(false)
    // It turns up under the label: now its number is known, and once that is gone the rental is over.
    f.vast.machines.push({ id: 8, label })
    expect(await g.svc.checkRental(id)).toMatchObject({ destroyed: false, instances: [8] })
    f.vast.machines = []
    expect((await g.svc.checkRental(id)).destroyed).toBe(true)
  })

  it('a rental check that was cut off is not an answer', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    // everything says "gone", but the line is not the last one / not whole
    f.vast.raw = { code: 0, stdout: `RULZ_RENTALS {"account": 42, "complete": true, "error": null, "entries": [{"id": "${r.id}", "listed": [], "known": [{"id": 555, "state": "gone"}]}], "strangers": [` }
    destroyed(f, r, 2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    f.vast.raw = null
    expect((await f.svc.checkRental(r.id)).destroyed).toBe(true)
  })

  it('checkRental asks again for a finished run and updates the job', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    Object.assign(f.vast, { complete: false, error: 'vast.ai answered with an error (HTTP 500)' })
    destroyed(f, r, 2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/not confirmed destroyed/i)
    expect(last(f).error).toMatch(/HTTP 500/)
    Object.assign(f.vast, { complete: true, error: null })
    const c = await f.svc.checkRental(r.id)
    expect(c).toMatchObject({ jobId: r.id, label: r.label, instances: [], destroyed: true })
    expect(last(f).rental?.destroyed).toBe(true)
    // The stale warning is gone; the run's own error stays.
    expect(last(f).error).not.toMatch(/not confirmed destroyed/i)
    expect(last(f).error).toMatch(/mqo crashed|mqo stopped/)
    expect(f.svc.measureJobs()[0].rental?.destroyed).toBe(true)
    expect(f.svc.measureJobs()[0].error).not.toMatch(/not confirmed destroyed/i)
    await expect(f.svc.checkRental('nope')).rejects.toThrow(/no rental/)
  })

  it('at app start, shows an earlier rental that is not confirmed gone and updates a confirmed one in history', async () => {
    const { f, id, label } = await leftOpen()
    const r2 = await startRun(f)
    await rented(f, r2, 8)
    r2.p.close(2)
    await ended(f)
    f.vast.machines = f.vast.machines.filter((m) => m.id !== 8) // the second one is gone by now
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    const open = (await g.svc.rentals()).open
    expect(open).toMatchObject([{ id, label, state: 'alive', machines: [{ id: 555 }], canDestroy: true, canDismiss: false }])
    expect(open[0].text).toMatch(/instance 555/)
    const updated = g.mjobs.find((j) => j.id === r2.id)!
    expect(updated.rental).toMatchObject({ destroyed: true, instanceId: 8 })
    expect(updated.error).not.toMatch(/not confirmed destroyed/i)
    expect(g.mjobs.find((j) => j.id === id)).toBeUndefined() // nothing new to say about the first one
  })

  it('at app start asks nothing of somebody who never rented, and looks once when there are only closed records', async () => {
    // Old: nothing was asked either when every record was closed.
    const f = setup()
    await f.svc.checkOpenRentals()
    expect(f.calls).toEqual([])
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    const g = setup({ on: f, over: { rentalRetryMs: [1, 1] } })
    await g.svc.checkOpenRentals()
    expect(called(g, 'rental-check')).toHaveLength(1)
    expect(g.awake).toEqual([])
    // without a key there is nobody to ask
    const h = setup({ on: f })
    h.keys = {}
    await h.svc.checkOpenRentals()
    expect(h.calls).toEqual([])
    expect(h.http).toEqual([])
  })

  it('tries a check that got no answer again, and never treats it as no open rentals', async () => {
    const { f, id } = await leftOpen()
    const g = setup({ on: f, over: { rentalRetryMs: [1, 1] } })
    f.vast.raw = { code: 1, stdout: '', stderr: `broken ${VAST_KEY}` }
    await g.svc.checkOpenRentals()
    expect(called(g, 'rental-check')).toHaveLength(3) // one look and the two pauses of this test
    const view = await g.svc.rentals()
    expect(view.open).toMatchObject([{ id, state: 'alive', canDestroy: true, canDismiss: false }]) // last seen alive
    expect(view.open[0].text).toMatch(/https:\/\/cloud\.vast\.ai\/instances\//)
    expect(view.problems.join(' ')).toMatch(/could not be checked fully/)
    expect(everything(g)).not.toContain(VAST_KEY)
    // a record that cannot be read is named as well: it may stand for a machine
    writeFileSync(win32.join(f.rentalsDir, 'q-broken.json'), '{')
    const h = setup({ on: f })
    await h.svc.checkOpenRentals()
    expect((await h.svc.rentals()).problems.join(' ')).toMatch(/q-broken\.json.*https:\/\/cloud\.vast\.ai\/instances\//)
  })

  it('a rental of an earlier version (a WSL run folder) is shown, not acted on', async () => {
    const f = setup()
    const old: QuantMeasureJob = {
      id: 'q-old-2', kind: 'measure', request: vreq(f), status: 'done', stage: 'fetch', createdAt: 5, finishedAt: 6, progress: null, error: null,
      runDir: '/home/jeff/.rulz-model-merger/quant/q-old-2', captureBytes: 5, reportId: 'r-9',
      rental: { offer: null, instanceId: 8, label: 'mqo-measure-b-bb', rate: 0.5, rentedAt: 1, spentUsd: 0.1, destroyed: false, uploads: [] }
    }
    f.history.set('q-old-2', old)
    await expect(f.svc.checkRental('q-old-2')).rejects.toThrow(/earlier version.*vast\.ai console/)
    await f.svc.checkOpenRentals()
    expect(f.calls).toEqual([])
    expect(f.mjobs).toEqual([])
    // its captures folder is not on Windows: nothing is deleted
    ;(f.svc as unknown as { jobs_: QuantMeasureJob[] }).jobs_.push(old)
    await expect(f.svc.deleteCaptures('q-old-2')).rejects.toThrow(/no run folder of this app/)
  })

  it('masks a key carried in a rental answer', async () => {
    const { f } = await leftOpen()
    const g = setup({ on: f })
    f.vast.machines.push({ id: 9, label: `mqo-rmm-${HF_KEY}` })
    Object.assign(f.vast, { complete: false, error: `boom ${VAST_KEY}` })
    await g.svc.checkOpenRentals()
    const view = JSON.stringify(await g.svc.rentals())
    expect(view).toContain('[hidden]')
    expect(view).not.toContain(VAST_KEY)
    expect(view).not.toContain(HF_KEY)
    expect(everything(g)).not.toContain(VAST_KEY)
    expect(everything(g)).not.toContain(HF_KEY)
  })
})

describe('the app SSH key', () => {
  it('makes the key on request only and reports it', async () => {
    const f = setup()
    f.ssh.exists = false
    expect((await f.svc.keysStatus()).sshKey).toEqual({ exists: false, publicKey: null, fingerprint: null })
    await f.svc.checkMeasure(vreq(f))
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(/Make the app SSH key/)
    expect(f.ssh.created).toBe(0)
    const st = await f.svc.createSshKey()
    expect(st.sshKey).toEqual({ exists: true, publicKey: PUB, fingerprint: FINGERPRINT })
    expect(f.ssh.created).toBe(1)
  })

  it('adds it to vast.ai only when it is not listed, and errors carry no key or body', async () => {
    const f = setup()
    // Raw JSON with escaped slashes, as some servers send it.
    f.httpAnswer = (m) => (m === 'GET' ? { status: 200, text: `[{"id": 1, "public_key": "${PUB.replace(/\//g, '\\/')}"}]` } : { status: 200, text: '{}' })
    await f.svc.addSshKeyToVast()
    expect(f.http.map((h) => h.method)).toEqual(['GET'])
    f.http = []
    f.httpAnswer = (m) => (m === 'GET' ? { status: 200, text: '{"ssh_keys": []}' } : { status: 200, text: '{"success": true}' })
    await f.svc.addSshKeyToVast()
    expect(f.http.map((h) => h.method)).toEqual(['GET', 'POST'])
    expect(f.http[1].url).toBe('https://console.vast.ai/api/v0/ssh/')
    expect(JSON.parse(f.http[1].body!)).toEqual({ ssh_key: PUB })
    expect(f.http[1].headers.Authorization).toBe(`Bearer ${VAST_KEY}`)
    f.httpAnswer = () => ({ status: 401, text: `secret body ${VAST_KEY}` })
    const err = (await f.svc.addSshKeyToVast().catch((e: Error) => e)) as Error
    expect(err.message).toMatch(/HTTP 401/)
    expect(err.message).not.toContain(VAST_KEY)
    expect(err.message).not.toContain('secret body')
    f.keys = {}
    await expect(f.svc.addSshKeyToVast()).rejects.toThrow(/API key/)
  })
})

describe('keys from the environment or the files on this PC, with a real KeyStore on a temporary home', () => {
  // Never the real profile: a temporary home and a plain object for the environment.
  let available = true
  const fakeEncryption = (): KeyEncryption => ({
    isEncryptionAvailable: () => available,
    encryptString: (s) => Buffer.from(`enc:${s.split('').reverse().join('')}`),
    decryptString: (b) => b.toString().slice(4).split('').reverse().join('')
  })
  const PC_HF = 'hf_pc_file_token_0123456789'
  const withStore = async (
    fn: (make: (env?: Record<string, string>) => { store: KeyStore; home: string }) => Promise<void>
  ): Promise<void> => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-svc-keys-'))
    available = true
    try {
      await fn((env = {}) => {
        const home = join(root, 'home')
        mkdirSync(home, { recursive: true })
        return { store: new KeyStore(join(root, 'userData'), fakeEncryption(), { home, env }), home }
      })
    } finally {
      rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  }
  const tokenFile = (home: string, text: string): void => {
    mkdirSync(join(home, '.cache', 'huggingface'), { recursive: true })
    writeFileSync(join(home, '.cache', 'huggingface', 'token'), text)
  }
  const tokensSent = (c: { issues: Array<{ code: string; message: string }> }): { code: string; message: string } | undefined =>
    c.issues.find((i) => i.code.startsWith('vast-tokens-sent'))

  it('a Hugging Face token saved on this PC gets a confirm that names it, and the code names the source', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      tokenFile(home, `${PC_HF}\n`)
      const f = setup({ keys: store })
      const t = tokensSent(await f.svc.checkMeasure(vreq(f)))!
      expect(t.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      expect(t.message).toContain('the Hugging Face token is the one saved on this PC (shared with the suite launcher and other RulZ apps)')
      expect(t.message).not.toContain(PC_HF)
      // The confirm of an app-saved token (or none) does not cover it.
      await expect(f.svc.startMeasure(vreq(f, { confirmed: [TOKENS] }))).rejects.toThrow(/Confirm first: .*saved on this PC/)
      await expect(f.svc.startMeasure(vreq(f, { confirmed: [] }))).rejects.toThrow(/Confirm first/)
      expect(f.rentals).toHaveLength(0)
      const { p } = await startRun(f, { confirmed: [t.code] })
      p.close(1)
      await ended(f)
    })
  })

  it('names the environment variable when the token comes from the environment', async () => {
    await withStore(async (make) => {
      const { store } = make({ HUGGING_FACE_HUB_TOKEN: 'hf_env_token_0123456789' })
      store.set('VAST_API_KEY', VAST_KEY)
      const f = setup({ keys: store })
      const t = tokensSent(await f.svc.checkMeasure(vreq(f)))!
      expect(t.code).toBe('vast-tokens-sent:hf=env:HUGGING_FACE_HUB_TOKEN,civitai=none')
      expect(t.message).toContain('the Hugging Face token comes from the environment variable HUGGING_FACE_HUB_TOKEN')
      expect(t.message).not.toContain('hf_env_token_0123456789')
    })
  })

  it("the app's own token adds no PC note, and a vast.ai key from this PC is no longer reported missing", async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('HF_TOKEN', HF_KEY)
      mkdirSync(join(home, '.config', 'vastai'), { recursive: true })
      writeFileSync(join(home, '.config', 'vastai', 'vast_api_key'), `${VAST_KEY}\n`)
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq(f))
      expect(codes(c)).not.toContain('block:vast-key-missing')
      const t = tokensSent(c)!
      expect(t.code).toBe(TOKENS)
      expect(t.message).not.toContain('Not stored in this app')
    })
  })

  it('a malformed fallback token is not set, so no token is sent and no confirm is asked', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      tokenFile(home, 'two words in the file')
      const f = setup({ keys: store })
      expect(tokensSent(await f.svc.checkMeasure(vreq(f)))).toBeUndefined()
      expect(store.get('HF_TOKEN')).toBeNull()
    })
  })

  it('clearing the app token after confirming (the PC one takes over) needs a fresh confirm', async () => {
    await withStore(async (make) => {
      const { store, home } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      store.set('HF_TOKEN', HF_KEY)
      tokenFile(home, `${PC_HF}\n`)
      const f = setup({ keys: store })
      const first = tokensSent(await f.svc.checkMeasure(vreq(f)))!
      expect(first.code).toBe(TOKENS)
      store.set('HF_TOKEN', '')
      const second = tokensSent(await f.svc.checkMeasure(vreq(f)))!
      expect(second.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      await expect(f.svc.startMeasure(vreq(f, { confirmed: [first.code] }))).rejects.toThrow(/Confirm first/)
      expect(f.rentals).toHaveLength(0)
    })
  })

  it('a token that appears after the check but before the rental is refused without its confirm', async () => {
    const f = setup({
      keys: {
        // The check sees only the vast.ai key; the rental then reads a Hugging Face token as well.
        status: () => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => (n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? PC_HF : null),
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? PC_HF : null, from: n === 'VAST_API_KEY' ? 'app' : n === 'HF_TOKEN' ? 'pc' : null, envVar: null })
      }
    })
    expect(tokensSent(await f.svc.checkMeasure(vreq(f)))).toBeUndefined()
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [] }))).rejects.toThrow(/Confirm first: .*saved on this PC/)
    expect(f.rentals).toHaveLength(0)
    const { p } = await startRun(f, { confirmed: ['vast-tokens-sent:hf=pc,civitai=none'] })
    p.close(1)
    await ended(f)
  })

  it('renting works without encryption when the keys come from the environment or the PC files', async () => {
    await withStore(async (make) => {
      const { store, home } = make({ VAST_API_KEY: VAST_KEY })
      tokenFile(home, `${PC_HF}\n`)
      available = false
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq(f))
      expect(codes(c).filter((x) => x.startsWith('block:'))).toEqual([])
      expect(tokensSent(c)!.code).toBe('vast-tokens-sent:hf=pc,civitai=none')
      const { p } = await startRun(f, { confirmed: [tokensSent(c)!.code] })
      p.close(1)
      await ended(f)
    })
  })

  it('without encryption and with no other source, the vast.ai key is missing and the text says how to give it', async () => {
    await withStore(async (make) => {
      const { store } = make()
      store.set('VAST_API_KEY', VAST_KEY)
      available = false
      const f = setup({ keys: store })
      const c = await f.svc.checkMeasure(vreq(f))
      const block = c.issues.find((i) => i.code === 'vast-key-missing')!
      expect(block.level).toBe('block')
      expect(block.message).toContain('cannot be read')
      expect(block.message).toContain('VAST_API_KEY environment variable')
      expect(block.message).not.toContain('stored or used')
    })
  })

  it('one key that cannot be read never stops the others from being masked or the lookup from running anonymously for it', async () => {
    const keys = {
      status: () => {
        throw new Error('not used here')
      },
      get: (n: QuantKeyName): string | null => {
        if (n === 'HF_TOKEN') throw new Error('cannot read')
        return n === 'VAST_API_KEY' ? VAST_KEY : 'civitai_token_0123456789'
      },
      read: (n: QuantKeyName) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : null, from: null, envVar: null })
    } as unknown as QuantKeysApi
    const f = setup({ keys })
    const masker = (f.svc as unknown as { storedKeysMasker(): (t: string) => string }).storedKeysMasker()
    expect(masker(`a ${VAST_KEY} b`)).not.toContain(VAST_KEY)
    expect(masker('x civitai_token_0123456789 y')).not.toContain('civitai_token_0123456789')
    const secrets = (f.svc as unknown as { readSecrets(): Array<string | null> }).readSecrets()
    expect(secrets).toEqual([VAST_KEY, null, 'civitai_token_0123456789'])
  })

  it('an unreadable Hugging Face token is not given to an authenticated source check', async () => {
    const f = setup({
      keys: {
        status: (): QuantKeysStatus => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: 'app', CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => {
          if (n === 'HF_TOKEN') throw new Error('cannot read')
          return n === 'VAST_API_KEY' ? VAST_KEY : null
        },
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : null, from: n === 'VAST_API_KEY' ? 'app' : null, envVar: null })
      }
    })
    await f.svc.checkMeasure(
      vreq(f, { source: '', remoteSource: 'hf:owner/repo/x.safetensors', extraSources: {}, vast: { ...DEFAULT_VAST, sendTokens: true } })
    )
    const looked = called(f, 'check-sources')
    expect(looked).toHaveLength(1)
    expect(looked[0].spec.env?.HF_TOKEN).toBe('')
  })
})

describe('one read of the vast.ai key for the SSH check and the rental', () => {
  // A key store whose vast.ai key is a new value on every read: whatever is checked must be what is used.
  function rotating(): { api: QuantKeysApi; reads: () => string[] } {
    const seen: string[] = []
    const next = (): string => {
      const v = `vastkey-read-${seen.length + 1}-0123456789`
      seen.push(v)
      return v
    }
    const api: QuantKeysApi = {
      status: (): QuantKeysStatus => ({
        encryptionAvailable: true,
        set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
        from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
        envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
        appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
        sshKey: { exists: false, publicKey: null, fingerprint: null }
      }),
      get: (n) => (n === 'VAST_API_KEY' ? 'vastkey-from-get-0123456789' : null),
      read: (n) => (n === 'VAST_API_KEY' ? { value: next(), from: 'app', envVar: null } : { value: null, from: null, envVar: null })
    }
    return { api, reads: () => seen }
  }
  const bearer = (f: VastFake): string[] => f.http.map((h) => h.headers.Authorization ?? '')

  it('the dry run checks the SSH key with the key it then uses, from a single read', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    await f.svc.vastDryRun(vreq(f))
    expect(r.reads()).toHaveLength(1)
    expect(bearer(f)).toEqual([`Bearer ${r.reads()[0]}`])
    expect(called(f, 'dry-run')[0].spec.env?.VAST_API_KEY).toBe(r.reads()[0])
  })

  it('a rental runs the same SSH check with the key it rents with, from a single read', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    const { p } = await startRun(f, { confirmed: [] })
    expect(r.reads()).toHaveLength(1)
    // the SSH key list and the account number of that key
    expect(bearer(f)).toEqual([`Bearer ${r.reads()[0]}`, `Bearer ${r.reads()[0]}`])
    expect(p.spec.env?.VAST_API_KEY).toBe(r.reads()[0])
    // and the check after the run asks with it too, not with the one stored by then
    asks(p)
    p.close(1)
    await ended(f)
    expect(called(f, 'rental-check')[0].spec.env?.VAST_API_KEY).toBe(r.reads()[0])
    expect(r.reads()).toHaveLength(1)
  })

  it('a rental is refused, and nothing is started, when the app SSH key is not on the account of that key', async () => {
    const r = rotating()
    const f = setup({ keys: r.api })
    f.httpAnswer = () => ({ status: 200, text: '{"ssh_keys": []}' })
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [] }))).rejects.toThrow(/not on your vast.ai account/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
    // and when the app SSH key does not exist at all
    const g = setup({ keys: rotating().api })
    g.ssh.exists = false
    await expect(g.svc.startMeasure(vreq(g, { confirmed: [] }))).rejects.toThrow(/Make the app SSH key/)
    expect(g.rentals).toHaveLength(0)
  })
})

describe('the SSH check and a key typed into a source use the same snapshot as the rental', () => {
  it('the price check and the rental each use one settings snapshot: the ComfyUI folder of their checks is the one of their run', async () => {
    const f = setup()
    const d = (f.svc as unknown as { d: { settings: () => typeof f.tree.settings } }).d
    let n = 0
    // Every read of the settings answers another Python: all calls of one check and its run must name the same one.
    d.settings = () => ({ ...f.tree.settings, python: `C:\\py${++n}\\python.exe` })
    await f.svc.vastDryRun(vreq(f))
    expect(new Set(f.calls.map((c) => c.spec.python)).size).toBe(1)
    f.calls = []
    const { p } = await startRun(f)
    expect(new Set([...f.calls.map((c) => c.spec.python), p.spec.python]).size).toBe(1)
    p.close(1)
    await ended(f)
  })

  const TYPED = 'hf_typed_into_a_path_0123456789'
  const fromSource = (): Partial<QuantMeasureRequest> => ({ source: '', remoteSource: `hf:owner/repo/${HF_KEY}/x.safetensors`, extraSources: {} })

  it('blocks a source that holds one of the keys, without saying which', async () => {
    const f = setup()
    const c = await f.svc.checkMeasure(vreq(f, fromSource()))
    const block = c.issues.find((i) => i.code === 'key-in-source')!
    expect(block.level).toBe('block')
    expect(block.message).toBe('A source contains one of your keys. Remove it from the path; the app uses the saved key itself.')
    expect(JSON.stringify(c)).not.toContain(TYPED)
    expect(block.message).not.toContain(HF_KEY)
    await expect(f.svc.startMeasure(vreq(f, fromSource()))).rejects.toThrow(/contains one of your keys/)
    expect(f.rentals).toHaveLength(0)
    // a key in the name of an extra file is found as well, and a source without a key is not
    const g = setup()
    expect(codes(await g.svc.checkMeasure(vreq(g, { extraSources: { [`vae/${VAST_KEY}.safetensors`]: 'hf:owner/repo/v.safetensors' } })))).toContain('block:key-in-source')
    expect(codes(await g.svc.checkMeasure(vreq(g)))).not.toContain('block:key-in-source')
  })

  it('is checked again with the keys read for the rental', async () => {
    const LATE = 'late_token_0123456789abcdef'
    const f = setup({
      keys: {
        // The check sees no Hugging Face token; the rental reads one, and the source holds it.
        status: () => ({
          encryptionAvailable: true,
          set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
          from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
          envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
          appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
          sshKey: { exists: false, publicKey: null, fingerprint: null }
        }),
        get: (n) => (n === 'VAST_API_KEY' ? VAST_KEY : null),
        read: (n) => ({ value: n === 'VAST_API_KEY' ? VAST_KEY : n === 'HF_TOKEN' ? LATE : null, from: n === 'VAST_API_KEY' ? 'app' : n === 'HF_TOKEN' ? 'pc' : null, envVar: null })
      }
    })
    const req = vreq(f, { source: '', remoteSource: `hf:owner/repo/${LATE}.safetensors`, extraSources: {}, confirmed: ['vast-tokens-sent:hf=pc,civitai=none'] })
    expect(codes(await f.svc.checkMeasure(req))).not.toContain('block:key-in-source')
    await expect(f.svc.startMeasure(req)).rejects.toThrow(/contains one of your keys/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
  })
})
