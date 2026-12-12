// The Compare extras' models (phase 4, release 4d): parsing and defaults of the server's answers, the keys, the words of
// every outcome. Plain functions, no browser.
import { describe, expect, it } from 'vitest'
import { ApiError } from './api'
import {
  AvgOptions, ExpReport, ScoreByStep, SettingsAnswer, UploadJob, UploadPlan, cardProblems, defaultPicks, emaBody, emaProblems, emaTag, folderLines, gapsNeeded, hasSteps,
  hiddenNote, interpretCardError, interpretSoupRun, interpretSoupRunError, isAbsolutePath, isSettled, keyedError, orderedPicks, parseRank, parseStrengths, planLines, probeKeyOfUrl,
  repoLink, repoProblem, reportLines, reportUrl, runsNeeded, scoreBody, scoreProblems, scoreSeries, settingsSummary, sharedExperiments, soupDestination, soupRunBody, soupRunProblems,
  startValue, rangeOf, uploadOutcome, uploadSig, estimateText, gpuText, SOUP_LOST
} from './extrasModel'

const settings = (over: Partial<SettingsAnswer> = {}): SettingsAnswer => ({
  runs: [{ id: 'a', label: 'A', partial: false }, { id: 'b', label: 'B', partial: true }],
  rows: [{ setting: 'job_name', head: true, values: ['a', 'b'], hidden_difference: false }, { setting: 'lora_rank', head: false, values: ['16', '32'], hidden_difference: false }, { setting: 'secret_x', head: false, values: ['<hidden>', '<hidden>'], hidden_difference: true }],
  same: false, partial: true, left_out: ['seed'], unavailable: [], ...over
})

describe('settings that differ', () => {
  it('counts the settings that differ, not the job-name row, and says what was left out', () => {
    expect(settingsSummary(settings())).toBe('2 settings differ; every other setting is the same in all of them. 1 setting was left out for every run because a run did not record it.')
    expect(settingsSummary(settings({ rows: [settings().rows[0]], same: true, partial: false, left_out: [] }))).toBe('The settings are the same in all of these runs.')
  })
  it('marks a difference the scrub hides', () => {
    expect(hiddenNote(settings().rows[2])).toBe('differs (hidden)')
    expect(hiddenNote(settings().rows[1])).toBeNull()
  })
})

const report = (over: Partial<ExpReport> = {}): ExpReport => ({
  name: 'e', choices: { metric: 'combined', start: 'half', how: 'mean', baseline_arm: 'a' },
  rows: [
    { arm: 'a', runs: 3, total: 3, mean: 75, sd: 2.7, ci_low: 70, ci_high: 80, copy_over: 0, kept: null, source: 'history-smoothed', points: [], labels: [] },
    { arm: 'b', runs: 3, total: 3, mean: 80, sd: 2.7, ci_low: 75, ci_high: 85, copy_over: 0, kept: null, source: null, points: [], labels: [] }
  ],
  arms: ['a', 'b'], baseline: 'a', verdicts: ['b is ahead of a by 5.0 points (95% interval 2.0 to 8.0): settled, the interval excludes 0.'], pool: '', ...over
})

describe('experiments', () => {
  it('shares an experiment when two compared runs are in it', () => {
    const list = { experiments: [{ name: 'e', runs: 4, arms: [{ arm: 'a', runs: 2, finished: 2, ids: ['history:1', 'history:2'] }, { arm: 'b', runs: 2, finished: 2, ids: ['history:3', 'history:4'] }], choices: { metric: 'combined', start: 'half', how: 'mean', baseline_arm: '' } }], choices_unreadable: false, metrics: [], hows: [] }
    expect(sharedExperiments(list, ['history:1', 'history:3']).map((e) => e.name)).toEqual(['e'])
    expect(sharedExperiments(list, ['history:1', 'history:9'])).toEqual([])
    expect(sharedExperiments(null, ['history:1'])).toEqual([])
  })
  it('reads the range as half or a whole step from 0 to 999,999,999', () => {
    expect(rangeOf('half')).toEqual({ mode: 'half', step: '' })
    expect(rangeOf(150)).toEqual({ mode: 'step', step: '150' })
    expect(startValue({ mode: 'half', step: '' })).toBe('half')
    expect(startValue({ mode: 'step', step: ' 150 ' })).toBe(150)
    expect(startValue({ mode: 'step', step: '0' })).toBe(0)
    expect(startValue({ mode: 'step', step: '-1' })).toBeNull()
    expect(startValue({ mode: 'step', step: '1.5' })).toBeNull()
    expect(startValue({ mode: 'step', step: '1000000000' })).toBeNull()
  })
  it('asks for the numbers with the choices, leaving the baseline out when none', () => {
    expect(reportUrl('my exp', { metric: 'face', start: 'half', how: 'best', baseline_arm: 'rank 16' })).toBe('/api/v1/experiments/report?name=my%20exp&metric=face&start=half&how=best&baseline=rank%2016')
    expect(reportUrl('e', { metric: 'face', start: 200, how: 'mean', baseline_arm: '' })).toBe('/api/v1/experiments/report?name=e&metric=face&start=200&how=mean')
  })
  it('works out the runs needed like the server (95% confidence, 80% power, at least 2)', () => {
    expect(runsNeeded(2.7, 5)).toBe(5)
    expect(runsNeeded(2.7, 3)).toBe(13)
    expect(runsNeeded(2.7, 8)).toBe(2)
    expect(runsNeeded(0, 4)).toBe(2)
    expect(runsNeeded(null, 4)).toBe(2)
  })
  it('gives the 3, 5 and 8 point needs for each arm against the baseline, none without a spread', () => {
    const g = gapsNeeded(report())
    expect(g).toHaveLength(1)
    expect(g[0].needed).toEqual([{ gap: 3, runs: 13 }, { gap: 5, runs: 5 }, { gap: 8, runs: 2 }])
    expect(gapsNeeded(report({ rows: [{ ...report().rows[0], runs: 1 }, report().rows[1]] }))).toEqual([])
  })
  it('tells a settled verdict from one that is not', () => {
    expect(isSettled('b is ahead of a by 5.0 points (95% interval 2.0 to 8.0): settled, the interval excludes 0.')).toBe(true)
    expect(isSettled('b is ahead of a by 1.0 points (95% interval -2.0 to 4.0): not settled. About 3 more runs')).toBe(false)
  })
})

describe('keyed presses', () => {
  const words = { lost: 'lost words', unknown: 'unknown words' }
  it('a reply that never came is lost, a gateway 5xx too', () => {
    expect(keyedError(new TypeError('Failed to fetch'), words).kind).toBe('lost')
    expect(keyedError(new ApiError(502, '502', 'Bad gateway'), words)).toMatchObject({ kind: 'lost', message: 'lost words' })
  })
  it('502 unknown is "may have started" and keeps the id the answer names, never "not started"', () => {
    const k = keyedError(new ApiError(502, 'unknown', 'The run may have started: look at Runs.', { id: 'sf1' }), words)
    expect(k).toMatchObject({ kind: 'unknown', id: 'sf1' })
    expect(k.message).toMatch(/may have started/)
    expect(keyedError(new ApiError(502, 'unknown', 'Bad.'), words).message).toBe('unknown words')
    expect(SOUP_LOST).toMatch(/may have started/)
  })
  it('in progress is busy, other 409s are refusals with their words, 503 is unavailable', () => {
    expect(keyedError(new ApiError(409, 'in_progress', 'x'), words).kind).toBe('busy')
    expect(keyedError(new ApiError(409, 'refused', 'No: too big'), words)).toMatchObject({ kind: 'refused', message: 'No: too big' })
    expect(keyedError(new ApiError(503, 'unavailable', 'Not here'), words).kind).toBe('unavailable')
    expect(keyedError(new ApiError(400, 'bad', 'Bad body'), words)).toMatchObject({ kind: 'error', message: 'Bad body' })
  })
  it('a soup run answer: started with a run, queued with an entry, or refused in words', () => {
    expect(interpretSoupRun({ started: true, run: 'history:x', entry: null, message: 'Started.' })).toMatchObject({ kind: 'started', run: 'history:x' })
    expect(interpretSoupRun({ started: false, run: null, entry: 'queue:7', message: 'Queued.' })).toMatchObject({ kind: 'started', entry: 'queue:7' })
    expect(interpretSoupRun({ started: false, run: null, entry: null, message: 'No.' })).toMatchObject({ kind: 'refused', message: 'No.' })
    expect(interpretSoupRunError(new ApiError(502, 'unknown', 'It may have started or been queued. Look at Runs.')).kind).toBe('unknown')
  })
})

const opts = (): AvgOptions => ({
  runs: [
    { id: 'history:a', label: 'Run A', job: 'job-a', ok: true, reason: null, live: false, checkpoints: ['history:a::a_000100.safetensors', 'history:a::a_000200.safetensors'], files: [
      { key: 'history:a::a.safetensors', name: 'a.safetensors', kind: 'final', step: null, expert: null, size: 1, modified: 1, url: '' },
      { key: 'history:a::a_000100.safetensors', name: 'a_000100.safetensors', kind: 'step', step: 100, expert: null, size: 1, modified: 1, url: '' },
      { key: 'history:a::a_000200.safetensors', name: 'a_000200.safetensors', kind: 'step', step: 200, expert: null, size: 1, modified: 1, url: '' }] },
    { id: 'history:b', label: 'Run B', job: 'job-b', ok: true, reason: null, live: false, checkpoints: [], files: [{ key: 'history:b::b.safetensors', name: 'b.safetensors', kind: 'final', step: null, expert: null, size: 1, modified: 1, url: '' }] },
    { id: 'history:c', label: 'Run C', job: 'job-c', ok: false, reason: 'Wan 2.2', live: false, checkpoints: [], files: [] },
    { id: 'history:d', label: 'Run D', job: 'job-d', ok: true, reason: null, live: true, checkpoints: [], files: [{ key: 'history:d::d.safetensors', name: 'd.safetensors', kind: 'final', step: null, expert: null, size: 1, modified: 1, url: '' }] }
  ],
  busy: false, defaults: { rank: 32, strengths: '1.0, 1.15, 1.3', ema: { mode: 'power', sigma: 0.15, decay: 0.5, end_decay: null, rank: null } }
})

describe('average', () => {
  it('starts with each usable run\'s final file ticked, none of a refused or running run', () => {
    expect(defaultPicks(opts())).toEqual(['history:a::a.safetensors', 'history:b::b.safetensors'])
  })
  it('keeps the page\'s order so the first file is the first run\'s, whatever the tick order', () => {
    const o = opts()
    const keys = orderedPicks(o, ['history:b::b.safetensors', 'history:a::a_000100.safetensors'])
    expect(keys).toEqual(['history:a::a_000100.safetensors', 'history:b::b.safetensors'])
    expect(soupDestination(o, keys)).toMatchObject({ file: 'job-a_soup_plain.safetensors' })
    expect(soupDestination(o, [])).toBeNull()
  })
  describe('where a seed soup goes in a race', () => {
    const file = (id: string, name: string) => ({ key: `${id}::${name}`, name, kind: 'final', step: null, expert: null, size: 1, modified: 1, url: '' })
    const run = (id: string, label: string, job: string, name = 'x.safetensors') => ({ id, label, job, ok: true, reason: null, live: false, checkpoints: [], files: [file(id, name)] })
    const race = (): AvgOptions => ({
      ...opts(),
      runs: [
        run('history:r', 'My race', 'job'),
        run('history:r~fast', 'My race: fast', 'job_fast'),
        run('history:r~slow', 'My race: slow', 'job_slow'),
        run('history:b', 'Run B', 'job-b')
      ]
    })
    const key = (id: string) => `${id}::x.safetensors`
    it('puts files of one configuration in its own folder name, in its column', () => {
      expect(soupDestination(race(), [key('history:r~fast')])).toMatchObject({ file: 'job_fast_soup_plain.safetensors', column: true, race: false, note: null })
    })
    it('puts files that mix a race\'s configurations in the race\'s own files, in no column', () => {
      const d = soupDestination(race(), [key('history:r~fast'), key('history:r~slow')])
      expect(d).toMatchObject({ file: 'job_soup_plain.safetensors', column: false, race: true, label: 'My race' })
      expect(d?.note).toContain('not in a column')
    })
    it('does the same for a configuration and the race\'s own file, in either order', () => {
      const a = soupDestination(race(), [key('history:r'), key('history:r~fast')])
      const b = soupDestination(race(), [key('history:r~fast'), key('history:r')])
      expect(a).toMatchObject({ file: 'job_soup_plain.safetensors', column: false, race: true })
      expect(b).toMatchObject({ file: 'job_soup_plain.safetensors', column: false, race: true })
      expect(a?.note).toContain('mixes configurations')
    })
    it('never names a configuration when a configuration\'s file comes first and other runs follow', () => {
      const d = soupDestination(race(), [key('history:r~fast'), key('history:b')])
      expect(d).toMatchObject({ file: 'job_soup_plain.safetensors', column: false, race: true })
      expect(d?.note).toContain('not in a column')
    })
    it('keeps the first file\'s run for ordinary runs', () => {
      expect(soupDestination(race(), [key('history:b'), key('history:r~fast')])).toMatchObject({ file: 'job-b_soup_plain.safetensors', column: false, race: false, note: null })
    })
  })
  it('reads rank as typed: blank only where it means the inputs\' rank, 0 is exact, at most 4096', () => {
    expect(parseRank('', true)).toEqual({ ok: true, value: null })
    expect(parseRank('', false).ok).toBe(false)
    expect(parseRank('0', false)).toEqual({ ok: true, value: 0 })
    expect(parseRank('4096', false)).toEqual({ ok: true, value: 4096 })
    expect(parseRank('4097', false).ok).toBe(false)
    expect(parseRank('3.5', true).ok).toBe(false)
  })
  it('reads strengths as numbers above 0', () => {
    expect(parseStrengths('1.0, 1.15 1.3')).toEqual([1, 1.15, 1.3])
    expect(parseStrengths('')).toBeNull()
    expect(parseStrengths('1, 0')).toBeNull()
    expect(parseStrengths('1, x')).toBeNull()
  })
  it('builds the soup run body, with the name only when typed, and refuses fewer than 2 files', () => {
    const keys = ['history:a::a.safetensors', 'history:b::b.safetensors']
    expect(soupRunBody({ keys, rank: '32', strengths: '1.0, 1.15', name: '' })).toEqual({ files: keys, rank: 32, strengths: '1.0, 1.15' })
    expect(soupRunBody({ keys, rank: '0', strengths: '1', name: ' mine ' })).toMatchObject({ rank: 0, name: 'mine' })
    expect(soupRunBody({ keys: [keys[0]], rank: '32', strengths: '1', name: '' })).toBeNull()
    expect(soupRunProblems({ keys: [keys[0]], rank: '32', strengths: 'x', name: '' })).toEqual(['Tick at least 2 files.', 'Strengths are numbers above 0, separated by commas or spaces.'])
  })
  it('checks the EMA inputs: sigma 0.01 to 0.28, decay 0 to 0.999, at least 2 picked files', () => {
    const base = { files: 'checkpoints' as const, keys: [], mode: 'power' as const, sigma: '0.15', decay: '0.5', endDecay: '', rank: '' }
    expect(emaProblems(base)).toEqual([])
    expect(emaProblems({ ...base, sigma: '0.3' })).toHaveLength(1)
    expect(emaProblems({ ...base, sigma: '0.005' })).toHaveLength(1)
    expect(emaProblems({ ...base, mode: 'decay', decay: '1' })).toHaveLength(1)
    expect(emaProblems({ ...base, mode: 'decay', decay: '0.9', endDecay: '0.999' })).toEqual([])
    expect(emaProblems({ ...base, files: 'picked', keys: ['a'] })).toEqual(['Tick at least 2 checkpoints.'])
  })
  it('builds the EMA body and names the file like the server (sr<sigma>, b<decay>[-<end>])', () => {
    const base = { files: 'checkpoints' as const, keys: [], mode: 'power' as const, sigma: '0.15', decay: '0.5', endDecay: '', rank: '' }
    expect(emaBody(base)).toEqual({ files: 'checkpoints', mode: 'power', sigma: 0.15, rank: null, confirm: true })
    const d = { ...base, mode: 'decay' as const, decay: '0.9', endDecay: '0.99', rank: '0', files: 'picked' as const, keys: ['k1', 'k2'] }
    expect(emaBody(d)).toEqual({ files: ['k1', 'k2'], mode: 'decay', decay: 0.9, end_decay: 0.99, rank: 0, confirm: true })
    expect(emaTag(base)).toBe('sr0.15')
    expect(emaTag(d)).toBe('b0.9-0.99')
    expect(emaBody({ ...base, sigma: 'x' })).toBeNull()
  })
  it('lists the report numbers', () => {
    expect(reportLines({ agreement: 0.97312, norm_ratio: 1.0234, energy: 0.91 })).toEqual(['Agreement 0.9731', 'Norm ratio 1.023', 'Retained energy 0.91'])
    expect(reportLines(null)).toEqual([])
  })
})

describe('score sample folders', () => {
  const d = { runs: ['history:a'], folders: 'C:\\pics\\one\n\n  /mnt/two  \n', refs: '', baseline: '', gpu: 'cpu', faceWeight: '70' }
  it('takes one full path per line', () => {
    expect(folderLines(d.folders)).toEqual(['C:\\pics\\one', '/mnt/two'])
    expect(isAbsolutePath('C:\\x')).toBe(true)
    expect(isAbsolutePath('\\\\server\\share')).toBe(true)
    expect(isAbsolutePath('/a')).toBe(true)
    expect(isAbsolutePath('pics/one')).toBe(false)
  })
  it('builds the body, with references and baseline only when chosen', () => {
    expect(scoreBody(d)).toEqual({ runs: ['history:a'], folders: [{ path: 'C:\\pics\\one' }, { path: '/mnt/two' }], gpu: 'cpu', face_weight: 70 })
    expect(scoreBody({ ...d, refs: 'history:a', baseline: 'D:\\base' })).toMatchObject({ refs: { from: 'history:a' }, baseline: 'D:\\base' })
  })
  it('refuses nothing picked, relative paths, more than 8 rows, a bad face weight', () => {
    expect(scoreProblems({ ...d, runs: [], folders: '' })).toEqual(['Pick a run or type a folder.'])
    expect(scoreProblems({ ...d, folders: 'pics/one' })).toEqual(['The full path is needed: pics/one'])
    expect(scoreProblems({ ...d, runs: Array.from({ length: 8 }, (_, i) => String(i)) })).toEqual(['At most 8 runs and folders in all.'])
    expect(scoreProblems({ ...d, faceWeight: '101' })).toEqual(['Face weight is a number from 0 to 100.'])
    expect(scoreBody({ ...d, faceWeight: '' })).toBeNull()
  })
  it('draws a line per run when there are steps', () => {
    const rows: ScoreByStep[] = [
      { run: 'A', step: 100, face: 0.5, gold: null, body: null, n_face: 1, n_body: 0 },
      { run: 'A', step: 0, face: 0.3, gold: null, body: null, n_face: 1, n_body: 0 },
      { run: 'B', step: 0, face: 0.4, gold: null, body: null, n_face: 1, n_body: 0 }
    ]
    expect(scoreSeries(rows, 'face')).toEqual([{ name: 'A', index: 0, data: [[0, 0.3], [100, 0.5]] }, { name: 'B', index: 1, data: [[0, 0.4]] }])
    expect(scoreSeries(rows, 'gold').every((s) => s.data.length === 0)).toBe(true)
    expect(hasSteps(rows)).toBe(true)
    expect(hasSteps(rows.slice(1, 2))).toBe(false)
  })
  it('keeps a run\'s colour index across metrics and tells two same-named runs apart', () => {
    const r = (run: string, step: number, face: number | null, gold: number | null): ScoreByStep => ({ run, step, face, gold, body: null, n_face: 1, n_body: 0 })
    const rows = [r('A', 0, 0.1, null), r('A', 100, 0.2, null), r('B', 0, 0.3, 0.5), r('B', 100, 0.4, 0.6)]
    expect(scoreSeries(rows, 'gold').map((s) => [s.name, s.index, s.data.length])).toEqual([['A', 0, 0], ['B', 1, 2]]) // B stays second even though A has no gold
    const twins = [r('X', 0, 0.1, null), r('X', 100, 0.2, null), r('X', 0, 0.3, null), r('X', 100, 0.4, null)]
    expect(scoreSeries(twins, 'face').map((s) => [s.name, s.index])).toEqual([['X', 0], ['X (2)', 1]])
  })
  it('words the estimate and the GPU', () => {
    expect(estimateText(66)).toBe('about 66 s')
    expect(estimateText(600)).toBe('about 10 min')
    expect(estimateText(null)).toBe('')
    expect(gpuText({ device: 'cuda:0', free: false, held_by: 'a training run' })).toBe('cuda:0 is held by a training run.')
    expect(gpuText({ device: 'cpu', free: true, held_by: null })).toMatch(/CPU/)
  })
})

describe('model card and upload', () => {
  it('needs a title, a repo file name and a licence name for "other"', () => {
    const f = { title: 'T', repo_file: 'x.safetensors', trigger_word: '', description: '', license_id: '', license_name: '', license_link: '', widget_prompt: '', include_scores: false, images: [], allow_job_name: false }
    expect(cardProblems(f)).toEqual([])
    expect(cardProblems({ ...f, title: ' ', license_id: 'other' })).toEqual(['Give the card a title.', 'Give the licence a name, or pick another licence choice.'])
  })
  it('reads a privacy refusal with its problems, and the only-the-job-name case', () => {
    const e = new ApiError(400, 'privacy', 'The card was not finished.', { problems: [{ level: 'warn', where: 'README', message: 'job name' }], only_job_name: true })
    expect(interpretCardError(e)).toEqual({ kind: 'privacy', message: 'The card was not finished.', problems: [{ level: 'warn', where: 'README', message: 'job name' }], onlyJobName: true })
    expect(interpretCardError(new ApiError(409, 'exists', 'A card is there.')).kind).toBe('exists')
    expect(interpretCardError(new ApiError(409, 'busy', 'Another is writing.')).kind).toBe('busy')
    expect(interpretCardError(new ApiError(409, 'state', 'Running.'))).toEqual({ kind: 'error', message: 'Running.' })
  })
  it('wants user/name', () => {
    expect(repoProblem('')).toBe('Type the repo as user/name.')
    expect(repoProblem('a/b')).toBeNull()
    expect(repoProblem('a/b/c')).not.toBeNull()
    expect(repoProblem('no-slash')).not.toBeNull()
  })
  const plan = (over: Partial<UploadPlan> = {}): UploadPlan => ({ repo_id: 'u/r', exists: false, visibility: null, will_create: true, private: true, files: [{ name: 'README.md', size: 10 }, { name: 'l.safetensors', size: 20 }], readme_replaced: false, public_warning: false, manifest_hash: 'h', ...over })
  it('states what the plan does', () => {
    expect(planLines(plan())).toEqual(['u/r does not exist: it will be created as private.', '2 files will be uploaded in one commit.'])
    expect(planLines(plan({ exists: true, visibility: 'public', will_create: false, readme_replaced: true }))).toEqual(['u/r exists and is public. Its visibility is kept.', '2 files will be uploaded in one commit.', 'The README in the repo is replaced by this card.'])
  })
  const job = (outcome: UploadJob['outcome'], over: Partial<UploadJob> = {}): UploadJob => ({ id: 'u1', run: 'history:a', repo_id: 'u/r', state: outcome === 'done' ? 'done' : 'failed', outcome, url: 'https://huggingface.co/u/r', message: null, started: 1, ended: 2, ...over })
  it('words every outcome as the contract says', () => {
    expect(uploadOutcome(job('done'))).toEqual({ tone: 'ok', text: 'Uploaded to u/r.' })
    expect(uploadOutcome(job('failed_nothing_uploaded', { message: 'The hub said no.' }))).toEqual({ tone: 'error', text: 'Nothing was uploaded. The hub said no.' })
    expect(uploadOutcome(job('repo_created_nothing_uploaded')).text).toMatch(/was created, but nothing was uploaded/)
    expect(uploadOutcome(job('repo_may_exist_nothing_uploaded')).text).toMatch(/may exist: look at the repo and its visibility first/)
    expect(uploadOutcome(job('may_have_uploaded')).text).toMatch(/may have gone through: check the repo u\/r before trying again/)
    expect(uploadOutcome(job(null, { state: 'failed' })).text).toMatch(/check the repo u\/r before trying again/)
  })
  it('links the repo only for a done upload and only to huggingface.co', () => {
    expect(repoLink(job('done'))).toBe('https://huggingface.co/u/r')
    expect(repoLink(job('done', { url: 'https://evil.example/u/r' }))).toBeNull()
    expect(repoLink(job('done', { url: 'javascript:alert(1)' }))).toBeNull()
    expect(repoLink(job('may_have_uploaded'))).toBeNull()
  })
  it('the upload key\'s identity has no token in it', () => {
    const s = uploadSig('history:a', 'u/r', true, false, 'h')
    expect(s).not.toMatch(/token/i)
    expect(s).toBe(uploadSig('history:a', 'u/r', true, false, 'h'))
    expect(s).not.toBe(uploadSig('history:a', 'u/r', false, false, 'h'))
  })
  it('finds a probe picture\'s key from its address', () => {
    expect(probeKeyOfUrl('/api/v1/runs/history:a/files/probes/step000300_face_1.png')).toBe('step000300_face_1.png')
    expect(probeKeyOfUrl('/api/v1/runs/history:a/files/probes/sub%20dir/p.png?thumb=1')).toBe('sub dir/p.png')
    expect(probeKeyOfUrl('/somewhere/else.png')).toBeNull()
  })
})
