// Skills for RE sessions: the loader (bundled folder + the user's), the prompt section, the rulz__load_skill tool and
// the batch option. The session and pool halves are in re-session.test.ts and re-pool.test.ts.
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeEach, describe, expect, it } from 'vitest'
import { cleanBatchOptions, DEFAULT_BATCH_OPTIONS } from '@shared/batch'
import { DEFAULT_RE_SETTINGS, reStarterTools, runsWithoutAsking, SKILL_TOOL, starterToolsThatAsk } from '@shared/re'
import {
  cleanDescription,
  MAX_SKILL_BYTES,
  MAX_SKILL_DESCRIPTION,
  MAX_SKILLS,
  mergeSkills,
  parseSkillFile,
  skillsPromptSection,
  SKILL_NAME,
  withSkillsSection
} from '@shared/skills'
import { availableToolsOf, toolRequestOf } from '@shared/toolSession'
import { RE_SYSTEM_PROMPT } from '@shared/re'
import { McpManager } from '../src/main/mcp/manager'
import { combineSkills, loadSkillRoot, SkillLibrary } from '../src/main/re/skills'

const root = mkdtempSync(join(tmpdir(), 'rulz-skills-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

let n = 0
/** A fresh empty folder. */
const folder = (): string => {
  const d = join(root, `f${++n}`)
  mkdirSync(d, { recursive: true })
  return d
}
const skillText = (name: string, description = `About ${name}`, body = `# ${name}\n\nDo the thing.`): string => `---\nname: ${name}\ndescription: ${description}\n---\n\n${body}\n`
/** Writes <dir>/<path>/SKILL.md. */
const put = (dir: string, path: string, text: string): void => {
  mkdirSync(join(dir, path), { recursive: true })
  writeFileSync(join(dir, path, 'SKILL.md'), text)
}

describe('parseSkillFile', () => {
  it('reads the name and description and strips the front matter from the body', () => {
    const r = parseSkillFile('---\nname: my-skill\ndescription: Does a thing\n---\n\n# Title\n\nBody text.\n')
    expect(r).toEqual({ skill: { name: 'my-skill', description: 'Does a thing', body: '# Title\n\nBody text.' } })
  })
  it('reads CRLF files, quoted values, a BOM and folded descriptions', () => {
    const r = parseSkillFile('\uFEFF---\r\nname: "quoted-1"\r\ndescription: >\r\n  first part\r\n  second part\r\n---\r\nbody\r\n')
    expect(r).toEqual({ skill: { name: 'quoted-1', description: 'first part second part', body: 'body' } })
  })
  it('strips the REAP prefix and squeezes white space in the description', () => {
    expect(cleanDescription('REA prompt pack:  Feature tracing   (any program) (3 prompts).\tUse when X.')).toBe('Feature tracing (any program) (3 prompts). Use when X.')
    const r = parseSkillFile('---\nname: a\ndescription: REA prompt pack:  Games (4 prompts)\n---\nx')
    expect(r).toMatchObject({ skill: { description: 'Games (4 prompts)' } })
  })
  it('cuts a long description to 300 characters', () => {
    const d = cleanDescription('word '.repeat(200))
    expect(d.length).toBeLessThanOrEqual(MAX_SKILL_DESCRIPTION)
    expect(d.endsWith('…')).toBe(true)
  })
  it('refuses a file with no front matter, an unclosed one, a bad name or no description', () => {
    expect(parseSkillFile('# Just markdown')).toHaveProperty('error')
    expect(parseSkillFile('---\nname: a\ndescription: b\nbody')).toHaveProperty('error')
    expect(parseSkillFile('---\ndescription: b\n---\nx')).toHaveProperty('error')
    expect(parseSkillFile('---\nname: a\n---\nx')).toHaveProperty('error')
    for (const bad of ['Upper', '-lead', 'has space', '../x', 'a/b', '', 'x'.repeat(65)]) {
      expect(parseSkillFile(`---\nname: ${bad}\ndescription: d\n---\nx`), bad).toHaveProperty('error')
    }
    expect(SKILL_NAME.test('x'.repeat(64))).toBe(true)
  })
})

describe('the loader', () => {
  it('finds SKILL.md files one and two levels below the root, and nothing deeper', async () => {
    const dir = folder()
    put(dir, 'one', skillText('one'))
    put(dir, 'group/two', skillText('two'))
    put(dir, 'group/deeper/three', skillText('three'))
    writeFileSync(join(dir, 'SKILL.md'), skillText('top'))
    const skills = await loadSkillRoot(dir, 'user')
    expect(skills.map((s) => s.name).sort()).toEqual(['one', 'two'])
    expect(skills.every((s) => s.source === 'user')).toBe(true)
  })

  it('skips bad names, files without front matter and oversize files, with a line each in the log', async () => {
    const dir = folder()
    put(dir, 'good', skillText('good'))
    put(dir, 'badname', skillText('Bad Name'))
    put(dir, 'plain', '# no front matter\n')
    put(dir, 'huge', skillText('huge', 'big', 'x'.repeat(MAX_SKILL_BYTES + 1)))
    const log: string[] = []
    const skills = await loadSkillRoot(dir, 'bundled', (m) => void log.push(m))
    expect(skills.map((s) => s.name)).toEqual(['good'])
    expect(log).toHaveLength(3)
    expect(log.join('\n')).toMatch(/badname/)
    expect(log.join('\n')).toMatch(/plain/)
    expect(log.join('\n')).toMatch(/larger than 64 KB/)
  })

  it('gives no skills (and no log line) for a folder that does not exist', async () => {
    const log: string[] = []
    expect(await loadSkillRoot(join(root, 'nothing-here'), 'user', (m) => void log.push(m))).toEqual([])
    expect(log).toEqual([])
  })

  it('lets a user skill override a bundled one of the same name', async () => {
    const bundled = folder()
    const user = folder()
    put(bundled, 'a', skillText('shared', 'bundled one', 'bundled body'))
    put(bundled, 'b', skillText('only-bundled'))
    put(user, 'x', skillText('shared', 'mine', 'my body'))
    put(user, 'y', skillText('only-mine'))
    const lib = new SkillLibrary({ bundledDir: () => bundled, userDir: () => user })
    const skills = await lib.skills()
    expect(skills.map((s) => `${s.name}:${s.source}`)).toEqual(['only-bundled:bundled', 'only-mine:user', 'shared:user'])
    expect((await lib.load('shared')).text).toContain('my body')
    expect(await lib.info()).toMatchObject({ count: 3, bundled: 1, user: 2 })
  })

  it('caps the skills at 200 and keeps the user ones first', () => {
    const mk = (name: string, source: 'bundled' | 'user') => ({ name, description: 'd', body: 'b', source })
    const bundled = Array.from({ length: 150 }, (_, i) => mk(`b${String(i).padStart(3, '0')}`, 'bundled'))
    const user = Array.from({ length: 100 }, (_, i) => mk(`u${String(i).padStart(3, '0')}`, 'user'))
    const all = combineSkills(bundled, user)
    expect(all).toHaveLength(MAX_SKILLS)
    expect(all.filter((s) => s.source === 'user')).toHaveLength(100)
    expect(mergeSkills([mk('b', 'bundled')], [mk('a', 'user'), mk('b', 'user')]).map((s) => `${s.name}:${s.source}`)).toEqual(['a:user', 'b:user'])
  })

  it('reads lazily, caches, and reads again when the user folder changes or on reload()', async () => {
    const bundled = folder()
    const one = folder()
    const two = folder()
    put(bundled, 'b', skillText('bundled-skill'))
    put(one, 'a', skillText('from-one'))
    put(two, 'a', skillText('from-two'))
    let user = one
    const lib = new SkillLibrary({ bundledDir: () => bundled, userDir: () => user })
    expect((await lib.skills()).map((s) => s.name)).toEqual(['bundled-skill', 'from-one'])
    // Changing the files on disk is not seen until reload (the library is cached).
    put(one, 'late', skillText('late-one'))
    expect((await lib.skills()).map((s) => s.name)).toEqual(['bundled-skill', 'from-one'])
    lib.reload()
    expect((await lib.skills()).map((s) => s.name)).toEqual(['bundled-skill', 'from-one', 'late-one'])
    // A new folder in the settings is read at the next use.
    user = two
    expect((await lib.skills()).map((s) => s.name)).toEqual(['bundled-skill', 'from-two'])
    user = ''
    expect((await lib.skills()).map((s) => s.name)).toEqual(['bundled-skill'])
  })
})

describe('the bundled skills', () => {
  const bundledDir = join(__dirname, '..', 'resources', 're-skills')

  it('are all there, with valid names (catches a packaging mistake)', async () => {
    const log: string[] = []
    const skills = await loadSkillRoot(bundledDir, 'bundled', (m) => void log.push(m))
    expect(log).toEqual([])
    // One folder per skill below resources/re-skills/reap.
    const folders = readdirSync(join(bundledDir, 'reap'), { withFileTypes: true }).filter((e) => e.isDirectory())
    expect(skills).toHaveLength(folders.length)
    expect(skills).toHaveLength(22)
    for (const s of skills) {
      expect(s.name, s.name).toMatch(SKILL_NAME)
      expect(s.description, s.name).not.toMatch(/^REA prompt pack:/)
      expect(s.description.length, s.name).toBeGreaterThan(10)
      expect(s.body.length, s.name).toBeGreaterThan(100)
      expect(s.body, s.name).not.toMatch(/^---/)
    }
    expect(new Set(skills.map((s) => s.name)).size).toBe(skills.length)
  })

  it('make a prompt section under about 2,000 tokens that lists every one', async () => {
    const lib = new SkillLibrary({ bundledDir: () => bundledDir, userDir: () => '' })
    const skills = await lib.skills()
    const section = await lib.section()
    for (const s of skills) expect(section).toContain(`- ${s.name}: ${s.description}`)
    expect(section.length / 4).toBeLessThan(2000)
  })
})

describe('the system prompt section', () => {
  const skills = [
    { name: 'alpha', description: 'First skill' },
    { name: 'beta-2', description: 'Second skill' }
  ]
  it('lists every skill and says how to use them', () => {
    const s = skillsPromptSection(skills)
    expect(s.startsWith('Skills\n')).toBe(true)
    expect(s).toContain('- alpha: First skill\n- beta-2: Second skill')
    expect(s).toContain(SKILL_TOOL)
    expect(s).toMatch(/placeholder/)
    expect(s).toMatch(/usually one/)
    expect(s).toMatch(/authorization/)
    expect(s).toMatch(/static analysis first/)
  })
  it('adds nothing when there are no skills, and leaves the prompt as it was', () => {
    expect(skillsPromptSection([])).toBe('')
    expect(withSkillsSection(RE_SYSTEM_PROMPT, '')).toBe(RE_SYSTEM_PROMPT)
    expect(withSkillsSection(RE_SYSTEM_PROMPT, skillsPromptSection(skills))).toBe(`${RE_SYSTEM_PROMPT}\n\n${skillsPromptSection(skills)}`)
  })
})

describe('rulz__load_skill', () => {
  let bundled: string
  let lib: SkillLibrary
  beforeEach(() => {
    bundled = folder()
    put(bundled, 'first', skillText('first', 'The first', '# First\n\nStep one.'))
    put(bundled, 'second', skillText('second'))
    lib = new SkillLibrary({ bundledDir: () => bundled, userDir: () => '' })
  })

  it('returns the skill body without the front matter', async () => {
    const r = await lib.load('first')
    expect(r.isError).toBe(false)
    expect(r.text).toContain('# First\n\nStep one.')
    expect(r.text).not.toContain('description:')
  })

  it('answers an unknown name with the valid names', async () => {
    const r = await lib.load('nope')
    expect(r.isError).toBe(true)
    expect(r.text).toContain('There is no skill "nope"')
    expect(r.text).toContain('first, second')
    const none = await lib.load(undefined)
    expect(none.isError).toBe(true)
    expect(none.text).toContain('A skill name is required')
  })

  it('refuses names that are paths and never reads a file', async () => {
    // A file the name would reach if it were used as a path.
    writeFileSync(join(bundled, 'secret.txt'), 'SECRET')
    for (const name of ['../x', '..\\x', 'first/../second', join(bundled, 'first', 'SKILL.md'), 'C:\\Windows\\win.ini', 'first/SKILL.md', '../secret', 'FIRST']) {
      const r = await lib.load(name)
      expect(r.isError, name).toBe(true)
      expect(r.text, name).not.toContain('SECRET')
      expect(r.text, name).not.toContain('Step one')
    }
  })

  it('works through the MCP manager, where the built-in tool is listed and answers', async () => {
    const mgr = new McpManager(join(root, 'mcp.json'), () => undefined, undefined, undefined, undefined, undefined, lib)
    await mgr.init()
    expect(mgr.availableTools(new Set()).map((t) => t.qualifiedName)).toContain(SKILL_TOOL)
    const r = await mgr.callTool({ name: SKILL_TOOL, arguments: JSON.stringify({ name: 'first' }) })
    expect(r.isError).toBeFalsy()
    expect(r.text).toContain('Step one.')
    const bad = await mgr.callTool({ name: SKILL_TOOL, arguments: JSON.stringify({ name: '../x' }) })
    expect(bad.isError).toBe(true)
    // Without a library the tool answers that there are none.
    const bare = new McpManager(join(root, 'mcp.json'), () => undefined)
    await bare.init()
    expect((await bare.callTool({ name: SKILL_TOOL, arguments: '{"name":"first"}' })).isError).toBe(true)
  })

  it('is offered only when skills are on', async () => {
    const mgr = new McpManager(join(root, 'mcp.json'), () => undefined, undefined, undefined, undefined, undefined, lib)
    await mgr.init()
    const servers = mgr.status()
    const names = (skills: boolean, practice = false): string[] => availableToolsOf(servers, { disabledTools: [] }, { skills, practice }).map((t) => t.qualifiedName)
    expect(names(false)).not.toContain(SKILL_TOOL)
    expect(names(false, true)).not.toContain(SKILL_TOOL)
    expect(names(true)).toContain(SKILL_TOOL)
    expect(names(true, true)).toContain(SKILL_TOOL)
    // The request to the model carries the flag, so main offers the tool.
    const settings = { toolsEnabled: true, toolMode: 'all' as const, toolBudgetTokens: 6000, disabledTools: [], re: { toolBudgetTokens: 16000 } }
    expect(toolRequestOf(servers, settings, [], { re: true, skills: true })).toMatchObject({ skills: true })
    expect(toolRequestOf(servers, settings, [], { re: true })).not.toHaveProperty('skills')
  })

  it('is a starter tool of a session with skills on, and only then', () => {
    expect(reStarterTools(true)).toContain(SKILL_TOOL)
    expect(reStarterTools(false)).not.toContain(SKILL_TOOL)
  })

  it('runs without asking, and inside the fence of a remote model', () => {
    const tool = { qualifiedName: SKILL_TOOL, server: 'rulz', name: 'load_skill' }
    const strict = { confirmToolCalls: true, allowedTools: [], re: { autoApproveStatic: true } }
    expect(runsWithoutAsking(strict, tool, true)).toBe(true)
    for (const rea of ['private', 'opened', 'other'] as const) {
      expect(runsWithoutAsking(strict, tool, true, { args: '{"name":"first"}', roots: [], rea }), rea).toBe(true)
    }
    // A name that looks like a path is not an argument the fence reads as one; the tool itself refuses it.
    expect(runsWithoutAsking(strict, tool, true, { args: '{"name":"C:\\\\x"}', roots: [], rea: 'private' })).toBe(true)
    // Outside an RE session the normal rules apply.
    expect(runsWithoutAsking(strict, tool, false)).toBe(false)
    // In an RE session it never asks, even with auto-approve off: it only returns skill text, and a batch run would refuse it.
    expect(runsWithoutAsking({ ...strict, re: { autoApproveStatic: false } }, tool, true)).toBe(true)
    // So a batch run does not refuse it at the start, whatever the approval settings.
    expect(starterToolsThatAsk({ ...strict }, [tool])).toEqual([])
    expect(starterToolsThatAsk({ ...strict, re: { autoApproveStatic: false } }, [tool])).toEqual([])
  })
})

describe('the settings and the batch option', () => {
  it('has skills on for interactive sessions and off for practice by default, with no folder', () => {
    expect(DEFAULT_RE_SETTINGS).toMatchObject({ skills: true, skillsDir: '', practiceSkills: false })
  })

  it('keeps skills when it is on and leaves an older option set exactly as it was', () => {
    expect(cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, skills: true })).toEqual({ ...DEFAULT_BATCH_OPTIONS, skills: true })
    expect(cleanBatchOptions(DEFAULT_BATCH_OPTIONS)).toEqual(DEFAULT_BATCH_OPTIONS)
    // An old saved run has no skills option: it reads as off.
    const old = { family: 'xor', onlyUnsolved: true, maxTasks: 5, attempts: 2, minutesPerTask: 10 }
    expect(cleanBatchOptions(old).skills).toBeUndefined()
    expect(cleanBatchOptions(old)).toEqual(old)
    for (const junk of ['yes', 1, null, {}, false]) expect(cleanBatchOptions({ skills: junk as never }).skills, String(junk)).toBeUndefined()
  })
})
