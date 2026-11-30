// The skill library of Reverse Engineering sessions: skills bundled with the app and, optionally, the user's own
// folder. Read lazily, cached, and read again when the user's folder setting changes (or on reload()).
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import type { ReSkillsInfo } from '@shared/types'
import { MAX_SKILL_BYTES, MAX_SKILLS, mergeSkills, parseSkillFile, skillsPromptSection, SKILL_NAME, unknownSkillText, type Skill } from '@shared/skills'

export interface SkillLibraryDeps {
  /** The folder with the skills that ship with the app. */
  bundledDir(): string
  /** The user's skills folder from the settings; '' = none. */
  userDir(): string
  warn?(message: string): void
}

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/**
 * Every `*\/SKILL.md` up to two levels below `root` (`root/<skill>/SKILL.md` and `root/<group>/<skill>/SKILL.md`).
 * A file that cannot be used is skipped with a line in the log; a missing folder gives no skills.
 */
export async function loadSkillRoot(root: string, source: Skill['source'], warn: (m: string) => void = () => undefined): Promise<Skill[]> {
  const out: Skill[] = []
  const dirs = async (dir: string): Promise<string[]> => {
    try {
      const entries = await fs.readdir(dir, { withFileTypes: true })
      return entries.filter((e) => e.isDirectory()).map((e) => e.name).sort()
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT' && dir === root) warn(`Skills folder ${root} could not be read: ${errorText(e)}`)
      return []
    }
  }
  const readOne = async (folder: string): Promise<void> => {
    const file = join(folder, 'SKILL.md')
    try {
      const st = await fs.stat(file).catch(() => null)
      if (!st?.isFile()) return
      if (st.size > MAX_SKILL_BYTES) return warn(`Skill file ${file} skipped: larger than ${MAX_SKILL_BYTES / 1024} KB.`)
      const raw = await fs.readFile(file)
      // Checked again on what was read: the file may have grown since stat.
      if (raw.length > MAX_SKILL_BYTES) return warn(`Skill file ${file} skipped: larger than ${MAX_SKILL_BYTES / 1024} KB.`)
      const parsed = parseSkillFile(raw.toString('utf8'))
      if ('error' in parsed) return warn(`Skill file ${file} skipped: ${parsed.error}.`)
      out.push({ ...parsed.skill, source })
    } catch (e) {
      warn(`Skill file ${file} skipped: ${errorText(e)}`)
    }
  }
  const full = (): boolean => out.length > MAX_SKILLS * 2
  for (const a of await dirs(root)) {
    if (full()) break
    await readOne(join(root, a))
    for (const b of await dirs(join(root, a))) {
      if (full()) break
      await readOne(join(root, a, b))
    }
  }
  if (full()) warn(`Skills folder ${root} has more skills than are read; the rest are left out.`)
  return out
}

/** Bundled and user skills merged (a user skill wins on the same name), at most MAX_SKILLS, the user's kept first. */
export function combineSkills(bundled: Skill[], user: Skill[]): Skill[] {
  const merged = mergeSkills(bundled, user)
  if (merged.length <= MAX_SKILLS) return merged
  const rank = (s: Skill): number => (s.source === 'user' ? 0 : 1)
  return mergeSkills([...merged].sort((a, b) => rank(a) - rank(b) || (a.name < b.name ? -1 : 1)).slice(0, MAX_SKILLS))
}

interface Loaded {
  userDir: string
  skills: Skill[]
}

export class SkillLibrary {
  private cache: Promise<Loaded> | null = null

  constructor(private readonly deps: SkillLibraryDeps) {}

  /** Forget what was read; the next call reads both folders again. */
  reload(): void {
    this.cache = null
  }

  private async read(userDir: string): Promise<Loaded> {
    const warn = (m: string): void => this.deps.warn?.(m)
    const bundled = await loadSkillRoot(this.deps.bundledDir(), 'bundled', warn)
    const user = userDir ? await loadSkillRoot(userDir, 'user', warn) : []
    return { userDir, skills: combineSkills(bundled, user) }
  }

  /** The skills, name order. Read again when the user's folder changed since the last read. */
  async skills(): Promise<Skill[]> {
    const dir = this.deps.userDir().trim()
    let current = this.cache
    if (!current || (await current.then((c) => c.userDir, () => null)) !== dir) {
      const pending = this.read(dir)
      this.cache = pending
      current = pending
      // A failure must not stay cached.
      pending.catch(() => {
        if (this.cache === pending) this.cache = null
      })
    }
    try {
      // The read checked above (or just started), not whatever another caller put in the cache meanwhile.
      return (await current).skills
    } catch (e) {
      this.deps.warn?.(`Skills could not be read: ${errorText(e)}`)
      return []
    }
  }

  /** The system prompt section ('' when there are no skills). */
  async section(): Promise<string> {
    return skillsPromptSection(await this.skills())
  }

  async info(): Promise<ReSkillsInfo> {
    const skills = await this.skills()
    return {
      section: skillsPromptSection(skills),
      count: skills.length,
      bundled: skills.filter((s) => s.source === 'bundled').length,
      user: skills.filter((s) => s.source === 'user').length
    }
  }

  /** The tool's work: a skill's text by name. Looks only at the skills read from the two folders; the name is never a path. */
  async load(name: unknown): Promise<{ text: string; isError: boolean }> {
    const skills = await this.skills()
    const wanted = typeof name === 'string' ? name.trim() : ''
    const skill = SKILL_NAME.test(wanted) ? skills.find((s) => s.name === wanted) : undefined
    if (!skill) return { text: unknownSkillText(name, skills.map((s) => s.name)), isError: true }
    return { text: `Skill ${skill.name}\n\n${skill.body}`, isError: false }
  }
}
