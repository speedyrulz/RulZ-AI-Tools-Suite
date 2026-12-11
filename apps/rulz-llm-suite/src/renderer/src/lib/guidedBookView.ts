// Guided writing S4, desktop: the view rules of Story finished, the Export the book dialog, the four story settings and the
// records export option. Free of React and IPC so the store and the tests share them.
// Design: docs/guided-writing-design.md, sections 12.7 (book), 12.9 (screens), 12.8 (guided pairs).
import {
  GUIDED_BOOK_AUTHOR_MAX,
  GUIDED_BOOK_AUTHOR_MESSAGE,
  GUIDED_BOOK_FORMATS,
  GUIDED_BOOK_LANGUAGE_MESSAGE,
  GUIDED_DEFAULT_LANGUAGE,
  GUIDED_LANGUAGE_TAG,
  GUIDED_QUESTIONS_PER_ROUND,
  guidedAutoQuestions,
  guidedBookAuthor,
  guidedBookLanguage,
  guidedDraftMethod,
  guidedQuestionsPerRound,
  guidedSkipQuestions,
  type GuidedBookFormat,
  type GuidedBookPreview,
  type GuidedBookRequest,
  type GuidedBookShown,
  type GuidedDraftMethod,
  type GuidedSetup,
  type GuidedStory
} from '@shared/guided'
import type { GuidedSceneList } from '@shared/guidedScene'
import type { NovelOutline } from '@shared/novel'
import { locationLabel, sceneLocation } from './guidedSceneView'

// ---------------------------------------------------------------------------------------------
// The author and language fields (12.7)
// ---------------------------------------------------------------------------------------------

/** Common languages, English first; anything else is typed as a tag ("Other…"). */
export const BOOK_LANGUAGES: readonly { tag: string; label: string }[] = [
  { tag: 'en', label: 'English' },
  { tag: 'de', label: 'German' },
  { tag: 'fr', label: 'French' },
  { tag: 'es', label: 'Spanish' },
  { tag: 'it', label: 'Italian' },
  { tag: 'pt', label: 'Portuguese' },
  { tag: 'pt-BR', label: 'Portuguese (Brazil)' },
  { tag: 'nl', label: 'Dutch' },
  { tag: 'sv', label: 'Swedish' },
  { tag: 'pl', label: 'Polish' },
  { tag: 'ru', label: 'Russian' },
  { tag: 'ja', label: 'Japanese' },
  { tag: 'zh-Hans', label: 'Chinese (Simplified)' },
  { tag: 'ko', label: 'Korean' }
]

export const OTHER_LANGUAGE = 'other'

/** The list's value for a tag: the tag itself when it is in the list, else "Other…" (with the tag typed in its box). */
export function languageSelectValue(tag: string): string {
  return BOOK_LANGUAGES.some((l) => l.tag === tag) ? tag : OTHER_LANGUAGE
}

/** The author name as typed: a sentence when it cannot be saved (one line, 200 characters at most; empty is allowed). */
export function authorProblem(text: string): string | null {
  if (/[\r\n]/.test(text) || text.trim().length > GUIDED_BOOK_AUTHOR_MAX) return GUIDED_BOOK_AUTHOR_MESSAGE
  return null
}

/** The language tag as typed. */
export function languageProblem(tag: string): string | null {
  return GUIDED_LANGUAGE_TAG.test(tag) ? null : GUIDED_BOOK_LANGUAGE_MESSAGE
}

/** What the dialog's two fields start from: the story settings, with the story's rev they were read at. */
export interface BookFields {
  author: string
  language: string
  rev: number
}

export function fieldsOf(story: Pick<GuidedStory, 'setup' | 'rev'>): BookFields {
  return { author: guidedBookAuthor(story.setup) ?? '', language: guidedBookLanguage(story.setup), rev: story.rev }
}

// ---------------------------------------------------------------------------------------------
// The book preview (12.3, 12.7)
// ---------------------------------------------------------------------------------------------

export const FORMAT_LABELS: Record<GuidedBookFormat, string> = {
  markdown: 'Markdown (.md)',
  docx: 'Word (.docx)',
  epub: 'EPUB (.epub)',
  text: 'Plain text (.txt)'
}

export const ALL_FORMATS: readonly GuidedBookFormat[] = GUIDED_BOOK_FORMATS

/** What the screen shows when Export is pressed: every scene's approval id and file hash, from the preview on screen. */
export function shownOf(preview: GuidedBookPreview): GuidedBookShown {
  const shown: GuidedBookShown = {}
  for (const c of preview.chapters) for (const s of c.scenes) shown[s.sceneId] = { approvalId: s.approvalId, fileHash: s.fileHash }
  return shown
}

/** Words of each chapter, and of the book. */
export function chapterWords(preview: Pick<GuidedBookPreview, 'chapters'>): { chapterId: string; heading: string; words: number }[] {
  return preview.chapters.map((c) => ({ chapterId: c.chapterId, heading: c.heading, words: c.scenes.reduce((n, s) => n + s.words, 0) }))
}

export interface ChangedAsk {
  /** Scenes whose file changed after approval, but whose approved text can still be read. */
  changed: { sceneId: string; label: string }[]
  /** Scenes whose approved text cannot be read: their file text is used, always. */
  unreadable: { sceneId: string; label: string }[]
  /** "2 scenes were changed in the Editor after approval: Chapter 1, Scene 2; Chapter 4, Scene 1." */
  changedLine: string | null
  /** One sentence per unreadable scene. */
  unreadableLines: string[]
  /** The question is asked (Use the approved text / Use the text in the files): only when a changed scene could still use either. */
  ask: boolean
}

/** The one question Export asks when scenes changed after approval (12.7). */
export function changedAsk(preview: Pick<GuidedBookPreview, 'chapters'>): ChangedAsk {
  const changed: ChangedAsk['changed'] = []
  const unreadable: ChangedAsk['unreadable'] = []
  for (const c of preview.chapters) {
    for (const s of c.scenes) {
      if (s.source === 'changed') changed.push({ sceneId: s.sceneId, label: s.label })
      else if (s.source === 'unreadable') unreadable.push({ sceneId: s.sceneId, label: s.label })
    }
  }
  return {
    changed,
    unreadable,
    changedLine: changed.length > 0 ? `${changed.length === 1 ? '1 scene was' : `${changed.length} scenes were`} changed in the Editor after approval: ${changed.map((s) => s.label).join('; ')}.` : null,
    unreadableLines: unreadable.map((s) => `The approved text of ${s.label} cannot be read; its file text is used.`),
    ask: changed.length > 0
  }
}

/** Why Export is off, or null. `problems` come from main's preview (a scene that is not approved, a damaged approval). */
export function exportBlocked(opts: { preview: GuidedBookPreview | null; formats: readonly GuidedBookFormat[]; folder: string | null; fields: BookFields; working: boolean }): string | null {
  if (!opts.preview) return 'Reading the book.'
  if (opts.preview.problems.length > 0) return opts.preview.problems[0]
  if (opts.formats.length === 0) return 'Choose at least one format.'
  const a = authorProblem(opts.fields.author)
  if (a) return a
  const l = languageProblem(opts.fields.language)
  if (l) return l
  if (!opts.folder) return 'Choose a folder first.'
  if (opts.working) return 'Working.'
  return null
}

/** The request body both book channels take. An empty author name is null; the language tag is sent as typed. */
export function bookRequestOf(folder: string, preview: GuidedBookPreview, fields: BookFields, changed: 'approved' | 'file'): GuidedBookRequest {
  const author = fields.author.trim()
  return { folder, changed, shown: shownOf(preview), author: author === '' ? null : author, language: fields.language, rev: fields.rev }
}

/** The path of a written file for Show in folder: the chosen folder plus the file name, with the folder's own separator. */
export function writtenPath(folder: string, name: string): string {
  const sep = folder.includes('\\') ? '\\' : '/'
  return `${folder.replace(/[\\/]+$/, '')}${sep}${name}`
}

/** The scenes of Story finished that show "Changed since approval" (each with Update continuity and Open in the Editor). */
export function changedScenes(list: Pick<GuidedSceneList, 'scenes'> | null, outline: NovelOutline | null): { sceneId: string; label: string; title: string }[] {
  if (!list || !outline) return []
  const out: { sceneId: string; label: string; title: string }[] = []
  outline.chapters.forEach((c) =>
    c.scenes.forEach((s) => {
      const summary = list.scenes[s.id]
      if (summary && summary.step === 'approved' && summary.changedSinceApproval && !summary.damaged) {
        const loc = sceneLocation(outline, s.id)
        out.push({ sceneId: s.id, label: locationLabel(loc), title: s.title })
      }
    })
  )
  return out
}

// ---------------------------------------------------------------------------------------------
// The four story settings (12.9)
// ---------------------------------------------------------------------------------------------

export interface StorySettings {
  autoQuestions: boolean
  skipQuestions: boolean
  questionsPerRound: number
  draftMethod: GuidedDraftMethod
}

export function settingsOf(setup: GuidedSetup): StorySettings {
  return { autoQuestions: guidedAutoQuestions(setup), skipQuestions: guidedSkipQuestions(setup), questionsPerRound: guidedQuestionsPerRound(setup), draftMethod: guidedDraftMethod(setup) }
}

export const QUESTIONS_PER_ROUND_CHOICES: readonly number[] = Array.from({ length: GUIDED_QUESTIONS_PER_ROUND.max - GUIDED_QUESTIONS_PER_ROUND.min + 1 }, (_, i) => GUIDED_QUESTIONS_PER_ROUND.min + i)

export const DRAFT_METHOD_LABELS: Record<GuidedDraftMethod, string> = { beats: 'Beat by beat', whole: 'In one go' }

export const DEFAULT_LANGUAGE = GUIDED_DEFAULT_LANGUAGE
