import type { NovelChapter } from '@shared/novel'
import type { ReadingSection } from './speechRules'

// Listening to a chapter (docs/PLAN-ten-features.md, F7): what the reading session is given, and what is said about the
// scenes it leaves out. Pure; stores/chapterListen.ts gets the texts.

const PREFIX = 'chapter:'

export const chapterKey = (chapterId: string): string => PREFIX + chapterId
/** The chapter a reading's key names; null for another kind of reading. */
export const chapterOfKey = (key: string | null): string | null => (key?.startsWith(PREFIX) ? key.slice(PREFIX.length) : null)

/** A chapter's scenes in order, each title first. `load` is asked for a text only when the reading gets near it. */
export function chapterSections(chapter: NovelChapter, load: (sceneId: string) => Promise<string>): ReadingSection[] {
  return chapter.scenes.map((scene) => ({ id: scene.id, title: scene.title, label: scene.title, kind: 'chapter', text: () => load(scene.id) }))
}

/**
 * The scenes to name as skipped, each name once. `skipped`: the labels the reading left out. `planned`: the labels of
 * those among them that were only planned, which are no failure (one of each is taken away, so that a scene with the
 * same title that could not be read is still named).
 */
export function unreadableNames(skipped: string[], planned: string[]): string[] {
  const left = [...skipped]
  for (const name of planned) {
    const at = left.indexOf(name)
    if (at >= 0) left.splice(at, 1)
  }
  return [...new Set(left)]
}

export const skippedLine = (names: string[]): string => `Skipped, the text can’t be read: ${names.join(', ')}.`

export const NOTHING_TO_READ = 'There is no text to read in this chapter yet.'
