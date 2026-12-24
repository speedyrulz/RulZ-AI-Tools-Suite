import type { NovelChapter, NovelOutline, NovelScene, SceneStatus } from '@shared/novel'

// Finding scenes in a long outline: by text and status, on the outline the phone already has, so it works offline.

export interface FilteredChapter {
  chapter: NovelChapter
  /** Its place in the whole book, from 1: a filtered list keeps the numbers. */
  number: number
  scenes: NovelScene[]
}

export interface FilteredOutline {
  chapters: FilteredChapter[]
  shown: number
  total: number
  filtering: boolean
}

/** Without case, accents and curly quotes: what is typed on a phone rarely has the same ones. */
const plain = (text: string): string =>
  text
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"')
    .toLowerCase()

// Made once per scene: a long book's beats are a lot of text to go through at every key.
const sceneTexts = new WeakMap<NovelScene, string>()
function textOf(scene: NovelScene): string {
  let text = sceneTexts.get(scene)
  if (text === undefined) sceneTexts.set(scene, (text = plain(`${scene.title}\n${scene.beats}\n${scene.summary}`)))
  return text
}

/** A match in a chapter's title shows all its scenes. */
export function filterOutline(outline: NovelOutline, query: string, status: SceneStatus | ''): FilteredOutline {
  const wanted = plain(query.trim())
  const filtering = wanted !== '' || status !== ''
  let shown = 0
  let total = 0
  const chapters: FilteredChapter[] = []
  outline.chapters.forEach((chapter, i) => {
    total += chapter.scenes.length
    const whole = !wanted || plain(chapter.title).includes(wanted)
    const scenes = filtering ? chapter.scenes.filter((s) => (!status || s.status === status) && (whole || textOf(s).includes(wanted))) : chapter.scenes
    shown += scenes.length
    if (!filtering || scenes.length) chapters.push({ chapter, number: i + 1, scenes })
  })
  return { chapters, shown, total, filtering }
}
