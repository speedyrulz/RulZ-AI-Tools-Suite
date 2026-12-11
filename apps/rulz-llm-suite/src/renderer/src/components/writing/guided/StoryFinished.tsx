import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { changedScenes, chapterWords } from '../../../lib/guidedBookView'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useGuidedStory } from '../../../stores/guidedStory'
import { useNovel } from '../../../stores/novel'
import { Button } from '../../ui'
import { ExportBookDialog } from './ExportBookDialog'
import { Section } from './SceneParts'

/**
 * Story finished (12.7, 12.9): every planned scene is approved. Shows the book (chapters and words), the scenes changed
 * after approval (Update continuity, Open in the Editor) and Export the book. The preview comes from main (guided:book).
 */
export function StoryFinished() {
  const list = useGuidedScene((s) => s.list)
  const outline = useNovel((s) => s.state?.outline ?? null)
  const story = useGuided((s) => s.story)
  const preview = useGuidedStory((s) => s.preview)
  const loading = useGuidedStory((s) => s.loading)
  const loadError = useGuidedStory((s) => s.loadError)
  const [dialog, setDialog] = useState(false)
  const [rowNote, setRowNote] = useState<Record<string, string>>({})
  const [working, setWorking] = useState<string | null>(null)
  // The scene list changed (an approve, a continuity update, a change from the phone): the book is read again.
  const stamp = list ? JSON.stringify(Object.entries(list.scenes).map(([id, s]) => [id, s.step, s.rev, s.changedSinceApproval ?? false])) : ''
  useEffect(() => {
    const st = useGuidedStory.getState()
    st.setOpen(true)
    return () => st.setOpen(false)
  }, [])
  useEffect(() => {
    void useGuidedStory.getState().loadPreview()
  }, [stamp])
  // The story's author and language changed on another screen: untouched fields follow it.
  useEffect(() => {
    useGuidedStory.getState().followStory(story)
  }, [story])
  const changed = changedScenes(list, outline)
  const chapters = preview ? chapterWords(preview) : []
  const update = async (sceneId: string): Promise<void> => {
    setWorking(sceneId)
    const banner = await useGuidedScene.getState().updateSceneContinuity(sceneId)
    setWorking(null)
    if (banner) setRowNote((n) => ({ ...n, [sceneId]: banner.text }))
    else {
      setRowNote((n) => Object.fromEntries(Object.entries(n).filter(([k]) => k !== sceneId)))
      toast.message('Continuity is updating for that scene.')
    }
  }
  return (
    <>
      <Section title="The story is finished" hint={preview ? `${preview.words.toLocaleString('en-US')} words, ${preview.chapters.length} ${preview.chapters.length === 1 ? 'chapter' : 'chapters'}.` : 'Every planned scene is approved.'}>
        {loading && !preview && <p className="text-[13px] text-muted">Reading the book.</p>}
        {loadError && (
          <div role="alert" className="space-y-2 text-[13px] text-danger-text">
            <p>{loadError}</p>
            <Button size="sm" onClick={() => void useGuidedStory.getState().loadPreview()}>
              Try again
            </Button>
          </div>
        )}
        {preview && preview.problems.length > 0 && (
          <ul className="space-y-1 text-[13px] text-warn-text">
            {preview.problems.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ul>
        )}
        {chapters.length > 0 && (
          <ul className="space-y-1 text-[13px]" aria-label="Chapters">
            {chapters.map((c) => (
              <li key={c.chapterId} className="flex justify-between gap-2">
                <span className="min-w-0 break-words">{c.heading}</span>
                <span className="shrink-0 text-faint tabular-nums">{c.words.toLocaleString('en-US')} words</span>
              </li>
            ))}
          </ul>
        )}
        {changed.length > 0 && (
          <div className="space-y-2" aria-label="Changed since approval">
            <h3 className="text-[13px] font-semibold">Changed since approval</h3>
            {changed.map((c) => (
              <div key={c.sceneId} className="space-y-1 rounded-lg border border-border p-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="min-w-0 flex-1 text-[13px] break-words">
                    {c.label}: {c.title}
                  </span>
                  <Button size="sm" variant="primary" disabled={working !== null} onClick={() => void update(c.sceneId)}>
                    Update continuity
                  </Button>
                  <Button size="sm" onClick={() => void useGuided.getState().openInEditor(c.sceneId)}>
                    Open in the Editor
                  </Button>
                </div>
                {rowNote[c.sceneId] && <p className="text-xs text-warn-text">{rowNote[c.sceneId]}</p>}
              </div>
            ))}
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          <Button
            variant="primary"
            disabled={!preview || preview.problems.length > 0}
            onClick={() => {
              useGuidedStory.getState().startDialog()
              setDialog(true)
            }}
          >
            Export the book
          </Button>
          <Button onClick={() => useGuided.getState().openChapters()}>Open the Chapter guide</Button>
        </div>
      </Section>
      <ExportBookDialog open={dialog} onClose={() => setDialog(false)} />
    </>
  )
}
