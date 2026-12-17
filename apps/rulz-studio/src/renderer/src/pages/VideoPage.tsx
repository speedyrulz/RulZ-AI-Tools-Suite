import { useEffect } from 'react'
import {
  AdvancedCard,
  ClipCard,
  LengthSizeCard,
  ModeSwitch,
  NeedsNote,
  PromptCard,
  ReferenceCard,
  SeedCardGpu,
  VideoBar,
  VideoLoraStack,
  VideoPreview
} from '../components/video/VideoPanels'
import { useCatalog } from '../stores/catalog'
import { useVideo } from '../stores/video'
import { videoRecipes } from '../lib/video'
import { EmptyState } from '../components/ui'
import { Clapperboard } from 'lucide-react'

export function VideoPage() {
  const recipes = useCatalog((s) => s.recipes)
  const loaded = useCatalog((s) => s.loaded)
  const submitting = useVideo((s) => s.submitting)
  const note = useVideo((s) => s.note)
  const generate = useVideo((s) => s.generate)
  const runCheck = useVideo((s) => s.runCheck)
  const have = videoRecipes(recipes).length > 0

  useEffect(() => {
    if (have) void runCheck()
  }, [have, runCheck])

  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.ctrlKey && e.key === 'Enter') {
        if (e.repeat) return
        e.preventDefault()
        void generate()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [generate])

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-3 border-b border-border px-4 py-3">
        <fieldset disabled={submitting} className="m-0 border-0 p-0">
          <ModeSwitch />
        </fieldset>
      </div>
      <div className="flex min-h-0 flex-1">
        <div className="flex w-[440px] shrink-0 flex-col border-r border-border">
          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
            {!loaded ? (
              <p className="text-[13px] text-muted">Loading recipes and models</p>
            ) : !have ? (
              <EmptyState icon={<Clapperboard size={28} />} title="No video recipe installed">
                The MiniMax H3 video recipes are not in this install.
              </EmptyState>
            ) : (
              <fieldset disabled={submitting} className="m-0 min-w-0 space-y-4 border-0 p-0">
                <NeedsNote />
                {note && <p className="text-xs text-warn-text">{note}</p>}
                <ReferenceCard />
                <ClipCard />
                <PromptCard />
                <LengthSizeCard />
                <VideoLoraStack />
                <SeedCardGpu />
                <AdvancedCard />
              </fieldset>
            )}
          </div>
          <VideoBar />
        </div>
        <div className="min-w-0 flex-1 space-y-5 overflow-y-auto p-6">
          <VideoPreview />
        </div>
      </div>
    </div>
  )
}
