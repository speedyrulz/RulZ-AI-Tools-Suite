import { ImageIcon } from 'lucide-react'
import { useEffect } from 'react'
import { EditBar } from '../components/edit/EditBar'
import {
  EditLoraStack,
  EditModelPicker,
  EditMoreSettings,
  EditPromptFields,
  EditSeedBatchGpu
} from '../components/edit/EditPanels'
import { EditPreview } from '../components/edit/EditPreview'
import { MaskPainter } from '../components/edit/MaskPainter'
import { SourceCard, TabSettings } from '../components/edit/TabSettings'
import { Segmented, EmptyState } from '../components/ui'
import { TAB_LABELS, visibleTabs } from '../lib/edit'
import { api } from '../lib/api'
import { useCatalog } from '../stores/catalog'
import { useEdit } from '../stores/edit'

function SourceView() {
  const tab = useEdit((s) => s.tab)
  const source = useEdit((s) => s.source)
  if (!source) {
    return (
      <EmptyState icon={<ImageIcon size={28} />} title="No picture to edit">
        Press Open a picture, or open a picture in the Gallery and press Edit.
      </EmptyState>
    )
  }
  if (tab === 'inpaint') return <MaskPainter />
  return (
    <div className="flex max-h-[44vh] items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
      <img src={api().inputs.mediaUrl(source.ref)} alt="The picture to change" className="max-h-[44vh] w-full object-contain" />
    </div>
  )
}

export function EditPage() {
  const tab = useEdit((s) => s.tab)
  const setTab = useEdit((s) => s.setTab)
  const ensureRecipe = useEdit((s) => s.ensureRecipe)
  const start = useEdit((s) => s.start)
  const recipes = useCatalog((s) => s.recipes)
  const loaded = useCatalog((s) => s.loaded)
  const recipeId = useEdit((s) => s.recipeId)
  const submitting = useEdit((s) => s.submitting)

  // The recipe of the tab, once the catalog is there.
  useEffect(() => {
    ensureRecipe()
  }, [ensureRecipe, recipes])

  // Ctrl+Enter anywhere on the page, also inside the prompt box.
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.ctrlKey && e.key === 'Enter') {
        if (e.repeat) return
        e.preventDefault()
        void start()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [start])

  const tabs = visibleTabs(recipes)

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-3 border-b border-border px-4 py-3">
        <fieldset disabled={submitting} className="m-0 border-0 p-0">
          <Segmented
            label="What to do"
            value={tab}
            options={tabs.map((t) => ({ value: t, label: TAB_LABELS[t] }))}
            onChange={setTab}
          />
        </fieldset>
      </div>
      <div className="flex min-h-0 flex-1">
        <div className="flex w-[440px] shrink-0 flex-col border-r border-border">
          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
            {loaded ? (
              <>
                <fieldset disabled={submitting} className="m-0 min-w-0 space-y-4 border-0 p-0">
                  <SourceCard />
                  <TabSettings />
                  <EditModelPicker />
                </fieldset>
                {recipeId && (
                  <>
                    <EditPromptFields />
                    <EditLoraStack />
                    <EditMoreSettings />
                    <EditSeedBatchGpu />
                  </>
                )}
              </>
            ) : (
              <p className="text-[13px] text-muted">Loading recipes and models</p>
            )}
          </div>
          <EditBar />
        </div>
        <div className="min-w-0 flex-1 space-y-5 overflow-y-auto p-6">
          <SourceView />
          <EditPreview />
        </div>
      </div>
    </div>
  )
}
