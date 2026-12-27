import { useEffect } from 'react'
import { GenerateBar } from '../components/create/GenerateBar'
import { LookDialogs } from '../components/create/LookDialogs'
import { LooksBar } from '../components/create/LooksBar'
import { LoraStack } from '../components/create/LoraStack'
import { ModelPicker } from '../components/create/ModelPicker'
import { MoreSettings } from '../components/create/MoreSettings'
import { PreviewPane } from '../components/create/PreviewPane'
import { PromptFields } from '../components/create/PromptFields'
import { SeedBatchGpu } from '../components/create/SeedBatchGpu'
import { SizeFields } from '../components/create/SizeFields'
import { WildcardListsDialog } from '../components/create/WildcardListsDialog'
import { onCtrlEnter } from '../lib/pageKeys'
import { useCreate } from '../stores/create'

export function CreatePage() {
  const ready = useCreate((s) => s.ready)
  const generate = useCreate((s) => s.generate)

  useEffect(() => onCtrlEnter(() => void generate()), [generate])

  return (
    <div className="flex h-full min-h-0">
      <div className="flex w-[440px] shrink-0 flex-col border-r border-border">
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
          {ready ? (
            <>
              <LooksBar />
              <ModelPicker />
              <PromptFields />
              <LoraStack />
              <SizeFields />
              <MoreSettings />
              <SeedBatchGpu />
            </>
          ) : (
            <p className="text-[13px] text-muted">Loading recipes and models</p>
          )}
        </div>
        <GenerateBar />
      </div>
      <div className="min-w-0 flex-1 overflow-y-auto">
        <PreviewPane />
      </div>
      <LookDialogs />
      <WildcardListsDialog />
    </div>
  )
}
