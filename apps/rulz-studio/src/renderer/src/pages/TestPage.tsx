import { useEffect } from 'react'
import { BasePanel } from '../components/test/BasePanel'
import { LikenessCard } from '../components/test/LikenessCard'
import { ModePanel } from '../components/test/ModePanel'
import { PromptsSeeds } from '../components/test/PromptsSeeds'
import { RunPanel } from '../components/test/RunPanel'
import { TestList } from '../components/test/TestList'
import { PageTitle } from '../components/ui'
import { useCatalog } from '../stores/catalog'
import { useCreate } from '../stores/create'
import { useTests } from '../stores/tests'

export function TestPage() {
  const base = useTests((s) => s.base)
  const takeFromCreate = useTests((s) => s.takeFromCreate)
  const ready = useCreate((s) => s.ready)
  const catalogLoaded = useCatalog((s) => s.loaded)
  const ensureFolder = useCatalog((s) => s.ensureFolder)

  // The first visit starts from what the Create page has.
  useEffect(() => {
    if (!base && ready && catalogLoaded) takeFromCreate(true)
  }, [base, ready, catalogLoaded, takeFromCreate])
  useEffect(() => {
    void ensureFolder('loras')
  }, [ensureFolder])

  return (
    <div className="mx-auto max-w-5xl space-y-5 p-6">
      <PageTitle title="Test">Compare LoRA strengths, saved steps of a training run, or any settings, side by side in one labelled picture.</PageTitle>
      <BasePanel />
      <ModePanel />
      <PromptsSeeds />
      <LikenessCard />
      <RunPanel />
      <TestList />
    </div>
  )
}
