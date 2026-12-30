import { Grid2x2Plus, Wand2 } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { splitFile } from '../../lib/format'
import { findVariant, slotLabel } from '../../lib/create'
import { useCatalog } from '../../stores/catalog'
import { useTests } from '../../stores/tests'
import { Button, Card } from '../ui'

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[110px_1fr] gap-3 py-1 text-[13px]">
      <dt className="text-faint">{label}</dt>
      <dd className="min-w-0 break-words text-body">{children}</dd>
    </div>
  )
}

/** Says that the next test takes over the pictures of an old one, and how to end that. */
export function ExtendNote() {
  const extending = useTests((s) => s.extending)
  const stop = useTests((s) => s.stopExtending)
  if (!extending) return null
  return (
    <div role="status" className="mb-3 flex items-start gap-2 rounded-lg border border-border bg-panel-2 p-3 text-[13px] text-body">
      <Grid2x2Plus size={14} className="mt-0.5 shrink-0 text-muted" aria-hidden />
      <div className="min-w-0 flex-1 space-y-1 break-words">
        <p className="font-medium">Extending &quot;{extending.name}&quot;</p>
        <p className="text-xs text-muted">
          The next test reuses its finished pictures and renders what is missing. Add a seed, a prompt or a column below, or run it as it is to fill gaps. The old test stays as it is.
        </p>
      </div>
      <Button size="sm" variant="ghost" onClick={stop}>
        Stop extending
      </Button>
    </div>
  )
}

/** The settings every picture of the test starts from, in short. */
export function BasePanel() {
  const base = useTests((s) => s.base)
  const source = useTests((s) => s.baseSource)
  const take = useTests((s) => s.takeFromCreate)
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === base?.recipeId))
  const prompt = typeof base?.values.prompt === 'string' ? base.values.prompt : ''
  const requested = useTests((s) => s.formRequest)
  const shown = useTests((s) => s.formShown)
  const top = useRef<HTMLDivElement>(null)

  // Set up again: the form starts here, and the button that asked for it is far down the page.
  useEffect(() => {
    if (!requested) return
    top.current?.scrollIntoView?.({ block: 'start', behavior: 'smooth' })
    top.current?.focus?.({ preventScroll: true })
    shown()
  }, [requested, shown])

  return (
    <div ref={top} tabIndex={-1} className="rounded-lg focus-visible:outline-2 focus-visible:outline-accent">
      <Card
        title="Base settings"
        description="Every picture of the test starts from these. Each column and row changes something."
        actions={
          <Button size="sm" onClick={() => take()}>
            <Wand2 size={14} />
            Take settings from Create
          </Button>
        }
      >
        <ExtendNote />
        {!base ? (
          <p className="text-[13px] text-muted">
            No settings yet. Set up a picture on the Create page and press Take settings from Create, or open a picture in the Gallery and press Test these
            settings.
          </p>
        ) : (
          <>
            <dl className="divide-y divide-border">
              <Row label="Recipe">
                {recipe ? `${recipe.label} (${findVariant(recipe, base.variantId).label})` : <span className="text-warn-text">{base.recipeId} is not installed</span>}
              </Row>
              <Row label="Models">
                <ul className="space-y-0.5">
                  {Object.entries(base.models).map(([slot, file]) => (
                    <li key={slot} title={file}>
                      <span className="text-faint">{slotLabel(recipe, slot)}: </span>
                      {splitFile(file).name}
                    </li>
                  ))}
                </ul>
              </Row>
              <Row label="LoRAs">
                {base.loras.length === 0 ? (
                  <span className="text-faint">None</span>
                ) : (
                  <ul className="space-y-0.5">
                    {base.loras.map((l, i) => (
                      <li key={`${l.file}-${i}`} title={l.file}>
                        {splitFile(l.file).name} <span className="text-faint tabular-nums">at {l.strength}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </Row>
              <Row label="Prompt">{prompt ? (prompt.length > 160 ? `${prompt.slice(0, 160)}...` : prompt) : <span className="text-faint">Empty</span>}</Row>
              <Row label="Seed">
                <span className="font-mono tabular-nums">{String(base.values.seed ?? '-')}</span>
              </Row>
            </dl>
            {source && <p className="mt-2 text-xs text-faint">Taken from {source}.</p>}
          </>
        )}
      </Card>
    </div>
  )
}
