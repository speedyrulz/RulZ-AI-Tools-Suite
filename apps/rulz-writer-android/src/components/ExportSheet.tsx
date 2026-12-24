import { useEffect, useState } from 'react'
import { cn, formatNumber } from '../lib/format'
import { chapterHeading, type ManuscriptFormat } from '../lib/manuscript'
import { useManuscriptExport, type Collected } from '../stores/manuscriptExport'
import { useProject } from '../stores/project'
import { Button, Field, Select, Sheet, Spinner } from './ui'

/** How many names a line of the summary lists. (Missing scenes are all named.) */
const NAMED = 8

const names = (list: string[]): string => (list.length > NAMED ? `${list.slice(0, NAMED).join(', ')} and ${list.length - NAMED} more` : list.join(', '))

/** What the owner should know before the text leaves the phone. */
function Summary({ found }: { found: Collected }) {
  const lines: { text: string; tone: string }[] = []
  const add = (list: string[], text: (names: string) => string, tone = 'text-muted'): void => {
    if (list.length) lines.push({ text: text(names(list)), tone })
  }
  if (found.missing.length) lines.push({ text: `These scenes can’t be read and would not be in the file: ${found.missing.join(', ')}.`, tone: 'text-danger' })
  add(found.both, (n) => `Changed on both this phone and your computer: ${n}. The phone’s text is used.`, 'text-warn')
  add(found.unsent, (n) => `Uses text that is not on your computer yet: ${n}.`)
  add(found.copy, (n) => `From the copy on this phone, which may be older than your computer’s: ${n}.`, 'text-warn')
  add(found.gone, (n) => `No longer on your computer, so the text kept on this phone is used: ${n}.`, 'text-warn')
  add(found.journal, (n) => `Your computer has unsaved changes that are not in the file: ${n}.`, 'text-warn')
  add(found.readOnly, (n) => `Read-only or not plain UTF-8 text, so some characters may be wrong: ${n}.`, 'text-warn')
  add(found.unwritten, (n) => `Not written yet, so not in the file: ${n}.`)
  add(found.orphans, (n) => `Files outside the outline are not included: ${n}.`)
  if (found.leftOut) lines.push({ text: `Unsent texts of these scenes that are older or from another project are left out: ${found.leftOut}.`, tone: 'text-muted' })
  return (
    <div className="space-y-2">
      <p className="text-[12.5px] text-faint">{formatNumber(found.words)} words.</p>
      {lines.map((l) => (
        <p key={l.text} className={cn('text-[13.5px] break-words', l.tone)}>
          {l.text}
        </p>
      ))}
    </div>
  )
}

/** Export: the whole story or one chapter, as a Markdown or plain text file for another app. */
export function ExportSheet() {
  const { open, scope, collecting, found, error, sharing, reset, collect, share } = useManuscriptExport()
  const chapters = useProject((s) => s.state?.outline.chapters)
  const [format, setFormat] = useState<ManuscriptFormat>('markdown')
  // Left with the project: nothing collected stays.
  useEffect(() => reset, [reset])
  const missing = !!found?.missing.length
  return (
    <Sheet
      open={open}
      onOpenChange={(o) => !o && reset()}
      title="Export"
      footer={
        <>
          <Button onClick={reset}>Cancel</Button>
          {error ? (
            <Button variant="primary" onClick={() => void collect(scope)}>
              Try again
            </Button>
          ) : (
            <Button variant="primary" disabled={!found || sharing} onClick={() => void share(format, missing)}>
              {missing ? 'Export without them' : 'Share'}
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <Field label="What">
          <Select aria-label="What" value={scope ?? ''} onChange={(e) => void collect(e.target.value || null)}>
            <option value="">Whole story</option>
            {chapters?.map((c, i) => (
              <option key={c.id} value={c.id}>
                {chapterHeading(i + 1, c.title)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Format">
          <Select aria-label="Format" value={format} onChange={(e) => setFormat(e.target.value as ManuscriptFormat)}>
            <option value="markdown">Markdown</option>
            <option value="text">Plain text</option>
          </Select>
        </Field>
        {collecting && (
          <div className="flex items-center gap-2 text-sm text-faint">
            <Spinner /> Collecting the text…
          </div>
        )}
        {error && <p className="text-[13.5px] text-danger">{error}</p>}
        {found && <Summary found={found} />}
      </div>
    </Sheet>
  )
}
