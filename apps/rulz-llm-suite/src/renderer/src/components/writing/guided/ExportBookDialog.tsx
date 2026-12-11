import { FolderOpen } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { GuidedBookFormat } from '@shared/guided'
import { invoke } from '../../../lib/api'
import { ALL_FORMATS, BOOK_LANGUAGES, FORMAT_LABELS, OTHER_LANGUAGE, authorProblem, changedAsk, exportBlocked, languageProblem, languageSelectValue, writtenPath } from '../../../lib/guidedBookView'
import { useGuidedStory } from '../../../stores/guidedStory'
import { Button, Dialog, Field, Input, Select } from '../../ui'

/**
 * Export the book (12.7): author and language (saved with the story), the formats, a folder on this computer and, when scenes
 * changed after approval, which text to use. What is typed stays through a stale answer; the preview in the answer replaces the one shown.
 */
export function ExportBookDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const preview = useGuidedStory((s) => s.preview)
  const fields = useGuidedStory((s) => s.fields)
  const theirs = useGuidedStory((s) => s.theirs)
  const exporting = useGuidedStory((s) => s.exporting)
  const copying = useGuidedStory((s) => s.copying)
  const notice = useGuidedStory((s) => s.notice)
  const written = useGuidedStory((s) => s.written)
  const store = useGuidedStory.getState()
  const [formats, setFormats] = useState<GuidedBookFormat[]>(['markdown'])
  const [folder, setFolder] = useState<string | null>(null)
  const [changed, setChanged] = useState<'approved' | 'file'>('approved')
  useEffect(() => {
    if (open) store.startDialog()
  }, [open, store])
  if (!fields) return null
  const ask = preview ? changedAsk(preview) : null
  const language = fields.language
  const selectValue = languageSelectValue(language)
  const aProblem = authorProblem(fields.author)
  const lProblem = languageProblem(language)
  const blocked = exportBlocked({ preview, formats, folder, fields, working: exporting || copying })
  // Copy as Markdown needs no folder and no format.
  const copyBlocked = exportBlocked({ preview, formats: ['markdown'], folder: 'copy', fields, working: exporting || copying })
  const toggle =(f: GuidedBookFormat): void => setFormats((cur) => (cur.includes(f) ? cur.filter((x) => x !== f) : [...cur, f]))
  const pick = async (): Promise<void> => {
    const dir = await invoke('dialog:pickFolder', { title: 'Folder for the book' })
    if (dir) setFolder(dir)
  }
  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()} title="Export the book" description={preview ? `${preview.words.toLocaleString('en-US')} words in ${preview.chapters.length} chapters.` : undefined}>
      <div className="space-y-3 p-5">
        <Field label="Author" hint="Written into the book. Leave empty for none.">
          <Input aria-label="Author" value={fields.author} aria-invalid={aProblem ? true : undefined} onChange={(e) => store.setFields({ author: e.target.value })} />
        </Field>
        {aProblem && <p className="text-xs text-danger-text">{aProblem}</p>}
        <Field label="Language">
          <div className="flex gap-2">
            <Select aria-label="Language" value={selectValue} onChange={(e) => store.setFields({ language: e.target.value === OTHER_LANGUAGE ? '' : e.target.value })}>
              {BOOK_LANGUAGES.map((l) => (
                <option key={l.tag} value={l.tag}>
                  {l.label}
                </option>
              ))}
              <option value={OTHER_LANGUAGE}>Other…</option>
            </Select>
            {selectValue === OTHER_LANGUAGE && <Input aria-label="Language tag" className="w-32" placeholder="pt-BR" value={language} onChange={(e) => store.setFields({ language: e.target.value })} />}
          </div>
        </Field>
        {lProblem && selectValue === OTHER_LANGUAGE && <p className="text-xs text-danger-text">{lProblem}</p>}
        {theirs && (
          <div role="status" className="flex flex-wrap items-center gap-2 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
            <span>
              The story now says author {theirs.author || '(none)'} and language {theirs.language}. What you typed was kept.
            </span>
            <Button size="sm" variant="ghost" onClick={() => store.useTheirs()}>
              Use these
            </Button>
          </div>
        )}
        <fieldset className="space-y-1">
          <legend className="text-[13px] font-medium">Formats</legend>
          {ALL_FORMATS.map((f) => (
            <label key={f} className="flex items-center gap-2 text-[13px]">
              <input type="checkbox" checked={formats.includes(f)} onChange={() => toggle(f)} /> {FORMAT_LABELS[f]}
            </label>
          ))}
        </fieldset>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" onClick={() => void pick()}>
            <FolderOpen size={14} aria-hidden /> {folder ? 'Change folder' : 'Choose folder'}
          </Button>
          {folder && <span className="min-w-0 text-xs break-all text-muted">{folder}</span>}
        </div>
        {ask?.ask && (
          <fieldset className="space-y-1 rounded-lg border border-border p-3">
            <legend className="px-1 text-[13px] font-medium">Changed since approval</legend>
            <p className="text-xs text-muted">{ask.changedLine}</p>
            <label className="flex items-center gap-2 text-[13px]">
              <input type="radio" name="changed" checked={changed === 'approved'} onChange={() => setChanged('approved')} /> Use the approved text
            </label>
            <label className="flex items-center gap-2 text-[13px]">
              <input type="radio" name="changed" checked={changed === 'file'} onChange={() => setChanged('file')} /> Use the text in the files
            </label>
          </fieldset>
        )}
        {ask?.unreadableLines.map((l, i) => (
          <p key={i} className="text-xs text-warn-text">
            {l}
          </p>
        ))}
        {notice && (
          <p role="alert" className={notice.tone === 'danger' ? 'text-[13px] text-danger-text' : 'text-[13px] text-warn-text'}>
            {notice.text}
          </p>
        )}
        {written && (
          <div role="status" className="space-y-1 rounded-lg border border-ok/30 bg-ok/10 px-3 py-2 text-[13px]">
            <p>Wrote {written.files.length === 1 ? '1 file' : `${written.files.length} files`}: {written.files.join(', ')}</p>
            {written.warnings.map((w, i) => (
              <p key={i} className="text-xs text-warn-text">
                {w}
              </p>
            ))}
            <Button size="sm" onClick={() => void invoke('shell:showItem', writtenPath(written.folder, written.files[0] ?? ''))}>
              Show in folder
            </Button>
          </div>
        )}
      </div>
      <div className="flex flex-wrap justify-end gap-2 border-t border-border px-5 py-3">
        <Button variant="ghost" onClick={onClose}>
          Close
        </Button>
        <Button disabled={!!copyBlocked} title={copyBlocked ?? undefined} onClick={() => void store.copyMarkdown(changed)}>
          {copying ? 'Copying…' : 'Copy as Markdown'}
        </Button>
        <Button variant="primary" disabled={!!blocked} title={blocked ?? undefined} onClick={() => folder && void store.exportBook({ formats, changed, to: folder })}>
          {exporting ? 'Exporting…' : 'Export'}
        </Button>
      </div>
    </Dialog>
  )
}
