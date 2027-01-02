import { FileText, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { sourceLabel, type RagSource } from '@shared/rag'

/** The document chunks a reply was given (0.80.0), under the reply. */
export function RagSources({ sources }: { sources: RagSource[] }) {
  const [open, setOpen] = useState(false)
  const files = [...new Set(sources.map((s) => `${s.folder}/${s.file}`))]
  return (
    <div className="mt-1.5 text-xs text-muted">
      <button className="flex items-center gap-1.5 hover:text-text" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <FileText size={12} />
        From your documents: {files.slice(0, 3).map((f) => f.split('/').pop()).join(', ')}
        {files.length > 3 ? ` and ${files.length - 3} more` : ''}
      </button>
      {open && (
        <ul className="mt-1 space-y-0.5 pl-5">
          {sources.map((s, i) => (
            <li key={i} className="flex gap-2">
              <span className="w-10 shrink-0 text-right font-mono text-faint">{s.score.toFixed(2)}</span>
              <span className="break-all">
                {s.folder}/{sourceLabel(s)}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/** Why the documents were not searched for a reply, under the reply. */
export function RagNote({ text }: { text: string }) {
  return (
    <div className="mt-1.5 flex items-start gap-1.5 text-xs text-warn-text">
      <TriangleAlert size={12} className="mt-0.5 shrink-0" aria-hidden />
      <span className="min-w-0">{text}</span>
    </div>
  )
}
