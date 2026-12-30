import type { DiffPart } from '../lib/wordDiff'

/** The parts of a word diff: what was taken out in red, what was added in green. */
export function DiffText({ parts }: { parts: DiffPart[] }) {
  return parts.map((p, i) =>
    p.kind === 'same' ? (
      <span key={i}>{p.text}</span>
    ) : p.kind === 'add' ? (
      <ins key={i} className="rounded bg-ok/15 text-ok-text no-underline">
        {p.text}
      </ins>
    ) : (
      <del key={i} className="rounded bg-danger/10 text-danger-text">
        {p.text}
      </del>
    )
  )
}
