import type { DiffRun } from '../../../lib/guidedSceneView'

/** The runs of a word diff: removed text struck out, new text on green. */
export function DiffText({ runs }: { runs: DiffRun[] }) {
  return runs.map((r, i) =>
    r.kind === 'same' ? (
      <span key={i}>{r.text}</span>
    ) : r.kind === 'del' ? (
      <del key={i} className="bg-danger-bg text-danger-text">
        {r.text}
      </del>
    ) : (
      <ins key={i} className="bg-ok/15 no-underline">
        {r.text}
      </ins>
    )
  )
}
