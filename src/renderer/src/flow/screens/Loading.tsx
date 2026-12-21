// What a screen shows while its data loads, or when it could not be read.
import type { Load } from '../workflow'
import { StatusLine } from '../ui/parts'

export function Loading<T>({ load, what, back }: { load: Load<T>; what: string; back?: boolean }): React.JSX.Element {
  return (
    <>
      {back && <p><a href="#/runs">Back to Runs</a></p>}
      {load.state === 'error' ? <StatusLine tone="error">{load.message}</StatusLine> : <StatusLine tone="wait">Reading {what}…</StatusLine>}
    </>
  )
}
