// Extending a LoRA test: a new test that takes over the finished pictures of an old one. Window only. It stands apart
// because RulZ Render for Android keeps an exact copy of types.ts.
import type { TestSpec, TestStatus } from './types'

/** Why a picture of the new test is rendered; the page reads it after the count ("5 new in this test"). */
export const RENDER_REASONS = {
  added: 'new in this test',
  lost: 'failed or cancelled before',
  gone: 'not in the Gallery any more',
  newerLora: 'with a LoRA file that is newer than the old picture',
  changed: 'that would come out differently now, because the recipe or the trigger words changed'
} as const
export type RenderReason = keyof typeof RENDER_REASONS

export interface ExtendPreview {
  /** All pictures of the new test: reused + render. */
  cells: number
  cols: string[]
  rows: string[]
  reused: number
  render: number
  /** Why the ones to render are not reused; the counts add up to `render`. */
  why: { reason: string; count: number }[]
  /** Reused pictures with a LoRA file whose date is not known, so a file replaced since would go unnoticed. */
  unknownDates: number
}

export interface ExtendTestsApi {
  /** What extend() would reuse and render, without queueing anything. */
  previewExtend(testId: string, spec: TestSpec): Promise<ExtendPreview>
  /** Makes a new test of `spec` whose cells name the finished pictures of `testId` where they are the same; only the
   *  rest is queued. The old test stays as it is. Refused in plain words when it would render more than
   *  `expectRender`, the number the page showed. With a person, the whole new test is scored. */
  extend(testId: string, spec: TestSpec, expectRender: number, scorePersonId?: string): Promise<TestStatus>
}

/** RenderReason counts as the page shows them, in a fixed order. */
export function reasonCounts(reasons: RenderReason[]): ExtendPreview['why'] {
  return (Object.keys(RENDER_REASONS) as RenderReason[]).flatMap((r) => {
    const count = reasons.filter((x) => x === r).length
    return count > 0 ? [{ reason: RENDER_REASONS[r], count }] : []
  })
}
