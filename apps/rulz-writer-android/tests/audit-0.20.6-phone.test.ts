import { expect, it } from 'vitest'
import { stripMarkdown } from '../src/lib/speech'
import { addWords, EMPTY_GOALS, setGoal, streak, type GoalData } from '../src/lib/goals'

it('removes italics markers next to curly quotes, dashes and an ellipsis', () => {
  expect(stripMarkdown('"_Run_," she said.')).toBe('"Run," she said.')
  expect([stripMarkdown('“_Run_,” she said.'), stripMarkdown('He said—_no_—and left.'), stripMarkdown('“_Hey_”'), stripMarkdown('_Wait_…')]).toEqual(['“Run,” she said.', 'He said—no—and left.', '“Hey”', 'Wait…'])
  expect(stripMarkdown('snake_case')).toBe('snake_case')
})

it('a run of 75 days shows 75', () => {
  const day = (i: number): number => new Date(2026, 0, 1 + i, 12).getTime()
  let d: GoalData = setGoal(EMPTY_GOALS, 250, day(0))
  for (let i = 0; i < 75; i++) {
    d = addWords(d, 300, day(i))
  }
  expect(streak(d, day(74))).toBe(75)
  // The next morning, before writing.
  expect(streak(d, day(75))).toBe(75)
})
