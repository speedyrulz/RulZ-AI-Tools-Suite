// The judge's answer: braces inside the reason, and plain-text verdicts whose sentence has an "a" in it.
import { describe, expect, it } from 'vitest'
import { parseJudgeAnswer } from '../src/shared/judge'

describe('parseJudgeAnswer', () => {
  it('reads a JSON verdict whose reason has braces in it', () => {
    expect(parseJudgeAnswer('{"reason": "Response 2 returns {} for empty input.", "winner": "2"}')).toEqual({ pick: '2', reason: 'Response 2 returns {} for empty input.' })
  })

  it('takes the winner field, not the word "winner" in a reason with braces', () => {
    expect(parseJudgeAnswer('{"reason": "The winner is a function that handles {x: 1}.", "winner": "2"}')?.pick).toBe('2')
  })

  it('does not read the article "a" as the first response', () => {
    expect(parseJudgeAnswer('Both do it well, so the winner is a tie.')?.pick).toBe('tie')
    expect(parseJudgeAnswer('The winner is a close call between the two.')).toBeNull()
    expect(parseJudgeAnswer('The winner is a')?.pick).toBe('1')
    expect(parseJudgeAnswer('Winner: A because it is shorter.')?.pick).toBe('1')
    expect(parseJudgeAnswer('The winner is a by-product of luck.')).toBeNull()
  })

  it('reads a lower-case "a" as the first response before a word no article stands before', () => {
    expect(parseJudgeAnswer('The winner is a because it is shorter.')?.pick).toBe('1')
    expect(parseJudgeAnswer('The winner is a over b.')?.pick).toBe('1')
    expect(parseJudgeAnswer('The winner is b because it is shorter.')?.pick).toBe('2')
  })

  it('takes the winner field of JSON that does not parse', () => {
    expect(parseJudgeAnswer('{"reason": "The winner is 1 on style, but it prints "{x}" twice.", "winner": "2"}')?.pick).toBe('2')
  })

  it('reads the last object with a winner, also with other objects around and inside it', () => {
    expect(parseJudgeAnswer('Draft: {"winner": "1"}. Code: if (x) { y() }\n{"scores": {"a": 1}, "winner": "2", "reason": "ok"} {}')).toEqual({ pick: '2', reason: 'ok' })
  })
})
