// Practice grading passes the answer to the program as it is: "$" has no special meaning in it.
import { describe, expect, it } from 'vitest'
import { checkAnswer, type KitTask } from '../src/main/re/practice'
import { reFirstMessage } from '../src/shared/re'

const task = (want: string): KitTask => ({
  id: 't', family: 'f', tier: 'T1', binary: 'a.exe', prompt: '', answer: want,
  // Node stands in for the task's program: it accepts exactly the wanted key.
  check: { type: 'run', args: ['-e', `process.stdout.write(process.argv[1] === ${JSON.stringify(want)} ? 'OK' : 'BAD')`, '{answer}'], expect_stdout: 'OK', expect_code: 0 }
})

it('puts a path with dollar signs into the first message as it is', () => {
  const target = 'C:\\a$$b\\x$&.exe'
  expect(reFirstMessage('Open {target} now', target)).toBe(`Open ${target} now`)
})

describe('grading an answer with dollar signs', () => {
  it.each(['plain', 'pa$$word', 'K3$&x', "a$'b"])('accepts the right answer %s', async (answer) => {
    expect(await checkAnswer(task(answer), answer, process.execPath)).toBe(true)
  })
})
