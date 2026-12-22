// A chat saved as Markdown keeps the blank lines inside code blocks as they were written.
import { expect, it, vi } from 'vitest'
import type { Conversation } from '../src/shared/types'

vi.mock('electron', () => ({ shell: { trashItem: () => Promise.reject(new Error('no shell')) } }))
const { chatToMarkdown } = await import('../src/main/chat/export')

it('does not change the code in a reply', () => {
  const code = '```python\ndef a():\n    return """x\n\n\ny"""\n\n\ndef b():\n    pass\n```'
  const c: Conversation = {
    id: 'c1', title: 'T', folder: null, pinned: false, createdAt: 0, updatedAt: 0, modelId: 'm', systemPrompt: '', sampling: {} as Conversation['sampling'], presetId: null,
    messages: [{ id: 'm1', role: 'assistant', content: code, createdAt: 0 }]
  }
  expect(chatToMarkdown(c)).toContain(code)
})
