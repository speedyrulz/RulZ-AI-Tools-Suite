import { describe, expect, it } from 'vitest'
import { blockerText } from './sendModel'

describe('blockerText', () => {
  it('says the planner blockers in plain words and passes others through', () => {
    expect(blockerText({ key: 'dataset_dir', path: '', reason: 'empty path' })).toBe('No dataset is picked. Pick one on the Train page first.')
    expect(blockerText({ key: 'dataset_dir', path: 'D:/x', reason: 'missing dataset folder' })).toContain('not on this PC')
    expect(blockerText({ key: 'transformer_link', path: '', reason: 'model link not checked yet' })).toContain('not been checked')
    expect(blockerText({ key: 'k', path: '', reason: 'unreadable: boom' })).toBe('unreadable: boom')
    expect(blockerText({ key: 'k', path: '', reason: '' })).toBe('Something in the settings blocks the send.')
  })
})
