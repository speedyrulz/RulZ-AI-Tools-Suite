// Save as a config file: a bare name goes in configs/ and gets .yaml; a typed folder or ending is kept.
import { describe, expect, it } from 'vitest'
import { configSavePath } from './TrainConfigMenu'

describe('configSavePath', () => {
  it('puts a bare name in the configs folder with .yaml', () => {
    expect(configSavePath('my_run')).toBe('configs/my_run.yaml')
    expect(configSavePath('  my run  ')).toBe('configs/my run.yaml')
  })
  it('does not add a second ending', () => {
    expect(configSavePath('my_run.yaml')).toBe('configs/my_run.yaml')
    expect(configSavePath('my_run.YML')).toBe('configs/my_run.YML')
  })
  it('keeps a typed folder, adding only the ending', () => {
    expect(configSavePath('configs/a')).toBe('configs/a.yaml')
    expect(configSavePath('configs/a.yaml')).toBe('configs/a.yaml')
    expect(configSavePath('D:\\cfg\\b')).toBe('D:\\cfg\\b.yaml')
  })
  it('leaves empty empty (the server uses the job name)', () => {
    expect(configSavePath('   ')).toBe('')
  })
})
