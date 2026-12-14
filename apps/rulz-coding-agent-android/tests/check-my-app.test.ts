import { beforeEach, describe, expect, it, vi } from 'vitest'

const invoke = vi.fn(async (..._args: unknown[]) => undefined)
vi.mock('../src/lib/api', () => ({
  invoke: (...args: unknown[]) => invoke(...args),
  on: () => () => undefined,
  errorMessage: (e: unknown) => String(e)
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), message: vi.fn() } }))

import { useWorkspace } from '../src/stores/workspace'

describe('Check my app (phone)', () => {
  beforeEach(() => {
    invoke.mockClear()
    useWorkspace.setState({ project: { path: 'C:/p/app', name: 'app' } as never })
  })

  it('check() calls run:check for the open project', async () => {
    await useWorkspace.getState().check()
    expect(invoke).toHaveBeenCalledWith('run:check', 'C:/p/app')
  })

  it('fixCheck() calls run:fixCheck with the check task id', async () => {
    await useWorkspace.getState().fixCheck('task-1')
    expect(invoke).toHaveBeenCalledWith('run:fixCheck', 'C:/p/app', 'task-1')
  })

  it('does nothing without an open project', async () => {
    useWorkspace.setState({ project: null })
    await useWorkspace.getState().check()
    await useWorkspace.getState().fixCheck('task-1')
    expect(invoke).not.toHaveBeenCalled()
  })
})
