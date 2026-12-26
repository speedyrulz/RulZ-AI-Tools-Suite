import { vi } from 'vitest'
import { everyVastPoint } from './vastPoint'

vi.mock('node:fs', async (real) => (await import('./memoryFs')).memoryFs(await real()))

everyVastPoint(1, 2)
