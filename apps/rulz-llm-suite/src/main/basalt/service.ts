// The Basalt engine on this PC: finding it, installing and updating it, and looking whether it can run (basalt doctor).
import type { BasaltStatus } from '@shared/basalt'
import type { BasaltSettings } from '@shared/types'
import type { BasaltLaunch } from './runtime'

export interface BasaltServiceDeps {
  /** <userData>\basalt: the installed versions, cuBLAS, uv and its Python. */
  dataDir: string
  settings: () => BasaltSettings
  /** engineEnv(), read at every use (the app can number the GPUs anew). Resolves once the GPUs were read for the first time. */
  env: () => Promise<NodeJS.ProcessEnv>
  /** A Basalt model is loaded or loading: its files must not be deleted. */
  inUse: () => boolean
  onChange: (status: BasaltStatus) => void
  onLog: (line: string) => void
}

export class BasaltService {
  constructor(private readonly deps: BasaltServiceDeps) {}

  status(): Promise<BasaltStatus> {
    return this.missing()
  }
  refresh(): Promise<BasaltStatus> {
    return this.missing()
  }
  check(): Promise<BasaltStatus> {
    return this.missing()
  }
  install(): Promise<BasaltStatus> {
    return this.missing()
  }
  prepare(): Promise<BasaltStatus> {
    return this.missing()
  }
  cancel(): void {}
  remove(): Promise<BasaltStatus> {
    return this.missing()
  }
  log(): string[] {
    return []
  }
  /** The folder or repository setting changed. */
  settingsChanged(): void {}
  launch(): Promise<BasaltLaunch> {
    return this.missing()
  }
  /** Ends a running install at once; for the quit teardown. */
  disposeSync(): void {}

  private missing(): Promise<never> {
    return Promise.reject(new Error(`Basalt is not there yet (${this.deps.dataDir}).`))
  }
}
