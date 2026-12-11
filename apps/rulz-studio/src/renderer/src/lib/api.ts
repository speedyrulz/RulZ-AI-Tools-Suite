import type { StudioApi } from '@shared/ipc'

// The only file that touches window.studio. Tests and the browser fallback install a fake with setApi().
let override: StudioApi | null = null

export function setApi(next: StudioApi | null): void {
  override = next
}

export function api(): StudioApi {
  return override ?? window.studio
}
