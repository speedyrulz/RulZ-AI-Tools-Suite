// The own-server settings of the WSL days (the defaults before settings version 2), for the tests of the services that
// are not yet ported to Windows and still build WSL scripts and paths (scores, quantize, LoRA tools, extract).
import { DEFAULT_SETTINGS, type AppSettings, type OwnServerSettings } from '@shared/types'

export const WSL_OWN_SERVER: OwnServerSettings = {
  ...DEFAULT_SETTINGS.ownServer,
  distro: 'Ubuntu-24.04',
  comfyDir: '~/ComfyUI',
  python: 'venv/bin/python',
  baseDir: '~/.rulz-model-merger/comfy',
  modelsDir: ''
}

export const WSL_DEFAULT_SETTINGS: AppSettings = { ...DEFAULT_SETTINGS, ownServer: WSL_OWN_SERVER }
