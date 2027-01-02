import { useApp } from '../stores/app'
import { invoke } from './api'

/** Asks for another models folder and uses it. */
export async function changeModelsFolder(): Promise<void> {
  const { settings, updateSettings } = useApp.getState()
  const dir = await invoke('dialog:pickFolder', { title: 'Choose your models folder', defaultPath: settings?.modelsDir })
  if (dir) await updateSettings({ modelsDir: dir })
}
