import { toast } from 'sonner'
import { errorMessage, invoke } from './api'

/** Opens a folder in the file manager (`path` may still be asked for). A folder that cannot be opened is reported. */
export async function openFolder(path: string | Promise<string>): Promise<void> {
  try {
    await invoke('shell:openPath', await path)
  } catch (e) {
    toast.error(`Could not open the folder: ${errorMessage(e)}`)
  }
}
