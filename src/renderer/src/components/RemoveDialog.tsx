import type { AppView } from '@shared/types'
import { invoke } from '../lib/api'
import { act } from '../stores/apps'
import { Button, Dialog } from './ui'

/** The question before an uninstall (or before the launcher forgets an install it did not make): the app's page and its tile ask the same one. */
export function RemoveDialog({ view, onClose }: { view: AppView; onClose: () => void }) {
  const { app, installed } = view
  if (!installed) return null
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={installed.managed ? `Uninstall ${app.name}?` : `Remove ${app.name} from the launcher?`}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant={installed.managed ? 'danger' : 'primary'}
            onClick={() => {
              onClose()
              void act(() => invoke('apps:uninstall', app.id))
            }}
          >
            {installed.managed ? 'Uninstall' : 'Remove'}
          </Button>
        </>
      }
    >
      {installed.managed ? (
        <div className="space-y-3 text-[13px] text-muted">
          <p>
            {app.install.kind === 'installer' ? 'Its uninstaller runs, then the folder ' : 'The folder '}
            <span className="font-mono text-text">{installed.dir}</span> and everything in it moves to the Recycle Bin.
          </p>
          {app.install.kind === 'source' && (
            <p className="text-warn-text">That includes anything you saved inside it, such as downloaded models or outputs.</p>
          )}
          <p>Its shortcuts are removed. Settings the app keeps elsewhere stay.</p>
        </div>
      ) : (
        <p className="text-[13px] text-muted">
          The launcher forgets this install. Its files in <span className="font-mono text-text">{installed.dir}</span> stay
          where they are.
        </p>
      )}
    </Dialog>
  )
}
