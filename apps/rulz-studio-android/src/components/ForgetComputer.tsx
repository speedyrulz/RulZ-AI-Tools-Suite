import type { Computer } from '../lib/computers'
import { useLink } from '../stores/link'
import { Button, Sheet } from './ui'

/** The question before a computer is forgotten (the list of computers and Settings share it). */
export function ForgetComputerSheet({ computer, onClose }: { computer: Computer | null; onClose: () => void }) {
  const remove = useLink((s) => s.remove)
  return (
    <Sheet
      open={!!computer}
      onOpenChange={(o) => !o && onClose()}
      title={`Forget ${computer?.name ?? 'this computer'}?`}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="danger"
            onClick={() => {
              if (computer) void remove(computer.id)
              onClose()
            }}
          >
            Forget
          </Button>
        </>
      }
    >
      <div className="space-y-3 px-4 pb-4 text-[15px] text-muted">
        <p>The Create and Video settings this phone saved for it are deleted too.</p>
        <p>To connect again later, scan the QR code in RulZ Render's Settings, Phone access, on the computer.</p>
      </div>
    </Sheet>
  )
}
