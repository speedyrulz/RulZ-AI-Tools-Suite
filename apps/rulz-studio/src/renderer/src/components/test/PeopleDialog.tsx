import { FolderPlus, ImagePlus, Plus, Trash2, X } from 'lucide-react'
import { useRef, useState, type MutableRefObject } from 'react'
import { addPaths, pathName, personProblem, REFERENCE_HELP } from '../../lib/likeness'
import { useLikeness } from '../../stores/likeness'
import { useDiscard, useDiscardOnClose, useReportDirty } from '../DiscardChanges'
import { Button, ConfirmDialog, Dialog, Field, Input } from '../ui'

/** The photos of one kind: file names (the full path is the title), a remove button each, and the two add buttons. */
function PathList({
  label,
  paths,
  onChange,
  addFiles,
  addFolder,
  empty
}: {
  label: string
  paths: string[]
  onChange: (paths: string[]) => void
  addFiles: string
  addFolder: string
  empty: string
}) {
  const pick = useLikeness((s) => s.pick)
  const addButton = useRef<HTMLButtonElement>(null)
  const add = async (kind: 'files' | 'folder'): Promise<void> => {
    const picked = await pick(kind)
    if (picked.length > 0) onChange(addPaths(paths, picked))
  }
  return (
    <div className="space-y-2">
      <ul className="max-h-48 space-y-1 overflow-y-auto" aria-label={label}>
        {paths.map((p) => (
          <li key={p} className="flex items-center justify-between gap-2 rounded-md bg-panel-2 px-2 py-1 text-[13px]">
            <span className="min-w-0 truncate" title={p}>
              {pathName(p)}
            </span>
            <button
              type="button"
              aria-label={`Remove ${pathName(p)}`}
              className="shrink-0 rounded-md p-1 text-faint hover:bg-hover hover:text-text"
              onClick={() => {
                onChange(paths.filter((x) => x !== p))
                // this button goes away with its photo
                addButton.current?.focus()
              }}
            >
              <X size={14} />
            </button>
          </li>
        ))}
        {paths.length === 0 && <li className="text-xs text-faint">{empty}</li>}
      </ul>
      <div className="flex flex-wrap gap-2">
        <Button ref={addButton} size="sm" onClick={() => void add('files')}>
          <ImagePlus size={14} />
          {addFiles}
        </Button>
        <Button size="sm" onClick={() => void add('folder')}>
          <FolderPlus size={14} />
          {addFolder}
        </Button>
      </div>
    </div>
  )
}

/** The list of people and the form of the one chosen; everything the People window shows. */
export function PeopleBody({ dirtyRef }: { dirtyRef?: MutableRefObject<boolean> } = {}) {
  const people = useLikeness((s) => s.people)
  const save = useLikeness((s) => s.savePerson)
  const remove = useLikeness((s) => s.removePerson)
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [photos, setPhotos] = useState<string[]>([])
  const [bodyPhotos, setBodyPhotos] = useState<string[]>([])
  const [problem, setProblem] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [saving, setSaving] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const saveInFlight = useRef(false)

  const kept = people.find((p) => p.id === id)
  const same = (a: string[], b: string[]): boolean => a.length === b.length && a.every((x, i) => x === b[i])
  const dirty = name.trim() !== (kept?.name ?? '') || !same(photos, kept?.photos ?? []) || !same(bodyPhotos, kept?.bodyPhotos ?? [])
  const { ask, question } = useDiscard()
  useReportDirty(dirty, dirtyRef)

  const choose = (personId: string): void => {
    const found = people.find((p) => p.id === personId)
    setId(found ? found.id : '')
    setName(found?.name ?? '')
    setPhotos(found ? [...found.photos] : [])
    setBodyPhotos(found ? [...found.bodyPhotos] : [])
    setProblem(null)
  }

  const onSave = async (): Promise<void> => {
    if (saveInFlight.current) return
    const why = personProblem(name, photos, bodyPhotos)
    setProblem(why)
    if (why) return
    const before = new Set(useLikeness.getState().people.map((p) => p.id))
    saveInFlight.current = true
    setSaving(true)
    try {
      if (await save({ ...(id ? { id } : {}), name: name.trim(), photos, bodyPhotos })) {
        // the person that is new becomes the one shown
        if (!id) {
          const added = useLikeness.getState().people.find((p) => !before.has(p.id))
          if (added) setId(added.id)
        }
      }
    } finally {
      saveInFlight.current = false
      setSaving(false)
    }
  }

  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">{REFERENCE_HELP}</p>
      <div className="grid gap-5 md:grid-cols-[220px_1fr]">
        <div className="space-y-2">
          <Button autoFocus size="sm" className="w-full" onClick={() => ask(dirty, () => choose(''))}>
            <Plus size={14} />
            New person
          </Button>
          <ul className="space-y-1" aria-label="People">
            {people.map((p) => (
              <li key={p.id}>
                <button
                  type="button"
                  aria-current={p.id === id ? 'true' : undefined}
                  onClick={() => ask(dirty, () => choose(p.id))}
                  className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] ${p.id === id ? 'bg-panel-2 shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'hover:bg-hover'}`}
                >
                  <span className="min-w-0 truncate">{p.name}</span>
                  <span className="shrink-0 text-xs text-faint tabular-nums">{p.photos.length}</span>
                </button>
              </li>
            ))}
            {people.length === 0 && <li className="px-2 text-xs text-faint">No one yet.</li>}
          </ul>
        </div>
        <div className="space-y-4">
          <Field label="Name">
            <Input aria-label="Person name" maxLength={60} value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label={`Photos (${photos.length})`} hint="Pictures, or folders of pictures (not searched deeper).">
            <PathList
              label="Photos"
              paths={photos}
              onChange={setPhotos}
              addFiles="Add pictures"
              addFolder="Add a folder"
              empty="No photos yet."
            />
          </Field>
          <Field label={`Body photos (${bodyPhotos.length}, optional)`} hint="Other photos for the body score. Empty: the same photos are used.">
            <PathList
              label="Body photos"
              paths={bodyPhotos}
              onChange={setBodyPhotos}
              addFiles="Add body pictures"
              addFolder="Add a body folder"
              empty="None: the photos above are used."
            />
          </Field>
          {problem && (
            <p role="alert" className="text-xs text-danger-text">
              {problem}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={saving} onClick={() => void onSave()}>
              {id ? 'Save changes' : 'Save as a new person'}
            </Button>
            {id && (
              <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
                <Trash2 size={14} />
                Remove this person
              </Button>
            )}
          </div>
        </div>
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Remove this person"
        confirmLabel="Remove"
        danger
        onConfirm={async () => {
          await remove(id)
          choose('')
        }}
      >
        {name} is taken off the list. The photos stay where they are, and tests that were already scored keep their scores.
      </ConfirmDialog>
      {question}
    </div>
  )
}

/** Add, edit and remove the people a test can be compared with. */
export function PeopleDialog() {
  const open = useLikeness((s) => s.dialogOpen)
  const setOpen = useLikeness((s) => s.setDialogOpen)
  const { dirty, close, question } = useDiscardOnClose(() => setOpen(false))
  return (
    <Dialog open={open} onOpenChange={(o) => !o && close()} title="People" size="xl" footer={<Button onClick={close}>Close</Button>}>
      <PeopleBody dirtyRef={dirty} />
      {question}
    </Dialog>
  )
}
