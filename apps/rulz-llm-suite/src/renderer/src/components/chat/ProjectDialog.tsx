import { useState } from 'react'
import { displayName } from '@shared/modelLabels'
import type { FolderProject } from '@shared/types'
import { useApp } from '../../stores/app'
import { folderNameProblem, useChat } from '../../stores/chat'
import { useModels } from '../../stores/models'
import { useRag } from '../../stores/rag'
import { ConfirmDialog } from '../remote/ConfirmDialog'
import { Button, Dialog, Field, Input, Select, Textarea } from '../ui'

/** What a saved project holds: empty settings are left out. */
function cleanProject(p: FolderProject, ragFolders: string[]): FolderProject {
  return {
    ...(p.instructions?.trim() ? { instructions: p.instructions.trim() } : {}),
    ...(p.presetId ? { presetId: p.presetId } : {}),
    ...(ragFolders.length ? { ragFolders } : {}),
    ...(p.modelId ? { modelId: p.modelId } : {})
  }
}

/** The project settings of a chat folder: what the chats started in it begin with. Mounted while it is open. */
export function ProjectDialog({ folder, onClose }: { folder: string; onClose: () => void }) {
  const [draft, setDraft] = useState<FolderProject>(() => useChat.getState().folderProjects.get(folder) ?? {})
  const [saving, setSaving] = useState(false)
  const [began] = useState(draft)
  const [asking, setAsking] = useState(false)
  const saveFolderProject = useChat((s) => s.saveFolderProject)
  const presets = useChat((s) => s.presets)
  const models = useModels((s) => s.models)
  const scanned = useModels((s) => s.scanned)
  const labels = useModels((s) => s.labels)
  const documents = useRag((s) => s.folders)
  const documentsLoaded = useRag((s) => s.loaded)
  const embeddingModel = useApp((s) => s.settings?.rag?.embeddingModelId)
  const ticked = draft.ragFolders ?? []

  const save = async (): Promise<void> => {
    setSaving(true)
    // Document folders that were removed from the app are dropped; not before the list is there.
    const ragFolders = documentsLoaded ? ticked.filter((id) => documents.some((d) => d.id === id)) : ticked
    const next = cleanProject(draft, ragFolders)
    const saved = await saveFolderProject(folder, Object.keys(next).length ? next : null)
    setSaving(false)
    if (saved) onClose()
  }

  // The order the folders were ticked in is not a change.
  const settings = (p: FolderProject): string => JSON.stringify(cleanProject(p, [...(p.ragFolders ?? [])].sort()))

  /** Esc, a click outside, the X and Cancel: what was changed is not thrown away without a question. */
  const leave = (): void => {
    if (saving) return
    if (settings(draft) !== settings(began)) setAsking(true)
    else onClose()
  }

  return (
    <>
    <Dialog
      open
      onOpenChange={(open) => !open && leave()}
      title={`Project settings: ${folder}`}
      description="New chats in this folder start with these settings. Existing chats do not change, unless you choose Apply project settings in a chat's menu."
      footer={
        <>
          <Button variant="ghost" onClick={leave}>
            Cancel
          </Button>
          <Button variant="primary" disabled={saving} onClick={() => void save()}>
            Save
          </Button>
        </>
      }
    >
      <div className="space-y-4 p-5">
        <Field label="Instructions" hint="Added after the normal or preset system prompt">
          <Textarea
            autoFocus
            rows={6}
            aria-label="Instructions"
            className="max-h-[40vh] min-h-24"
            placeholder="What every chat in this project should know…"
            value={draft.instructions ?? ''}
            onChange={(e) => setDraft((d) => ({ ...d, instructions: e.target.value }))}
          />
        </Field>
        <Field label="Preset" hint="Sets the system prompt and sampling">
          <Select value={draft.presetId ?? ''} onChange={(e) => setDraft((d) => ({ ...d, presetId: e.target.value || undefined }))}>
            <option value="">No preset (the model's own defaults)</option>
            {draft.presetId && !presets.some((p) => p.id === draft.presetId) && <option value={draft.presetId}>Missing preset (the model's own defaults are used)</option>}
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Preferred model" hint="Loaded only when you press Load or send a message">
          <Select value={draft.modelId ?? ''} onChange={(e) => setDraft((d) => ({ ...d, modelId: e.target.value || undefined }))}>
            <option value="">No preferred model</option>
            {draft.modelId && !models.some((m) => m.id === draft.modelId) && (
              <option value={draft.modelId}>
                {scanned ? 'Missing model: ' : ''}
                {draft.modelId}
              </option>
            )}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {displayName(m, labels)}
                {m.cloud ? ' (OpenRouter)' : ''}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Document folders">
          {!documents.length ? (
            <div className="text-[11px] text-muted">Add folders of notes, PDFs, Office files or code in Settings ▸ Document folders; then tick them here.</div>
          ) : (
            <div className="max-h-40 space-y-1 overflow-y-auto">
              {documents.map((f) => (
                <label key={f.id} className="flex items-center gap-2 text-[13px]" title={f.path}>
                  <input
                    type="checkbox"
                    checked={ticked.includes(f.id)}
                    onChange={(e) => setDraft((d) => ({ ...d, ragFolders: [...(d.ragFolders ?? []).filter((x) => x !== f.id), ...(e.target.checked ? [f.id] : [])] }))}
                  />
                  <span className="min-w-0 flex-1 truncate">{f.name}</span>
                </label>
              ))}
              {!embeddingModel && ticked.length > 0 && <div className="text-[11px] text-warn-text">Choose an embedding model in Settings ▸ Document folders.</div>}
            </div>
          )}
        </Field>
      </div>
    </Dialog>
    <ConfirmDialog
      open={asking}
      title="Discard your changes?"
      lines={[`Your changes to the settings of "${folder}" are not saved. If you go on, they are lost.`]}
      confirmLabel="Discard"
      cancelLabel="Keep editing"
      variant="danger"
      onCancel={() => setAsking(false)}
      onConfirm={onClose}
    />
    </>
  )
}

/** Asks for a folder's new name. Mounted while it is open. */
export function RenameFolderDialog({ folder, onClose }: { folder: string; onClose: () => void }) {
  const folders = useChat((s) => s.folders)
  const renameFolder = useChat((s) => s.renameFolder)
  const [name, setName] = useState(folder)
  const [saving, setSaving] = useState(false)
  // While it is renamed the new name is already in the list.
  const problem = saving || name.trim() === folder ? null : folderNameProblem(name, folders)
  const save = async (): Promise<void> => {
    if (problem || saving) return
    setSaving(true)
    const done = await renameFolder(folder, name)
    setSaving(false)
    if (done) onClose()
  }
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Rename folder"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!!problem || saving} onClick={() => void save()}>
            Rename
          </Button>
        </>
      }
    >
      <div className="space-y-1.5 p-5">
        <Input
          autoFocus
          aria-label="Folder name"
          aria-invalid={!!problem}
          aria-describedby={problem ? 'rename-folder-problem' : undefined}
          value={name}
          onFocus={(e) => e.target.select()}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.nativeEvent.isComposing) void save()
          }}
        />
        {problem && (
          <div id="rename-folder-problem" role="status" className="text-[11px] text-warn-text">
            {problem}
          </div>
        )}
      </div>
    </Dialog>
  )
}
