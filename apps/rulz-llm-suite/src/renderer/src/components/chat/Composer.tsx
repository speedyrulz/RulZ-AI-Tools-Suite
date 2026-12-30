import { ArrowUp, BookMarked, Clock, CornerDownRight, FileText, LoaderCircle, Paperclip, Square, X } from 'lucide-react'
import { forwardRef, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { Attachment } from '@shared/types'
import { fillPrompt, matchPrompts, promptFields, slashQuery, type SavedPrompt } from '@shared/prompts'
import { isOfficeFile } from '@shared/office'
import { isPdfFile } from '@shared/pdf'
import { cancelPdfRead, filesToAttachments, officeToAttachment, pdfToAttachment } from '../../lib/attachments'
import { formatBytes, runningPercent, uid } from '../../lib/format'
import { modelOffer } from '../../lib/modes'
import { useApp } from '../../stores/app'
import { chatBenchRefusal, isPoolChat, useChat } from '../../stores/chat'
import { useDraft } from '../../stores/draft'
import { modelById, useModels } from '../../stores/models'
import { usePrompts } from '../../stores/prompts'
import { IconButton, Kbd } from '../ui'
import { MicButton } from '../voice/MicButton'
import { builtins, FillDialog, PromptLibraryDialog, SlashMenu } from './PromptLibrary'

export interface ComposerHandle {
  addFiles: (files: File[]) => Promise<void>
  focus: () => void
}

export const Composer = forwardRef<ComposerHandle>(function Composer(_props, ref) {
  const { text, attachments } = useDraft()
  const setText = (t: string): void => useDraft.setState({ text: t })
  const setAttachments = (fn: (list: Attachment[]) => Attachment[]): void => useDraft.setState((s) => ({ attachments: fn(s.attachments) }))
  /** PDFs and Office files being read in the main process; their text is added when it is ready. */
  const [reading, setReading] = useState<{ id: string; name: string; status: string }[]>([])
  /** Reads the user stopped waiting for (their result is dropped). */
  const stopped = useRef(new Set<string>())
  const mounted = useRef(true)
  const running = useRef(new Set<string>())
  const textRef = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const generating = useChat((s) => !!s.generation)
  /** The reply streaming is in this chat, so a note written now can go to it. */
  const replyingHere = useChat((s) => !!s.generation && s.generation.conversationId === s.current?.id)
  const allQueued = useChat((s) => s.queued)
  const currentId = useChat((s) => s.current?.id)
  /** A batch run is writing this chat in the main process: it cannot be added to from here. */
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  const queued = allQueued.filter((q) => q.conversationId === currentId)
  const autoLoading = useChat((s) => s.autoLoadingModelId)
  const conversationModelId = useChat((s) => s.current?.modelId ?? null)
  /** The project settings of an empty chat's folder. */
  const project = useChat((s) => {
    const c = s.current
    return c && !c.re && c.folder && !c.messages.length && s.folders.includes(c.folder) ? s.folderProjects.get(c.folder) : undefined
  })
  const send = useChat((s) => s.send)
  const sendNow = useChat((s) => s.sendNow)
  const queueNote = useChat((s) => s.queueNote)
  const cancelQueued = useChat((s) => s.cancelQueued)
  const sendQueued = useChat((s) => s.sendQueued)
  const stop = useChat((s) => s.stop)
  const activeModelId = useModels((s) => s.activeModelId)
  const instances = useModels((s) => s.instances)
  const models = useModels((s) => s.models)
  const openPicker = useApp((s) => s.openPicker)
  // Prompt library: "/" in an empty box lists the saved prompts.
  const prompts = usePrompts((s) => s.list)
  const promptsLoaded = usePrompts((s) => s.loaded)
  const usedPrompt = usePrompts((s) => s.used)
  const openLibrary = usePrompts((s) => s.openLibrary)
  const [slashActive, setSlashActive] = useState(0)
  const [slashClosed, setSlashClosed] = useState(false)
  const [filling, setFilling] = useState<SavedPrompt | null>(null)
  const query = slashQuery(text)
  const slashItems = useMemo(() => (query === null ? [] : matchPrompts(prompts, query)), [prompts, query])
  const slashOpen = query !== null && !slashClosed && !poolOwned
  useEffect(() => {
    if (query !== null && !promptsLoaded) void usePrompts.getState().load()
    setSlashActive(0)
    if (query === null) setSlashClosed(false)
  }, [query])
  const insertText = (t: string): void => {
    setText(t)
    setTimeout(() => {
      const el = textRef.current
      if (!el) return
      el.focus()
      el.setSelectionRange(t.length, t.length)
    }, 0)
  }
  const pickPrompt = async (p: SavedPrompt): Promise<void> => {
    usedPrompt(p.id)
    if (promptFields(p.text).some((f) => !f.builtin)) setFilling(p)
    else insertText(fillPrompt(p.text, await builtins()))
  }

  useLayoutEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      for (const id of running.current) cancelPdfRead(id)
    }
  }, [])

  /** A PDF or Office file is read on its own, so it never holds up the other files. Its text is dropped if the chat changed meanwhile. */
  const addDocument = async (file: File): Promise<void> => {
    const id = uid()
    const pdf = isPdfFile(file)
    const name = file.name || (pdf ? 'document.pdf' : 'document')
    const chat = useChat.getState().current?.id
    setReading((r) => [...r, { id, name, status: pdf ? 'Reading the PDF…' : 'Reading the file…' }])
    running.current.add(id)
    const res = await (pdf ? pdfToAttachment : officeToAttachment)(file, id)
    running.current.delete(id)
    setReading((r) => r.filter((x) => x.id !== id))
    if (stopped.current.delete(id) || !mounted.current) return
    if (useChat.getState().current?.id !== chat) {
      toast.warning(`${name} was not attached: you went to another chat while it was being read.`)
      return
    }
    if (res.error) toast.error(res.error)
    if (res.note) toast.warning(res.note)
    if (res.attachment) setAttachments((a) => [...a, res.attachment!])
  }

  const addFiles = async (files: File[]): Promise<void> => {
    const isDocument = (f: File): boolean => isPdfFile(f) || isOfficeFile(f)
    for (const f of files) if (isDocument(f)) void addDocument(f)
    const others = files.filter((f) => !isDocument(f))
    if (!others.length) return
    const { attachments: added, errors } = await filesToAttachments(others)
    if (errors.length) toast.error(errors.join('\n'))
    if (added.length) setAttachments((a) => [...a, ...added])
  }

  useImperativeHandle(ref, () => ({ addFiles, focus: () => textRef.current?.focus() }))

  useLayoutEffect(() => {
    const el = textRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, window.innerHeight * 0.4)}px`
  }, [text])

  const hasInput = text.trim().length > 0 || attachments.length > 0
  // A document still being read would be left out of the message, so sending waits for it (or for it to be stopped).
  const canSend = hasInput && reading.length === 0 && !autoLoading && !poolOwned && (!generating || replyingHere)

  /** While a reply streams here: "now" stops it and sends the note, "later" queues the note for when it ends. */
  const submit = (when: 'now' | 'later' = 'now'): void => {
    if (!canSend) return
    if (!replyingHere) {
      // Refused sends keep the draft (and the documents that took time to read).
      const refusal = chatBenchRefusal(activeModelId ?? conversationModelId)
      if (refusal) {
        toast(refusal)
        return
      }
      void send(text.trim(), attachments)
    }
    else if (when === 'now') sendNow(text.trim(), attachments)
    else queueNote(text.trim(), attachments)
    useDraft.setState({ text: '', attachments: [] })
  }

  const targetId = activeModelId ?? conversationModelId
  const inst = instances.find((i) => i.modelId === targetId)
  const model = modelById(targetId)
  let status: React.ReactNode
  if (autoLoading) status = <>Loading {modelById(autoLoading)?.name ?? 'model'}…</>
  else if (inst?.status === 'ready' && inst.cloud) status = <>Chatting with <span className="text-muted">{inst.modelName}</span>. Your messages go to OpenRouter.</>
  else if (inst?.status === 'ready') status = <>Chatting with <span className="text-muted">{inst.modelName}</span>{inst.host ? <> on vast.ai ({inst.host.label}){inst.reconnecting ? ', reconnecting' : ''}</> : null}</>
  else if (inst?.status === 'loading' && inst.cloud) status = <>Connecting {inst.modelName} at OpenRouter…</>
  else if (inst?.status === 'loading') status = <>Loading {inst.modelName}… {runningPercent(inst.progress)}%</>
  else if (model?.cloud) status = <>Sending will connect <span className="text-muted">{model.name}</span> at OpenRouter. Your messages go there.</>
  else if (model) status = <>Sending will load <span className="text-muted">{model.name}</span> with its saved settings</>
  else
    status = (
      <button className="hover:text-text" onClick={() => openPicker()}>
        No model loaded — press <Kbd>Ctrl+L</Kbd> to choose one
      </button>
    )

  const offer = autoLoading || poolOwned ? null : modelOffer({ modelId: conversationModelId }, project, models, instances, activeModelId)
  const offerText = offer?.action === 'use' ? 'Use' : offer?.action === 'connect' ? 'Connect' : 'Load'
  const takeOffer = (): void => {
    if (!offer) return
    const m = useModels.getState()
    if (offer.action === 'use') m.setActive(offer.model.id)
    // Asks before it unloads another model to make room.
    else void m.ensure(offer.model.id, 'chat', undefined, { askToUnload: true })
  }

  // Toasts open above the message box, not over Send and Stop (App.tsx reads the height).
  const box = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const el = box.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const style = document.documentElement.style
    const watch = new ResizeObserver(() => style.setProperty('--composer-height', `${el.offsetHeight}px`))
    watch.observe(el)
    return () => {
      watch.disconnect()
      style.removeProperty('--composer-height')
    }
  }, [])

  return (
    <div ref={box} className="mx-auto w-full max-w-3xl px-6 pb-4">
      {queued.length > 0 && (
        <div className="mb-2 flex flex-col gap-1.5">
          {queued.map((q) => (
            <div key={q.id} className="flex items-center gap-2 rounded-xl border border-dashed border-border bg-panel-2 py-1 pr-1 pl-3 text-xs">
              <Clock size={13} className="shrink-0 text-faint" />
              <span className="shrink-0 text-faint">{generating ? 'Sends after this reply' : 'Waiting to send'}</span>
              <span className="min-w-0 flex-1 truncate">{q.text || q.attachments.map((a) => a.name).join(', ')}</span>
              <IconButton size="sm" label="Send now" onClick={() => sendQueued(q.id)} disabled={!!autoLoading}>
                <CornerDownRight size={13} />
              </IconButton>
              <IconButton size="sm" label="Cancel" onClick={() => cancelQueued(q.id)}>
                <X size={13} />
              </IconButton>
            </div>
          ))}
        </div>
      )}
      {slashOpen && <SlashMenu items={slashItems} active={slashActive} onPick={(p) => void pickPrompt(p)} onHover={setSlashActive} />}
      <FillDialog
        prompt={filling}
        onCancel={() => setFilling(null)}
        onDone={(t) => {
          setFilling(null)
          insertText(t)
        }}
      />
      <PromptLibraryDialog />
      <div className="rounded-2xl border border-border bg-panel shadow-sm focus-within:border-accent/60">
        {(attachments.length > 0 || reading.length > 0) && (
          <div className="flex flex-wrap gap-2 px-3 pt-3">
            {reading.map((p) => (
              <div key={p.id} className="group relative flex items-center gap-2 rounded-lg border border-border bg-panel-2 py-1 pr-7 pl-1 text-xs">
                <LoaderCircle size={15} className="ml-1 animate-spin text-muted" />
                <div className="max-w-40">
                  <div className="truncate">{p.name}</div>
                  <div className="text-xs text-faint">{p.status}</div>
                </div>
                <button
                  aria-label={`Stop reading ${p.name}`}
                  className="absolute top-1 right-1 rounded p-0.5 text-faint hover:bg-hover hover:text-text"
                  onClick={() => {
                    stopped.current.add(p.id)
                    cancelPdfRead(p.id)
                    setReading((list) => list.filter((x) => x.id !== p.id))
                  }}
                >
                  <X size={12} />
                </button>
              </div>
            ))}
            {attachments.map((a) => (
              <div key={a.id} className="group relative flex items-center gap-2 rounded-lg border border-border bg-panel-2 py-1 pr-7 pl-1 text-xs">
                {a.kind === 'image' && a.dataUrl ? (
                  <img src={a.dataUrl} alt={a.name} className="size-8 rounded object-cover" />
                ) : (
                  <FileText size={15} className="ml-1 text-muted" />
                )}
                <div className="max-w-40">
                  <div className="truncate">{a.name}</div>
                  <div className="text-xs text-faint">{formatBytes(a.sizeBytes)}</div>
                </div>
                <button
                  aria-label={`Remove ${a.name}`}
                  className="absolute top-1 right-1 rounded p-0.5 text-faint hover:bg-hover hover:text-text"
                  onClick={() => setAttachments((list) => list.filter((x) => x.id !== a.id))}
                >
                  <X size={12} />
                </button>
              </div>
            ))}
          </div>
        )}
        <textarea
          ref={textRef}
          data-composer
          rows={1}
          value={text}
          disabled={poolOwned}
          placeholder={poolOwned ? 'A batch run is using this chat' : replyingHere ? 'Add a note while it replies…' : 'Send a message…'}
          className="block max-h-[40vh] w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[14px] leading-relaxed placeholder:text-faint focus:outline-none focus-visible:outline-none"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (slashOpen && slashItems.length) {
              if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault()
                const n = slashItems.length
                setSlashActive((i) => (i + (e.key === 'ArrowDown' ? 1 : n - 1)) % n)
                return
              }
              if ((e.key === 'Enter' && !e.shiftKey) || e.key === 'Tab') {
                e.preventDefault()
                void pickPrompt(slashItems[Math.min(slashActive, slashItems.length - 1)])
                return
              }
            }
            if (slashOpen && e.key === 'Escape') {
              e.preventDefault()
              e.stopPropagation()
              setSlashClosed(true)
              return
            }
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              submit(e.ctrlKey || e.metaKey ? 'later' : 'now')
            }
          }}
          onPaste={(e) => {
            // Spreadsheet cells come with a picture of the cells as well; the text is what's wanted.
            if (e.clipboardData.getData('text/plain')) return
            const files = [...e.clipboardData.files]
            if (files.length) {
              e.preventDefault()
              void addFiles(files)
            }
          }}
        />
        <div className="flex items-center gap-1 px-2 pb-2">
          <IconButton label="Attach images, PDFs, Office or text files" onClick={() => fileRef.current?.click()} disabled={poolOwned}>
            <Paperclip size={16} />
          </IconButton>
          <IconButton label="Prompt library (type / in the box to use one)" onClick={() => openLibrary()}>
            <BookMarked size={16} />
          </IconButton>
          <MicButton
            hotkey
            disabled={poolOwned}
            onText={(words) => {
              // Not from the box: the words can arrive after the user went to another page.
              const t = useDraft.getState().text
              insertText(t && !/\s$/.test(t) ? `${t} ${words}` : `${t}${words}`)
            }}
          />
          <input
            ref={fileRef}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => {
              void addFiles([...(e.target.files ?? [])])
              e.target.value = ''
            }}
          />
          <span className="min-w-0 flex-1 truncate px-1 text-[11px] text-faint">{status}</span>
          {offer && (
            <span className="flex min-w-0 items-center gap-1 px-1 text-[11px] text-faint">
              <span className="truncate" title={offer.model.name}>
                This project prefers <span className="text-muted">{offer.model.name}</span>
                {offer.model.cloud ? ' at OpenRouter' : ''}:
              </span>
              <button className="shrink-0 font-medium text-link hover:text-text disabled:opacity-45" aria-label={`${offerText} ${offer.model.name}`} disabled={generating} onClick={takeOffer}>
                {offerText}
              </button>
            </span>
          )}
          {replyingHere && hasInput && (
            <>
              <IconButton label="Send after the reply (Ctrl+Enter)" onClick={() => submit('later')}>
                <Clock size={16} />
              </IconButton>
              <IconButton
                label="Send now: stop the reply, keep its thinking, and continue with your note (Enter)"
                onClick={() => submit('now')}
                className="bg-accent text-accent-fg hover:bg-accent-fill-hover hover:text-accent-fg"
              >
                <CornerDownRight size={16} />
              </IconButton>
            </>
          )}
          {generating ? (
            <IconButton label="Stop (Esc)" onClick={stop} className="bg-text text-bg hover:bg-text/85 hover:text-bg">
              <Square size={13} fill="currentColor" />
            </IconButton>
          ) : (
            <IconButton
              label="Send (Enter)"
              onClick={() => submit()}
              disabled={!canSend}
              className="bg-accent text-accent-fg hover:bg-accent-fill-hover hover:text-accent-fg"
            >
              {autoLoading ? <LoaderCircle size={16} className="animate-spin" /> : <ArrowUp size={17} />}
            </IconButton>
          )}
        </div>
      </div>
    </div>
  )
})
