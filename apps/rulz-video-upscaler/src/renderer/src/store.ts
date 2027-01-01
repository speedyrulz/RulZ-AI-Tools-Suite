// The window's state: main's last state, the window's own copy of the open project, and what is only on the screen (page, chosen
// box, open dialog, messages). Main stays the owner of everything that is kept.
import { centreAt, clockOf, keyFrames, MAX_BOXES, retime, sameClock, shotOfBox, type Shot } from '@shared/geometry'
import type { Command as Outside, ProjectView } from '@shared/commands'
import { withoutPhoto } from '@shared/photos'
import { LICENCES, MAX_TAOMATE_PHOTOS, MAX_TAOMATE_TEXT, type Answer, type Api, type AppState, type Box, type FolderKind, type H3Basis, type Known, type LinkId, type Photo, type Project, type SettingsPatch, type Skin, type Taomate, type TaomatePhoto } from '@shared/types'
import { addBox, boxesIn, boxOf, copyBox, dropKey, followed, followText, FULL, patchBox, placeBox, removeBox, setMoves } from './lib/boxes'
import { changedChoices, History, snapshotOf, type Snapshot } from './lib/history'
import { isActive, licenceToAgree, startCheck, takesSkin, usesBoxes } from './lib/jobtext'
import { followFrom, followProblem, Refused, STEPS, viewOf, type Scene } from './lib/perform'
import { Player } from './lib/player'
import { Saver } from './lib/saver'
import { cutAt, joinWithBefore, pictureFrame, shotAt, shotList, toggleShot, type Edit } from './lib/shots'
import { clampBox, nudgeStep, shownMiddle } from './lib/stage'
import type { Command } from './keys'

export type Page = 'upscale' | 'results' | 'engine'

export type DialogState =
  | { kind: 'license'; which: 'ltx' | 'wangp'; busy: boolean }
  | { kind: 'h3'; busy: boolean }
  | { kind: 'settings' }
  | { kind: 'log'; lines: string[] | null; problem: string | null }
  | { kind: 'remove'; id: string }
  | { kind: 'clear' }
  | { kind: 'remember'; given: Pick<Known, 'name' | 'text' | 'photo'> }
  // These two lie over the settings.
  | { kind: 'forget'; id: string }
  | { kind: 'forget-all' }

export interface Toast {
  id: number
  tone: 'info' | 'error'
  text: string
}

export interface State {
  app: AppState
  page: Page
  /** The open source's project as it is shown, with changes main may not have yet. */
  project: Project | null
  canUndo: boolean
  canRedo: boolean
  boxId: string | null
  /** "Add box" is on: the next click into the picture makes one. */
  adding: boolean
  /** The stage shows a face with Real skin instead of the video. */
  skinLook: boolean
  /** Small pictures of frames of the open source. null: there is none. */
  thumbs: Record<number, string | null>
  dialog: DialogState | null
  toasts: Toast[]
  /** The result that is being compared. */
  resultId: string | null
  /** The finished job whose message was closed. */
  closedJob: string | null
  /** When Stop was pressed, to offer a harder way when nothing happens. */
  stopAsked: { job: string; at: number } | null
  /** Start was pressed and main has not answered yet. */
  starting: boolean
  /** The project is being saved as a file. */
  savingFile: boolean
  /** Files are being dragged over the window. */
  dropping: boolean
  /** How following a face ended, for the box it was. */
  followNote: { box: string; text: string } | null
  /** The helper is open beside the picture. */
  helperOpen: boolean
  /** How many steps of Undo lie above the last change that came from outside: 0 is the next Undo, below 0 it was taken back. null: nobody
   *  knows any more, because something was changed by hand since. */
  outside: number | null
}

const BROKEN = 'That did not work. Try it again, or close the app and open it again.'
/** How following ended. tone: how the window says it; null is not worth a message there. */
type Tracked = { ok: true; value: string } | { ok: false; message: string; tone: Toast['tone'] | null }

const THUMB_WIDTH = 240
/** Small pictures asked for at once, so the first ones of a long video are there soon. */
const THUMBS_AT_ONCE = 24

export class Store {
  private state: State
  private readonly listeners = new Set<() => void>()
  private readonly history = new History()
  private readonly saver: Saver
  private stopListening: () => void = () => undefined
  private stopCommands: () => void = () => undefined
  private toastId = 0
  private asked = new Set<number>()
  readonly player = new Player()

  constructor(readonly api: Api, first: AppState, private readonly now: () => number = Date.now) {
    this.state = {
      app: first, page: 'upscale', project: null, canUndo: false, canRedo: false, boxId: null, adding: false, skinLook: false, thumbs: {}, dialog: null,
      toasts: [], resultId: null, closedJob: null, stopAsked: null, starting: false, savingFile: false, dropping: false, followNote: null, helperOpen: false, outside: null
    }
    this.saver = new Saver((project) => api.saveProject(project), (message) => this.error(message))
    this.openSource(first)
    if (first.notice) this.toast(first.notice.tone, first.notice.text)
  }

  listen(): void {
    this.stopListening = this.api.onState((app) => this.take(app))
    // What changed between the first state and now was told to nobody.
    void this.freshen()
    this.stopCommands = this.api.onCommand(({ id, command }) => {
      void this.perform(command).then((answer) => this.api.commandDone(id, answer)).catch(() => undefined)
    })
    this.api.commandsReady().catch(() => undefined)
  }

  /** What main knows now. It sends its states with a little delay. */
  private freshen(): Promise<void> {
    return this.api.state().then((app) => this.take(app)).catch(() => undefined)
  }

  dispose(): void {
    this.stopListening()
    this.stopCommands()
  }

  getState = (): State => this.state

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private set(patch: Partial<State>): void {
    this.state = { ...this.state, ...patch }
    this.listeners.forEach((l) => l())
  }

  // ---------- main's state ----------

  /** Goes up with every other project that comes in: an answer from before it is not meant for it. */
  private projects = 0

  take(app: AppState): void {
    const old = this.state.app
    if (app.seq < old.seq) return
    const a = old.source
    const b = app.source
    const moved = a?.info.path !== b?.info.path
    if (a && b?.opened && moved && a.info.stamp === b.info.stamp) {
      // A project came with its own copy of the video that is open. Main takes the two for one, so a change that still waits here must
      // not reach it any more.
      this.player.open(b.info.frames, b.info.fps, b.info.start)
      this.replace(app, b.project)
    } else if (a?.info.stamp !== b?.info.stamp || moved) {
      this.openSource(app)
    } else {
      if (b) this.player.resize(b.info.frames, b.info.fps, b.info.start)
      if (a && b?.opened && a.revision < b.opened.revision) this.replace(app, b.project)
      else if (a && b && a.revision !== b.revision) this.adopt(app, b.project)
      else this.set({ app })
    }
    this.watchJob(old, app)
    this.watchHelper(old, app)
    if (app.notice && app.notice.id !== old.notice?.id) this.toast(app.notice.tone, app.notice.text)
  }

  /** Another file, or none. */
  private openSource(app: AppState): void {
    // A project that was double-clicked can come while the last change of the file before it still waits.
    void this.saver.flush()
    this.projects++
    this.history.clear()
    this.asked = new Set()
    const source = app.source
    // What a project file took the place of.
    const before = source?.opened?.before
    if (source && before) this.keep(retime(before, before.clock, source.info), source.project)
    if (source) this.player.open(source.info.frames, source.info.fps, source.info.start)
    this.set({ app, project: source?.project ?? null, canUndo: this.history.canUndo, canRedo: false, boxId: null, adding: false, skinLook: false, thumbs: {}, followNote: null, outside: null, page: source ? 'upscale' : this.state.page })
    this.wantThumbs()
  }

  /** What a project file takes the place of is one step of Undo, with the mode, the size and so on that it changes. */
  private keep(old: Project, next: Project): void {
    const choices = changedChoices(old, next)
    this.history.push({ ...snapshotOf(old), ...(choices && { choices }) }, null, this.now())
  }

  /** A project file was opened for the video that is open already. Its project counts, and the window's own is one Undo away. It comes
   *  once: what main says after that goes through `adopt`. */
  private replace(app: AppState, theirs: Project): void {
    this.projects++
    const old = this.file
    const info = app.source?.info
    const mine = this.state.project
    const moves = old && info && !sameClock(old, info)
    if (moves) this.history.map((step) => retime(step, old, info))
    if (mine) this.keep(moves ? retime(mine, old, info) : mine, theirs)
    this.saver.drop()
    this.asked = new Set()
    this.set({ app, project: theirs, boxId: null, adding: false, skinLook: false, thumbs: {}, followNote: null, outside: null, page: 'upscale', canUndo: this.history.canUndo, canRedo: this.history.canRedo })
    // An older copy may still be on its way to main.
    this.saver.change(theirs)
    this.wantThumbs()
  }

  /** Main changed the project of the same file. What the person changed in the meantime and main does not have yet stays. */
  private adopt(app: AppState, theirs: Project): void {
    const old = this.file
    const info = app.source?.info
    let mine = this.state.project
    let { thumbs } = this.state
    if (mine && old && info && !sameClock(old, info)) {
      // The whole video was looked at and its frames got other numbers. Everything stays at the picture it belongs to.
      mine = { ...retime(mine, old, info), clock: clockOf(info) }
      this.history.map((step) => retime(step, old, info))
      this.asked = new Set()
      thumbs = {}
    }
    const same = mine?.cuts?.join() === theirs.cuts?.join()
    const project = mine && this.saver.dirty ? { ...mine, cuts: theirs.cuts, skipped: same ? mine.skipped : theirs.skipped } : theirs
    // Looking for the cuts again forgets the corrections, so it can be taken back like any other change.
    if (mine?.cuts && !same) this.history.push(snapshotOf(mine), null, this.now())
    const boxId = boxOf(project, this.state.boxId)?.id ?? null
    this.set({ app, project, boxId, thumbs, canUndo: this.history.canUndo, canRedo: this.history.canRedo, ...(mine?.cuts && !same ? { outside: null } : {}) })
    if (project !== theirs) this.saver.change(project)
    this.wantThumbs()
  }

  private watchJob(old: AppState, app: AppState): void {
    const job = app.job
    if (!job) return
    if (this.state.stopAsked && (!isActive(job) || this.state.stopAsked.job !== job.id)) this.set({ stopAsked: null })
    if (!isActive(job) && old.job?.id === job.id && isActive(old.job) && (this.state.page !== 'upscale' || !app.source)) {
      if (job.state === 'done') this.info(`${job.sourceName} is finished. You find it on the Results page.`)
      if (job.state === 'error') this.error(`${job.sourceName} did not finish. ${job.error ?? 'The log on the Engine page says more.'}`)
    }
  }

  /** A question of the helper waits for a click. Who does not see it hears of it. */
  private watchHelper(old: AppState, app: AppState): void {
    const { card } = app.helper
    if (card && card.id !== old.helper.card?.id && (!this.state.helperOpen || this.state.page !== 'upscale')) this.info('The helper has a question before it goes on. Open it on the Upscale page to answer.')
  }

  // ---------- messages ----------

  info(text: string): void {
    this.toast('info', text)
  }

  error(text: string): void {
    this.toast('error', text)
  }

  private toast(tone: Toast['tone'], text: string): void {
    const rest = this.state.toasts.filter((t) => t.text !== text)
    this.set({ toasts: [...rest, { id: ++this.toastId, tone, text }].slice(-4) })
  }

  closeToast(id: number): void {
    this.set({ toasts: this.state.toasts.filter((t) => t.id !== id) })
  }

  /** Runs a call and shows its sentence when it did not work. */
  async run<T>(call: Promise<Answer<T>>): Promise<Answer<T>> {
    const answer = await this.answerOf(call)
    if (!answer.ok) this.error(answer.message)
    return answer
  }

  private answerOf<T>(call: Promise<Answer<T>>): Promise<Answer<T>> {
    return call.catch(() => ({ ok: false, message: BROKEN }))
  }

  // ---------- pages and dialogs ----------

  go(page: Page): void {
    if (page !== 'upscale') this.player.pause()
    this.set({ page, adding: false, resultId: page === 'results' && this.state.page === 'results' ? null : this.state.resultId })
  }

  openDialog(dialog: DialogState | null): void {
    this.set({ dialog })
  }

  showLog(): void {
    this.set({ dialog: { kind: 'log', lines: null, problem: null } })
    const put = (lines: string[], problem: string | null): void => {
      if (this.state.dialog?.kind === 'log') this.set({ dialog: { kind: 'log', lines, problem } })
    }
    this.api.engineLog().then(
      (a) => (a.ok ? put(a.value, null) : put([], a.message)),
      () => put([], 'The log could not be read.')
    )
  }

  setSettings(patch: SettingsPatch): void {
    void this.run(this.api.setSettings(patch))
  }

  pickFolder(kind: FolderKind): Promise<Answer<string | null>> {
    return this.run(this.api.pickFolder(kind))
  }

  openLink(link: LinkId): void {
    void this.run(this.api.openLink(link))
  }

  setDropping(dropping: boolean): void {
    if (dropping !== this.state.dropping) this.set({ dropping })
  }

  // ---------- the source ----------

  private async before(): Promise<void> {
    this.player.pause()
    await this.saver.flush()
  }

  async open(): Promise<void> {
    await this.before()
    await this.run(this.api.openDialog())
  }

  async openDropped(file: File): Promise<void> {
    await this.before()
    const a = await this.run(this.api.openDropped(file))
    if (a.ok) this.go('upscale')
  }

  async openResult(id: string): Promise<void> {
    await this.before()
    const a = await this.run(this.api.openResultAsSource(id))
    if (a.ok) this.go('upscale')
  }

  /** Saves a copy of the project as a file to keep or pass on. */
  async saveFile(): Promise<void> {
    const { app, project, savingFile } = this.state
    if (!project || savingFile) return
    if (app.source?.looking) return this.info('The cuts are still being looked for. Save the file when that is done.')
    this.set({ savingFile: true })
    await this.before()
    const a = await this.run(this.api.saveProjectFile())
    this.set({ savingFile: false })
    if (!a.ok || !a.value) return
    const { name, photos, noted } = a.value
    this.info(`Saved as ${name}. It holds your setup with all names, words and photos, and the name and date of the video, not the video itself.${photos > 0 ? ' Share it only with people who may see the photos.' : ''}`)
    if (noted.length > 0) this.error(`The notes in ${noted.join(', ')} could not be taken out. They can say where the photo was taken. Save a new copy of the photo in another program and use that one before you share the file.`)
  }

  async close(): Promise<void> {
    await this.before()
    await this.run(this.api.closeSource())
  }

  /** The window is going away. */
  leave(): void {
    void this.saver.flush()
  }

  /** Asks for the pictures of the shot strip that are not there yet. */
  private wantThumbs(): void {
    const { project, app } = this.state
    if (!app.source || app.source.info.kind !== 'video' || !project?.cuts) return
    const shots = shotList(project, app.source.info)
    if (shots.length > 1) void this.loadThumbs(shots.map(pictureFrame))
  }

  private async loadThumbs(frames: number[]): Promise<void> {
    // Another set is there for another file, and when the frames got other numbers: then nobody wants these pictures any more.
    const { asked } = this
    const missing = frames.filter((f) => !asked.has(f))
    missing.forEach((f) => asked.add(f))
    for (let at = 0; at < missing.length; at += THUMBS_AT_ONCE) {
      const group = missing.slice(at, at + THUMBS_AT_ONCE)
      const answer = await this.api.thumbs(group, THUMB_WIDTH).catch(() => null)
      if (asked !== this.asked) return
      const got = answer?.ok ? answer.value : []
      this.set({ thumbs: { ...this.state.thumbs, ...Object.fromEntries(group.map((f, i) => [f, got[i] ?? null])) } })
    }
  }

  // ---------- changing the project ----------

  private get file(): NonNullable<AppState['source']>['info'] | null {
    return this.state.app.source?.info ?? null
  }

  shots(): Shot[] {
    const { project } = this.state
    return project && this.file ? shotList(project, this.file) : []
  }

  /** The shot on the stage. */
  shotIndex(): number {
    return shotAt(this.shots(), this.player.getState().frame)
  }

  private put(project: Project, more: Partial<State> = {}): void {
    this.set({ project, canUndo: this.history.canUndo, canRedo: this.history.canRedo, ...more })
    this.saver.change(project)
    // The button that ends it is in the box, so it ends with the box, or when boxes do not count any more.
    const box = this.state.app.source?.following?.box
    if (box && (!boxOf(project, box) || !usesBoxes(project.mode))) this.stopFollowing()
  }

  /** A change of boxes or shots that can be taken back. */
  private edit(project: Project, tag: string | null, more: Partial<State> = {}): void {
    const old = this.state.project
    if (!old || project === old) return
    const choices = changedChoices(old, project)
    this.history.push({ ...snapshotOf(old), ...(choices && { choices }) }, tag, this.now())
    this.put(project, { outside: null, ...more })
  }

  /** What to do, size, speed and how it is saved. */
  choose(patch: Partial<Pick<Project, 'mode' | 'speed' | 'size' | 'how' | 'faithful'>>): void {
    const { project } = this.state
    if (!project) return
    this.put({ ...project, ...patch }, {
      ...(patch.mode && !usesBoxes(patch.mode) ? { boxId: null, adding: false } : {}),
      ...(patch.mode === 'hdr' || (patch.mode && takesSkin(patch.mode) && !project.skin.on) ? { skinLook: false } : {})
    })
  }

  /** What cannot stay on the screen with this project: a box that is gone or does not count, or the look at a skin that is off. */
  private fitting(project: Project): Partial<State> {
    const boxes = usesBoxes(project.mode)
    return {
      boxId: boxes ? (boxOf(project, this.state.boxId)?.id ?? null) : null,
      ...(boxes ? {} : { adding: false }),
      ...(project.mode === 'hdr' || (takesSkin(project.mode) && !project.skin.on) ? { skinLook: false } : {})
    }
  }

  private restore(step: Snapshot | null): void {
    const { project } = this.state
    if (!step || !project) return
    const { choices, ...s } = step
    // Steps from before the cuts were found do not know them.
    const next = { ...project, ...s, ...choices, ...(s.cuts ? {} : { cuts: project.cuts, skipped: project.skipped }) }
    this.put(next, { followNote: null, ...this.fitting(next) })
    this.wantThumbs()
  }

  undo(): void {
    this.back(-1)
    if (this.state.project) this.restore(this.history.undo(snapshotOf(this.state.project), this.state.project))
  }

  redo(): void {
    this.back(1)
    if (this.state.project) this.restore(this.history.redo(snapshotOf(this.state.project), this.state.project))
  }

  private back(by: 1 | -1): void {
    const { outside } = this.state
    if (outside !== null && (by === 1 ? this.history.canRedo : this.history.canUndo)) this.set({ outside: outside + by })
  }

  private editShots(edit: Edit): void {
    if (!edit.ok) return this.info(edit.message)
    this.edit(edit.project, null)
    this.wantThumbs()
  }

  cutHere(): void {
    const { project, app } = this.state
    if (!project || !app.source || app.source.looking || app.source.info.kind !== 'video') return
    this.player.pause()
    this.editShots(cutAt(project, app.source.info.frames, this.player.getState().frame))
  }

  removeCut(): void {
    const { project, app } = this.state
    if (project && !app.source?.looking) this.editShots(joinWithBefore(project, this.shotIndex()))
  }

  toggleShot(start: number): void {
    if (this.state.project) this.edit(toggleShot(this.state.project, start), null)
  }

  async findCuts(): Promise<void> {
    await this.saver.flush()
    await this.run(this.api.findCuts())
  }

  // ---------- boxes ----------

  chooseBox(id: string | null): void {
    if (id !== this.state.boxId || this.state.adding) this.set({ boxId: id, adding: false, ...(id ? { skinLook: false } : {}) })
  }

  /** Chooses a box from the list: the stage goes to its shot when another one is shown. */
  showBox(id: string): void {
    const box = boxOf(this.state.project, id)
    if (!box) return
    const shots = this.shots()
    if (shotOfBox(box, shots) !== this.shotIndex()) this.player.seek(keyFrames(box)[0] ?? 0)
    this.chooseBox(id)
  }

  arm(adding: boolean): void {
    const { project } = this.state
    if (!project || !usesBoxes(project.mode)) return
    if (adding) this.player.pause()
    this.set({ adding, skinLook: false, boxId: adding ? null : this.state.boxId })
  }

  /** "Add box" was pressed. Nobody can point into the picture with the keyboard, so then the box is made at once. */
  pressAdd(byKeyboard: boolean): void {
    if (byKeyboard && !this.state.adding) this.addBoxInMiddle()
    else this.arm(!this.state.adding)
  }

  /** A box in the middle of the picture, or beside the one that is there already. */
  addBoxInMiddle(): void {
    const { project } = this.state
    const { file } = this
    if (!project || !file) return
    const { frame } = this.player.getState()
    const shots = this.shots()
    const index = shotAt(shots, frame)
    const taken = boxesIn(project, shots, index).map((b) => shownMiddle(file, centreAt(b, frame, shots[index] as Shot), b.size))
    const step = file.width / 24
    let at: [number, number] = [file.width / 2, file.height / 2]
    while (at[0] < file.width * 0.85 && taken.some(([x, y]) => Math.hypot(x - at[0], y - at[1]) < step / 2)) at = [at[0] + step, at[1]]
    this.addBoxAt(at)
  }

  private full(project: Project): boolean {
    if (project.boxes.length < MAX_BOXES) return false
    this.info(FULL)
    return true
  }

  addBoxAt(centre: [number, number]): void {
    const { project } = this.state
    if (!project || !this.file || !usesBoxes(project.mode) || this.full(project)) return
    this.player.pause()
    const made = addBox(project, this.file, this.player.getState().frame, centre)
    this.edit(made.project, null, { boxId: made.id, adding: false, skinLook: false })
  }

  patchBox(id: string, patch: Partial<Pick<Box, 'name' | 'text' | 'photo' | 'size' | 'trust'>>, tag: string = `${Object.keys(patch).join()}:${id}`): void {
    const { project } = this.state
    if (!project || !this.file) return
    this.edit(patchBox(project, id, patch.size === undefined ? patch : { ...patch, size: clampBox(patch.size, this.file) }), tag)
  }

  moveBox(id: string, centre: [number, number], tag: string | null): void {
    const { project } = this.state
    const box = boxOf(project, id)
    const shots = this.shots()
    if (project && box && this.file) this.edit(placeBox(project, this.file, id, this.player.getState().frame, centre, shots[shotOfBox(box, shots)]), tag)
  }

  /** The chosen box while its shot is on the stage. In another shot it stays chosen, but the keys do not touch it. */
  boxOnStage(): Box | null {
    const box = boxOf(this.state.project, this.state.boxId)
    return box && this.state.project && usesBoxes(this.state.project.mode) && shotOfBox(box, this.shots()) === this.shotIndex() ? box : null
  }

  nudgeBox(dx: number, dy: number, far: boolean): void {
    const box = this.boxOnStage()
    const shots = this.shots()
    const shot = box ? shots[shotOfBox(box, shots)] : undefined
    if (!box || !shot || !this.file) return
    this.player.pause()
    const [x, y] = centreAt(box, this.player.getState().frame, shot)
    const step = nudgeStep(this.file, far)
    this.moveBox(box.id, [x + dx * step, y + dy * step], `nudge:${box.id}`)
  }

  setMoves(id: string, moves: boolean): void {
    const { project } = this.state
    const box = boxOf(project, id)
    const shots = this.shots()
    const shot = box ? shots[shotOfBox(box, shots)] : undefined
    if (project && shot) this.edit(setMoves(project, id, moves, this.player.getState().frame, shot), null)
  }

  /** One place for the whole shot again, where the box is now. It goes on following. */
  keepPlace(id: string): void {
    const { project } = this.state
    const box = boxOf(project, id)
    const shots = this.shots()
    const shot = box ? shots[shotOfBox(box, shots)] : undefined
    const { frame } = this.player.getState()
    if (project && shot) this.edit(setMoves(setMoves(project, id, false, frame, shot), id, true, frame, shot), null)
  }

  /** The box goes with the face that is in it on the frame that is shown, through its whole shot. */
  async followFace(id: string): Promise<void> {
    this.player.pause()
    const a = await this.track(id, this.player.getState().frame, null)
    if (a.ok) {
      if (this.boxOnStage()?.id !== id) this.info(a.value) // the note is in the box, which is closed
    } else if (a.tone) this.toast(a.tone, a.message)
  }

  /** There while a face is being followed, another one each time. Main tells it too, but with a little delay. */
  private tracking: object | null = null

  private async track(id: string, frame: number, tag: string | null, more: Partial<State> = {}): Promise<Tracked> {
    const no = (message: string, tone: Toast['tone'] | null = null): Tracked => ({ ok: false, message, tone })
    const gone = 'The box is not there any more.'
    const find = (): { box: Box; shot: Shot; is: string } | null => {
      const box = boxOf(this.state.project, id)
      const shots = this.shots()
      const shot = box && shots[shotOfBox(box, shots)]
      return box && shot ? { box, shot, is: JSON.stringify([this.file?.stamp, shot, box.keys, box.size, box.moves]) } : null
    }
    const old = find()
    if (!old || !this.file) return no(gone)
    const { box, shot } = old
    this.set({ followNote: null })
    const mine = (this.tracking = {})
    const a = await this.answerOf(this.api.followFace({ box: id, frame, shot: [shot.start, shot.end], centre: shownMiddle(this.file, centreAt(box, frame, shot), box.size), size: box.size }))
    const { project } = this.state
    if (this.tracking === mine) this.tracking = null
    if (!a.ok) return no(a.message, 'error')
    if (!a.value) return no('Following the face was cancelled, so the box was left as it is.')
    if (!project || !this.file) return no(gone)
    if (find()?.is !== old.is) return no('The box was changed meanwhile, so it was left as it is.', 'info')
    this.edit(followed(project, this.file, id, a.value), tag, more)
    const text = followText(a.value, box.size)
    this.set({ followNote: { box: id, text } })
    return { ok: true, value: text }
  }

  stopFollowing(): void {
    void this.run(this.api.stopFollowing())
  }

  dropKey(id: string, frame: number): void {
    if (this.state.project) this.edit(dropKey(this.state.project, id, frame), null)
  }

  copyBox(id: string, to: number): void {
    const { project } = this.state
    const box = boxOf(project, id)
    const shots = this.shots()
    const from = box ? shots[shotOfBox(box, shots)] : undefined
    const target = shots[to]
    if (!project || !box || !from || !target || this.full(project)) return
    const made = copyBox(project, id, from, target)
    if (!made) return
    this.edit(made.project, null)
    this.info(`${box.name || 'The box'} is now in shot ${to + 1} too.`)
  }

  removeBox(id: string): void {
    if (this.state.project) this.edit(removeBox(this.state.project, id), null, { boxId: this.state.boxId === id ? null : this.state.boxId })
  }

  pickPhoto(id: string): Promise<void> {
    return this.takePhoto(id, () => this.api.pickPhoto())
  }

  dropPhoto(id: string, file: File): Promise<void> {
    return this.takePhoto(id, () => this.api.dropPhoto(file))
  }

  private takePhoto(id: string, ask: () => Promise<Answer<Photo | null>>): Promise<void> {
    return this.withPhoto(ask, (photo) => this.patchBox(id, { photo }))
  }

  private async withPhoto(ask: () => Promise<Answer<Photo | null>>, use: (photo: Photo) => void): Promise<void> {
    const { projects } = this
    const a = await this.run(ask())
    // Another file or project can be open by now, and its first box has the same id.
    if (a.ok && a.value && this.projects === projects) use(a.value)
  }

  // ---------- TaoMate ----------

  patchTaomate(patch: Partial<Taomate>, tag: string | null = `taomate:${Object.keys(patch).join()}`): void {
    const { project } = this.state
    if (project) this.edit({ ...project, taomate: { ...project.taomate, ...patch } }, tag)
  }

  private get taomatePhotos(): TaomatePhoto[] {
    return this.state.project?.taomate.photos ?? []
  }

  pickTaomatePhoto(): Promise<void> {
    return this.withPhoto(() => this.api.pickPhoto(), (photo) => this.addTaomatePhoto(photo))
  }

  dropTaomatePhoto(file: File): Promise<void> {
    return this.withPhoto(() => this.api.dropPhoto(file), (photo) => this.addTaomatePhoto(photo))
  }

  /** Another photo in the place of one, which keeps its words and its shot. */
  replaceTaomatePhoto(id: string, file: File): Promise<void> {
    return this.withPhoto(() => this.api.dropPhoto(file), (photo) => this.patchTaomate({ photos: this.taomatePhotos.map((p) => (p.id === id ? { ...p, photo } : p)) }, null))
  }

  private addTaomatePhoto(photo: Photo, text = ''): void {
    const photos = this.taomatePhotos
    if (photos.length >= MAX_TAOMATE_PHOTOS) return this.info(`TaoMate takes ${MAX_TAOMATE_PHOTOS} photos at most. Remove one first.`)
    let number = photos.length + 1
    while (photos.some((p) => p.id === `t${number}`)) number++
    this.patchTaomate({ photos: [...photos, { id: `t${number}`, photo, text, shot: null }] }, null)
  }

  patchTaomatePhoto(id: string, patch: Partial<Pick<TaomatePhoto, 'text' | 'shot'>>): void {
    this.patchTaomate({ photos: this.taomatePhotos.map((p) => (p.id === id ? { ...p, ...patch } : p)) }, `taomate:${Object.keys(patch).join()}:${id}`)
  }

  removeTaomatePhoto(id: string): void {
    this.patchTaomate({ photos: this.taomatePhotos.filter((p) => p.id !== id) }, null)
  }

  // ---------- remembered people and things ----------

  /** Puts a copy of the entry into the box: what is done to either later does not touch the other. */
  useKnown(id: string, { name, text, photo }: Known): void {
    const { project } = this.state
    if (project) this.edit(patchBox(project, id, { name, text, photo }), null)
  }

  /** TaoMate has no name for a photo, so an entry without words gives its name. */
  addKnownPhoto({ name, text, photo }: Known): void {
    if (photo) this.addTaomatePhoto(photo, (text || name).slice(0, MAX_TAOMATE_TEXT))
  }

  async remember(given: Pick<Known, 'kind' | 'name' | 'text' | 'photo'>, agreed: boolean, replace: string | null): Promise<void> {
    const a = await this.run(this.api.remember(given, agreed, replace))
    if (!a.ok) return
    if (this.state.dialog?.kind === 'remember') this.set({ dialog: null })
    this.info(`${given.name.trim()} is remembered. You can use it in other videos too.`)
  }

  /** everywhere: its photo also leaves the videos, and no undo step may bring it back. */
  async forget(id: string, everywhere: boolean): Promise<void> {
    await this.saver.flush()
    const a = await this.run(this.api.forget(id, everywhere))
    const gone = a.ok ? a.value : []
    if (gone.length > 0) {
      this.history.map((step) => withoutPhoto(step, gone))
      const { project } = this.state
      const without = project && withoutPhoto(project, gone)
      if (without && without !== project) this.put(without)
    }
    if (this.state.dialog?.kind === 'forget') this.set({ dialog: { kind: 'settings' } })
  }

  async forgetEverything(): Promise<void> {
    await this.before()
    const a = await this.run(this.api.forgetEverything())
    // Main forgets the talk. What was not sent yet, and a sentence with names of boxes, are only here.
    this.draft = ''
    this.drafts++
    this.outsideSaid = null
    if (this.state.dialog?.kind === 'forget-all') this.set({ dialog: a.ok ? null : { kind: 'settings' } })
    if (a.ok) this.info('The remembered people and things, the photos and the setups of your videos were removed.')
  }

  // ---------- Real skin ----------

  patchSkin(patch: Partial<Skin>, tag: string | null = `skin:${Object.keys(patch).join()}`): void {
    const { project } = this.state
    if (project) this.edit({ ...project, skin: { ...project.skin, ...patch } }, tag, patch.on === false ? { skinLook: false } : {})
  }

  lookAtSkin(on: boolean): void {
    if (on) this.player.pause()
    this.set({ skinLook: on, ...(on ? { adding: false, boxId: null } : {}) })
  }

  // ---------- rendering ----------

  /** Start. Asks for the license of the models first when the person has not agreed yet, and goes on by itself after that. */
  async start(agreed = false): Promise<void> {
    const { app, project, starting } = this.state
    if (starting) return
    const check = startCheck(app, project)
    if (!check.ok) return this.info(check.reason)
    const licence = project && !agreed ? licenceToAgree(app, project.mode) : null
    if (licence) return this.set({ dialog: licence === 'h3' ? { kind: 'h3', busy: false } : { kind: 'license', which: 'ltx', busy: false } })
    this.player.pause()
    this.set({ starting: true, closedJob: app.job?.id ?? null })
    await this.saver.flush()
    await this.run(this.api.start())
    this.set({ starting: false })
  }

  async stop(force: boolean): Promise<void> {
    const job = this.state.app.job
    if (!job) return
    if (!force) this.set({ stopAsked: { job: job.id, at: this.now() } })
    const a = await this.run(this.api.stop(force))
    if (!a.ok && !force) this.set({ stopAsked: null })
  }

  closeJob(): void {
    this.set({ closedJob: this.state.app.job?.id ?? null })
  }

  compare(id: string): void {
    this.player.pause()
    this.set({ page: 'results', resultId: id })
  }

  backToResults(): void {
    this.set({ resultId: null })
  }

  async removeResult(id: string, toBin: boolean): Promise<void> {
    this.set({ dialog: null })
    const a = await this.run(this.api.removeResult(id, toBin))
    if (a.ok && this.state.resultId === id) this.set({ resultId: null })
  }

  // ---------- the engine ----------

  async install(agreed = false): Promise<void> {
    const { app } = this.state
    if (!agreed && app.settings.licences.wangp !== LICENCES.wangp) return this.set({ dialog: { kind: 'license', which: 'wangp', busy: false } })
    await this.run(this.api.install())
  }

  /** "I agree": keeps it, then goes on with what was waiting for it. */
  async agree(which: 'ltx' | 'wangp'): Promise<void> {
    this.set({ dialog: { kind: 'license', which, busy: true } })
    const a = await this.run(this.api.agree(which))
    this.set({ dialog: a.ok ? null : { kind: 'license', which, busy: false } })
    if (!a.ok) return
    if (which === 'ltx') await this.start(true)
    else await this.install(true)
  }

  async agreeH3(basis: H3Basis): Promise<void> {
    this.set({ dialog: { kind: 'h3', busy: true } })
    const a = await this.run(this.api.agreeH3(basis))
    this.set({ dialog: a.ok ? null : { kind: 'h3', busy: false } })
    if (a.ok && this.state.project?.mode === 'taomate') await this.start(true)
  }

  // ---------- the helper ----------

  /** What is being written to the helper. It stays when the panel or the page is closed. */
  draft = ''
  /** Goes up when the words in the field of an open panel have to go too. */
  drafts = 0
  /** The panel was opened by hand, so the keyboard goes there. It does not when it only comes back with its page. */
  helperAsked = false
  /** The sentence about the last change from outside. The command line can come after the helper, and then the newest change in the talk is
   *  not the one that Undo takes back. */
  outsideSaid: string | null = null

  showHelper(open: boolean): void {
    this.helperAsked = open
    this.set({ helperOpen: open })
  }

  /** Asks main for something of the helper. Gives the sentence when it did not work, to be shown in the panel. */
  async askHelper(call: (api: Api) => Promise<Answer>): Promise<string | null> {
    const a = await this.answerOf(call(this.api))
    await this.freshen()
    return a.ok ? null : a.message
  }

  // ---------- commands from outside ----------

  /** The mouse holds a box. What comes from outside waits until it lets go, so that the two do not pull at the same thing. */
  private held: { over: Promise<void>; letGo: () => void } | null = null
  private steps = 0

  hold(on: boolean): void {
    if (on === (this.held !== null)) return
    if (this.held) {
      this.held.letGo()
      this.held = null
    } else {
      let letGo: () => void = () => undefined
      const over = new Promise<void>((resolve) => (letGo = resolve))
      this.held = { over, letGo }
    }
  }

  /** The keyboard is in the picture or in the fields of a box right now. Choosing another box would take it away. App.tsx knows. */
  handsOn: () => boolean = () => false

  /** Carries out a command of the command line or the helper (docs/commands.md). Main has the project before this answers. */
  async perform(command: Outside): Promise<Answer<ProjectView>> {
    try {
      await this.freshen()
      while (this.held) {
        await this.held.over
        await this.freshen()
      }
      const { app } = this.scene()
      if (command.only?.open !== undefined && command.only.open !== app.source?.turn) throw new Refused('Another file or project was opened meanwhile, so nothing was changed.')
      const { projects } = this
      const was = this.state.project
      const said = await this.carryOut(command)
      if (this.state.project !== was && command.cmd !== 'undo' && command.cmd !== 'redo') this.outsideSaid = said
      const saved = await this.handOver()
      if (!saved.ok) return saved
      await this.freshen()
      const scene = this.scene()
      if (this.projects !== projects) throw new Refused('Another file or project was opened meanwhile.')
      return { ok: true, value: { ...(said !== null && { said }), ...viewOf(scene, this.history.canUndo, this.history.canRedo, this.history.newest) } }
    } catch (e) {
      return { ok: false, message: e instanceof Refused ? e.message : BROKEN }
    }
  }

  private scene(): Scene {
    const { app, project } = this.state
    if (!app.source || !project) throw new Refused('No video or picture is open. Open one first.')
    return { app, project, info: app.source.info, frame: this.player.getState().frame }
  }

  /** Main gets the project, also when an earlier save did not work. */
  private handOver(): Promise<Answer> {
    if (this.saver.lost && this.state.project) this.saver.change(this.state.project)
    return this.saver.flush()
  }

  private async carryOut({ cmd, args }: Outside): Promise<string | null> {
    const scene = this.scene()
    if (cmd === 'show') return null
    if (cmd === 'undo' || cmd === 'redo') {
      if (!(cmd === 'undo' ? this.history.canUndo : this.history.canRedo)) return `Nothing changed: there is nothing to ${cmd}.`
      this[cmd]()
      return cmd === 'undo' ? 'The last change was taken back.' : 'The change that was taken back is there again.'
    }
    if (cmd === 'follow') {
      const { box, frame } = followFrom(scene, args)
      if (this.tracking) throw new Refused('Another face is being followed. Wait until that is done.')
      this.reveal(box.id, frame)
      const a = await this.track(box.id, frame, null, { outside: 0 })
      if (!a.ok) throw new Refused(a.message)
      return a.value
    }
    const step = STEPS[cmd]?.(scene, args)
    if (!step) throw new Refused(`The window cannot do ${cmd}.`)
    const tag = `command-${++this.steps}`
    this.edit(step.project, tag, { ...this.fitting(step.project), outside: 0 })
    this.wantThumbs()
    this.reveal(step.box, step.frame)
    if (cmd !== 'add-box' || !args.follow || !step.box || step.frame === undefined) return step.said
    // The box is made by now and stays, whatever becomes of the face.
    const problem = followProblem(scene) ?? (this.tracking ? 'Another face is being followed.' : null)
    const a = problem ? { ok: false as const, message: problem } : await this.track(step.box, step.frame, tag, { outside: 0 })
    return `${step.said} ${a.ok ? a.value : `It does not follow a face: ${a.message}`}`
  }

  /** Shows what was changed, as if the person had done it, but never under their hands. */
  private reveal(box: string | undefined, frame: number | undefined): void {
    if (this.state.adding || this.handsOn()) return
    if (frame !== undefined) this.player.seek(frame)
    if (box) this.showBox(box)
  }

  // ---------- keys ----------

  command(c: Command): void {
    switch (c.do) {
      case 'open':
        return void this.open()
      case 'save':
        return void this.saveFile()
      case 'start':
        return void this.start()
      case 'undo':
        return this.undo()
      case 'redo':
        return this.redo()
      case 'play':
        return this.player.toggle()
      case 'step':
        return this.player.step(c.frames)
      case 'nudge':
        return this.nudgeBox(c.dx, c.dy, c.far)
      case 'deselect':
        return this.state.skinLook ? this.lookAtSkin(false) : this.chooseBox(null)
      case 'removeBox': {
        const box = this.boxOnStage()
        return box ? this.removeBox(box.id) : undefined
      }
      case 'addBox':
        return this.arm(!this.state.adding)
      case 'placeBox':
        return this.addBoxInMiddle()
      case 'cut':
        return this.cutHere()
    }
  }
}
