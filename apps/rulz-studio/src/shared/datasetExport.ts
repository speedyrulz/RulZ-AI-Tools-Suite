// "Export for training" in the Gallery: pictures copied to a folder with a caption file next to each. Window only.

/** Most pictures of one export. */
export const DATASET_MAX = 1000

export interface DatasetOptions {
  /** A word or phrase left out of every caption, for example the trigger word typed in the prompt; '' = none. */
  removeWord: string
}

export interface DatasetPicture {
  id: string
  /** The prompt as typed, without the trigger words; null when the picture gets no caption file. */
  caption: string | null
  /** Why there is none: the prompt was an instruction (Edit with a prompt), or there is no prompt. */
  noCaption?: 'instruction' | 'no-prompt'
  /** The prompt may describe only the painted part. */
  inpaint?: true
  /** It was made from a picture that is no longer in the library: whether the prompt came from an edit cannot be told. */
  sourceGone?: true
  /** The file type cannot be cleaned of its embedded text (jpg, webp), so that stays in the copy. */
  keepsText?: true
}

export interface DatasetPreview {
  /** In the order of the ids, which is the order of the numbers. */
  pictures: DatasetPicture[]
  skipped: { id: string; reason: 'clip' | 'grid' | 'missing' }[]
}

export interface DatasetFolder {
  path: string
  /** The number the first picture gets: after everything numbered that is in the folder. */
  firstNumber: number
}

export interface DatasetRequest extends DatasetOptions {
  ids: string[]
  /** Leave the embedded text (prompt, models, LoRAs, workflow) in the copied PNG files. Off by default. */
  keepText: boolean
}

export interface DatasetResult {
  path: string
  /** File names of the pictures written. */
  written: string[]
  captions: number
  skipped: DatasetPreview['skipped']
  failed: { id: string; error: string }[]
}

export interface DatasetsApi {
  preview(ids: string[], options: DatasetOptions): Promise<DatasetPreview>
  /** Folder dialog; null when cancelled. The main process remembers the choice: `run` writes there and nowhere else. */
  chooseFolder(): Promise<DatasetFolder | null>
  run(request: DatasetRequest): Promise<DatasetResult>
  /** Opens the folder of the last run in Explorer. */
  openFolder(): Promise<void>
}
