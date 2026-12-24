// What the window and the main process agree on for Word, Excel and PowerPoint files attached to a chat.

/** The extensions read as Office files. The old formats are here too, so the reader can say why it cannot read them. */
const OFFICE_EXTENSIONS = new Set(['docx', 'docm', 'xlsx', 'xlsm', 'pptx', 'pptm', 'doc', 'xls', 'ppt'])

/** The MIME types of those, in lower case: used only for a name without an extension. */
const OFFICE_TYPES = new Set([
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  'application/vnd.ms-word.document.macroenabled.12',
  'application/vnd.ms-excel.sheet.macroenabled.12',
  'application/vnd.ms-powerpoint.presentation.macroenabled.12',
  'application/msword',
  'application/vnd.ms-excel',
  'application/vnd.ms-powerpoint'
])

/**
 * A Word, Excel or PowerPoint file. The extension decides: Windows with Excel reports a .csv as
 * application/vnd.ms-excel. The type counts only when the name has no extension.
 */
export function isOfficeFile(file: { name: string; type: string }): boolean {
  const dot = file.name.lastIndexOf('.')
  if (dot >= 0) return OFFICE_EXTENSIONS.has(file.name.slice(dot + 1).toLowerCase())
  return OFFICE_TYPES.has(file.type.toLowerCase())
}

/** The text of an attached Office file, or why there is none. */
export type OfficeAttachmentResult =
  | {
      ok: true
      /** A header line and the text, ready to go into a message. */
      text: string
      /** The text stops before the end of the file. */
      cut: boolean
    }
  | { ok: false; error: string }
