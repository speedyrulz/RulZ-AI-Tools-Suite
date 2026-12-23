// A Lucide icon for a kind of file. Muted; folders have their own tint. No Windows icons.
import type { LucideIcon } from 'lucide-react'
import { AppWindow, Box, File, FileArchive, FileCode, FileText, Film, Folder, Image as ImageIcon, Music } from 'lucide-react'
import type { FileKind } from './filekind'

const ICONS: Record<FileKind, LucideIcon> = {
  folder: Folder, picture: ImageIcon, video: Film, sound: Music, text: FileText, code: FileCode, archive: FileArchive, program: AppWindow, model: Box, other: File
}

export function FileIcon(props: { kind: FileKind; size?: number }): React.JSX.Element {
  const Icon = ICONS[props.kind]
  const size = props.size
  return <Icon className={`rz-icon fm-fileicon fm-fileicon--${props.kind}`} aria-hidden style={size ? { width: size, height: size } : undefined} />
}
