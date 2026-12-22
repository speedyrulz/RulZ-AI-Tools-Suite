// What kind of thing a file is, from its name: this picks its icon and whether it gets a thumbnail.

export type FileKind = 'folder' | 'picture' | 'video' | 'sound' | 'text' | 'code' | 'archive' | 'program' | 'model' | 'other'

const EXT: Record<Exclude<FileKind, 'folder' | 'other'>, string[]> = {
  picture: ['png', 'jpg', 'jpeg', 'jfif', 'gif', 'bmp', 'webp', 'avif', 'tif', 'tiff', 'ico', 'svg', 'heic', 'heif', 'psd', 'raw', 'dng'],
  video: ['mp4', 'mkv', 'mov', 'avi', 'webm', 'wmv', 'm4v', 'flv', 'mpg', 'mpeg'],
  sound: ['mp3', 'wav', 'flac', 'ogg', 'oga', 'm4a', 'aac', 'wma', 'opus', 'mid', 'midi'],
  text: ['txt', 'md', 'rtf', 'log', 'doc', 'docx', 'pdf', 'odt', 'csv', 'tsv', 'ini', 'cfg', 'xls', 'xlsx', 'ppt', 'pptx'],
  code: ['js', 'mjs', 'cjs', 'jsx', 'tsx', 'py', 'json', 'jsonc', 'yaml', 'yml', 'toml', 'xml', 'html', 'htm', 'css', 'scss', 'c', 'h', 'cpp', 'hpp', 'cs', 'java', 'rs', 'ts', 'go', 'rb', 'php', 'sh', 'ps1', 'bat', 'cmd', 'sql', 'lua', 'vue', 'swift', 'kt'],
  archive: ['zip', '7z', 'rar', 'tar', 'gz', 'tgz', 'bz2', 'xz', 'zst', 'cab', 'iso'],
  program: ['exe', 'msi', 'dll', 'lnk', 'appx', 'msix', 'com', 'scr', 'sys'],
  model: ['safetensors', 'gguf', 'ckpt', 'pt', 'pth', 'onnx']
}

const BY_EXT = new Map<string, FileKind>()
for (const [kind, list] of Object.entries(EXT)) for (const e of list) BY_EXT.set(e, kind as FileKind)

export function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot <= 0 || dot === name.length - 1 ? '' : name.slice(dot + 1).toLowerCase()
}

export function fileKind(name: string, isFolder: boolean): FileKind {
  if (isFolder) return 'folder'
  return BY_EXT.get(extensionOf(name)) ?? 'other'
}

/** Pictures and videos get a thumbnail from Windows. */
export function hasThumbnail(kind: FileKind): boolean {
  return kind === 'picture' || kind === 'video'
}
