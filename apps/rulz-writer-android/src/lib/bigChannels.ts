/** Requests whose answer can be a whole story, or a long part of one. (stores/projectUse.ts adds the one it sends.) */
export const BIG_CHANNELS: Set<string> = new Set([
  'adventure:get', 'adventure:exportMarkdown', 'novel:readFile', 'novel:readSnapshot',
  'guided:get', 'guided:scenes', 'guided:scene', 'guided:versionText', 'guided:replyText', 'guided:book', 'guided:bookText'
])
