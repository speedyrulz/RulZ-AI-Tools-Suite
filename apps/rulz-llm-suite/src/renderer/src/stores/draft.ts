// What is in the chat box and not sent yet. Kept here and not in the Composer: the app shows one page at a time, so going to
// another page (or opening a chat from the empty page) takes the Composer away.
import { create } from 'zustand'
import type { Attachment } from '@shared/types'

export const useDraft = create<{ text: string; attachments: Attachment[] }>(() => ({ text: '', attachments: [] }))
