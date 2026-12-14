import type { CreateForm, VideoForm } from './forms'
import { prefStore } from './native'
import { createFormSaver } from './savedForms'

// The phone's two form savers (see createFormSaver): shared by the Create and Video stores and by "forget this computer",
// which must stop a save that is still waiting from bringing the forgotten computer's form back.
export const createSaver = createFormSaver<CreateForm>(prefStore, 'lastCreate')
export const videoSaver = createFormSaver<VideoForm>(prefStore, 'lastVideo')
