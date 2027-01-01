import { beforeEach, describe, expect, it, vi } from 'vitest'
import { toast } from 'sonner'
import type { PhoneItem } from '../src/shared/phone'
import type { RecipeSummary } from '../src/shared/types'
import { EXTENDED_CLIP_NOTE, detailRows, isExtendedClip } from '../src/lib/gallery'
import { isVideoRecipe, modeOfTask, recipeLabelOf } from '../src/lib/video'
import { useCatalog } from '../src/stores/catalog'
import { useVideo } from '../src/stores/video'

// A clip made by extending another one (computer only): the phone lists it, shows it, plays it, but cannot redo it.
const CLIP = 'clip:' + 'a'.repeat(64)
const item = (values: PhoneItem['settings']['values']): PhoneItem =>
  ({
    id: 'x-1',
    kind: 'video',
    width: 1024,
    height: 576,
    createdAt: 1,
    jobId: 'x',
    batchId: 'b',
    family: 'minimax-h3-video',
    recipeLabel: 'MiniMax H3 video (extend a clip)',
    settings: { recipeId: 'minimax-h3-video-extend', recipeVersion: 1, variantId: 'default', values, models: {}, loras: [] },
    sentPrompt: 'the sailor waves',
    serverId: 's',
    serverName: 'Card',
    rating: 0,
    tags: [],
    video: { fps: 24, frames: 226, durationS: 226 / 24 },
    bytes: 10,
    mime: 'video/mp4'
  }) as PhoneItem

beforeEach(() => {
  vi.restoreAllMocks()
  useCatalog.setState({ recipes: [], loaded: true })
})

describe('an extended clip on the phone', () => {
  it('is recognised by the clip in its settings', () => {
    expect(isExtendedClip(item({ prompt: 'x', clip: CLIP }))).toBe(true)
    expect(isExtendedClip(item({ prompt: 'x' }))).toBe(false)
    expect(isExtendedClip(item({ prompt: 'x', clip: '' }))).toBe(false)
  })

  it('shows its rows without the clip reference, and the note says where it is made', () => {
    const rows = detailRows(item({ prompt: 'the sailor waves', seed: 7, width: 1024, height: 576, length: 141, clip: CLIP }))
    expect(rows.find((r) => r.label === 'Length')?.value).toBe('9.4 s, 226 frames at 24 fps')
    expect(JSON.stringify(rows)).not.toContain('clip:')
    expect(EXTENDED_CLIP_NOTE).toContain('on the computer')
  })

  it('shows the size of the file, which is larger than the settings for an upscaled clip', () => {
    const up = { ...item({ prompt: 'x', width: 1024, height: 576 }), width: 1920, height: 1088 }
    expect(detailRows(up).find((r) => r.label === 'Size')?.value).toBe('1920 x 1088')
  })

  it('shows as a video in the queue although the phone does not know its recipe', () => {
    expect(isVideoRecipe(undefined, 'minimax-h3-video-extend')).toBe(true)
    expect(recipeLabelOf(undefined, 'minimax-h3-video-extend')).toBe('MiniMax H3 video (extend a clip)')
    expect(isVideoRecipe({ task: 'text-to-image' }, 'krea2-turbo-t2i')).toBe(false)
  })

  it('the Video tab does not take its settings, with a plain message, even when the recipe is listed', () => {
    const error = vi.spyOn(toast, 'error').mockImplementation(() => 'id')
    const recipe = { id: 'minimax-h3-video-extend', version: 1, family: 'minimax-h3-video', label: 'x', task: 'extend-video', params: [], modelSlots: [], variants: [], sizes: [] } as unknown as RecipeSummary
    useCatalog.setState({ recipes: [recipe], loaded: true })
    expect(modeOfTask('extend-video')).toBeNull()
    expect(useVideo.getState().applyItem(item({ prompt: 'x', clip: CLIP }))).toBe(false)
    expect(error).toHaveBeenCalledWith(EXTENDED_CLIP_NOTE)
  })
})
