package dev.rulz.comfyremote.ui

import kotlin.test.Test
import kotlin.test.assertEquals

/** A zoomed result can be dragged until its edge meets the edge of the view, and no further. */
class ZoomTest {
    // A square picture on a tall phone screen: fitted, it is as wide as the screen and 1080 high.
    private fun across(scale: Float) = panReach(1080f, 2200f, 1000f, 1000f, scale)

    private fun down(scale: Float) = panReach(2200f, 1080f, 1000f, 1000f, scale)

    @Test
    fun notZoomedItStaysWhereItIs() {
        assertEquals(0f, across(1f))
        assertEquals(0f, down(1f))
    }

    @Test
    fun theAxisItFillsMovesByHalfOfWhatTheZoomAdded() {
        assertEquals(540f, across(2f))
        assertEquals(1620f, across(4f))
    }

    @Test
    fun theAxisWithEmptySpaceMovesOnlyOnceThePictureIsLongerThanTheView() {
        assertEquals(0f, down(2f), "2160 high in a view of 2200: nothing to drag to")
        assertEquals(1060f, down(4f), "4320 high: (4320 - 2200) / 2")
    }

    @Test
    fun anUnknownPictureSizeIsTakenToFillTheView() {
        assertEquals(540f, panReach(1080f, 2200f, 0f, 0f, 2f))
        assertEquals(0f, panReach(0f, 0f, 0f, 0f, 3f))
    }
}
