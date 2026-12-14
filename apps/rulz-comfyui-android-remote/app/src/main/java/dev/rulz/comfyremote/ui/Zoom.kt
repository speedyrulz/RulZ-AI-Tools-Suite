package dev.rulz.comfyremote.ui

/**
 * How far a zoomed picture may be dragged along one axis, either way from the middle, before its
 * edge would come away from the edge of the view.
 *
 * [box] is the view's length on that axis and [otherBox] its length on the other one; [picture] and
 * [otherPicture] are the picture's own lengths the same way round. The picture is shown fitted
 * inside the view, so on one axis it is shorter than the view until the zoom makes up for that, and
 * until then it cannot be dragged along that axis at all. While the picture's size is not known
 * (0), it is taken to fill the view.
 */
internal fun panReach(box: Float, otherBox: Float, picture: Float, otherPicture: Float, scale: Float): Float {
    if (box <= 0f) return 0f
    val fitted =
        if (picture <= 0f || otherPicture <= 0f || otherBox <= 0f) box
        else picture * minOf(box / picture, otherBox / otherPicture)
    return ((fitted * scale - box) / 2f).coerceAtLeast(0f)
}
