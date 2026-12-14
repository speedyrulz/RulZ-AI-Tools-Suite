package dev.rulz.comfy.client

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertIs

/** Frames are built exactly the way ComfyUI 0.45 `server.py` packs them. */
class BinaryFramesTest {
    private fun u32(v: Int) = ByteBuffer.allocate(4).putInt(v).array()
    private fun frame(vararg parts: ByteArray) = ByteArrayOutputStream().apply { parts.forEach { write(it) } }.toByteArray()
    private val jpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2, 3, 0xFF.toByte(), 0xD9.toByte())

    @Test fun legacyPreviewJpeg() {
        val f = BinaryFrames.decode(frame(u32(1), u32(1), jpeg))
        assertIs<BinaryFrame.Preview>(f)
        assertEquals("image/jpeg", f.mimeType)
        assertContentEquals(jpeg, f.image)
        assertEquals(null, f.promptId)
    }

    @Test fun legacyPreviewPng() {
        val f = BinaryFrames.decode(frame(u32(1), u32(2), jpeg))
        assertIs<BinaryFrame.Preview>(f)
        assertEquals("image/png", f.mimeType)
    }

    @Test fun previewWithMetadata() {
        val meta = """{"node_id":"7:3","display_node_id":"7","parent_node_id":"7","real_node_id":"3",
            |"prompt_id":"d5031369-071f-427b-968e-803b1425a976","image_type":"image/jpeg"}""".trimMargin()
            .toByteArray()
        val f = BinaryFrames.decode(frame(u32(4), u32(meta.size), meta, jpeg))
        assertIs<BinaryFrame.Preview>(f)
        assertEquals("d5031369-071f-427b-968e-803b1425a976", f.promptId)
        assertEquals("7:3", f.nodeId)
        assertEquals("7", f.displayNodeId)
        assertContentEquals(jpeg, f.image)
    }

    @Test fun textFrame() {
        val node = "12".toByteArray()
        val f = BinaryFrames.decode(frame(u32(3), u32(node.size), node, "hello ünicode".toByteArray()))
        assertEquals(BinaryFrame.Text("12", "hello ünicode"), f)
    }

    @Test fun truncatedAndUnknownFramesDoNotThrow() {
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(byteArrayOf(0, 0)))
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(frame(u32(4), u32(999), jpeg)))
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(frame(u32(2), jpeg)))
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(frame(u32(77))))
    }

    @Test fun aLengthNearTheIntLimitDoesNotWrapAroundTheBoundsCheck() {
        // 8 + Int.MAX_VALUE is negative; compared that way it would pass and the copy would throw.
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(frame(u32(4), u32(Int.MAX_VALUE), jpeg)))
        assertIs<BinaryFrame.Unknown>(BinaryFrames.decode(frame(u32(3), u32(Int.MAX_VALUE - 3), jpeg)))
    }
}
