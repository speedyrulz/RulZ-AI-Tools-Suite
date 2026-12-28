package dev.rulz.comfyremote

import java.io.IOException
import java.util.Base64
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

class PictureStoreTest {
    private data class Picture(val px: Int, val from: String)

    private val fetched = CopyOnWriteArrayList<String>()
    private val decoded = CopyOnWriteArrayList<Int>()
    /** Downloads wait here while it is not completed. */
    private var gate = CompletableDeferred(Unit)
    private var file: () -> ByteArray = { STILL }
    private val givenUp = CompletableDeferred<String>()

    private val store =
        PictureStore(
            maxKilobytes = 10,
            fetch = { url ->
                fetched += url
                try {
                    gate.await()
                } catch (e: CancellationException) {
                    givenUp.complete(url)
                    throw e
                }
                file()
            },
            decode = { _, px ->
                decoded += px
                Picture(px, "the file")
            },
            shrink = { picture, px -> Picture(px, "the ${picture.px} one") },
            kilobytes = { picture: Picture -> if (picture.px > 1000) 4 else 1 },
        )

    /** Runs until it waits for the download, so the next one is certain to find that download under way. */
    private fun CoroutineScope.loading(px: Int, url: String = "a"): Deferred<Picture?> = async(start = CoroutineStart.UNDISPATCHED) { store.load(url, px) }

    @Test
    fun sizesAskedForAtTheSameTimeShareOneDownload() = runBlocking {
        gate = CompletableDeferred()
        val card = loading(1024)
        val tile = loading(256)
        val other = loading(256, "b")
        gate.complete(Unit)
        assertEquals(Picture(1024, "the file"), card.await())
        assertEquals(Picture(256, "the file"), tile.await())
        assertNotNull(other.await())
        assertEquals(listOf("a", "b"), fetched.sorted())
    }

    @Test
    fun aSmallerSizeIsMadeFromALargerOneThatIsKept() = runBlocking {
        store.load("a", 1024)
        store.load("a", 256)
        // From the smallest that is large enough, not from the largest.
        assertEquals(Picture(192, "the 256 one"), store.load("a", 192))
        assertEquals(1, fetched.size)
        // Kept in its own size, so a small tile does not hold on to the large picture.
        assertEquals(Picture(192, "the 256 one"), store.cached("a", 192))

        assertEquals(Picture(2048, "the file"), store.load("a", 2048), "a larger size needs the file again")
        assertEquals(listOf("a", "a"), fetched.toList())
        assertEquals(Picture(256, "the file"), store.load("b", 256), "another picture")
    }

    @Test
    fun aTileThatScrollsAwayLeavesTheDownloadToTheOthers() = runBlocking {
        gate = CompletableDeferred()
        val tile = loading(256)
        val card = loading(1024)
        tile.cancelAndJoin()
        gate.complete(Unit)
        assertEquals(Picture(1024, "the file"), card.await())
        assertEquals(1, fetched.size)
        assertFalse(givenUp.isCompleted)
    }

    @Test
    fun aDownloadNobodyWaitsForIsGivenUpAndStartsAgainWhenAskedFor() = runBlocking {
        gate = CompletableDeferred()
        val card = loading(1024)
        val tile = loading(256)
        card.cancelAndJoin()
        tile.cancelAndJoin()
        assertEquals("a", withTimeout(20_000) { givenUp.await() })
        assertTrue(card.isCancelled, "a cancelled caller sees that, not a picture that could not be loaded")

        gate = CompletableDeferred(Unit)
        assertEquals(Picture(256, "the file"), store.load("a", 256))
        assertEquals(2, fetched.size)
    }

    @Test
    fun aFailedDownloadGivesNoPictureAndIsTriedAgain() = runBlocking {
        gate = CompletableDeferred()
        file = { throw IOException("offline") }
        val card = loading(1024)
        val tile = loading(256)
        gate.complete(Unit)
        assertNull(card.await())
        assertNull(tile.await())
        assertEquals(1, fetched.size)

        file = { STILL }
        assertEquals(Picture(256, "the file"), store.load("a", 256))
        assertEquals(2, fetched.size)
    }

    @Test
    fun whatIsKeptIsLimitedByItsSize() = runBlocking {
        val all = listOf("a", "b", "c")
        for (url in all) store.load(url, 2048) // 4 kilobytes each, of 10
        assertEquals(listOf("b", "c"), all.filter { store.cached(it, 2048) != null }, "the one not looked at for longest makes room")
    }

    /** What the viewer does with a WebP or GIF result: ask for the animation, and show the picture when there is none. */
    @Test
    fun aStillPictureIsFetchedAndDecodedOnceForTheViewer() = runBlocking {
        assertNull(store.animation("a", 2048))
        val shown = store.cached("a", 2048)
        assertNotNull(shown)
        assertSame(shown, store.load("a", 2048))
        // Opened again.
        assertNull(store.animation("a", 2048))
        assertSame(shown, store.load("a", 2048))
        assertEquals(1, fetched.size)
        assertEquals(listOf(2048), decoded.toList())
    }

    @Test
    fun anAnimationIsHandedOnAsItIs() = runBlocking {
        file = { ANIMATED }
        assertContentEquals(ANIMATED, store.animation("a", 2048))
        assertEquals(emptyList(), decoded.toList(), "nothing is decoded to find out that it moves")
        assertNull(store.cached("a", 2048))

        file = { throw IOException("offline") }
        assertNull(store.animation("a", 2048))
    }

    /** When the viewer gets no bytes it asks for the picture, and that one may arrive. */
    @Test
    fun anAnimationThatWasShownStillOnceMovesTheNextTime() = runBlocking {
        file = { throw IOException("offline") }
        assertNull(store.animation("a", 2048))
        file = { ANIMATED }
        assertEquals(Picture(2048, "the file"), store.load("a", 2048))
        assertContentEquals(ANIMATED, store.animation("a", 2048))
    }

    private companion object {
        val STILL: ByteArray = Base64.getDecoder().decode(AnimatedTest.WEBP_LOSSY)
        val ANIMATED: ByteArray = Base64.getDecoder().decode(AnimatedTest.WEBP_ANIMATED)
    }
}

/** The samples are 4 x 4 pixel files written by Pillow. */
class AnimatedTest {
    private fun bytes(sample: String): ByteArray = Base64.getDecoder().decode(sample)

    @Test
    fun filesWithMoreThanOneFrameAreAnimated() {
        assertTrue(isAnimated(bytes(WEBP_ANIMATED)))
        assertTrue(isAnimated(bytes(GIF_ANIMATED)))
    }

    @Test
    fun filesWithOneFrameAreNot() {
        assertFalse(isAnimated(bytes(WEBP_LOSSY)))
        assertFalse(isAnimated(bytes(WEBP_LOSSLESS)))
        assertFalse(isAnimated(bytes(WEBP_ALPHA)), "the extended format alone does not make it an animation")
        assertFalse(isAnimated(bytes(GIF_STILL)))
        // Marked as an animation, with a single frame: the second one is cut off (8 + 0x44 bytes).
        assertFalse(isAnimated(bytes(WEBP_ANIMATED).let { it.copyOf(it.size - 76) }))
    }

    @Test
    fun otherAndDamagedFilesAreNot() {
        assertFalse(isAnimated(ByteArray(0)))
        assertFalse(isAnimated("a PNG named .webp".toByteArray()))
        // Cut anywhere, it neither fails nor runs on; once the second frame has begun it counts.
        for (sample in listOf(WEBP_ANIMATED, GIF_ANIMATED)) {
            val whole = bytes(sample)
            val answers = whole.indices.map { isAnimated(whole.copyOf(it)) }
            assertEquals(answers.sorted(), answers)
        }
        // Sizes that point far outside the file.
        val huge = bytes(WEBP_ANIMATED).also { for (i in 16..19) it[i] = -1 }
        assertFalse(isAnimated(huge))
    }

    companion object {
        const val WEBP_LOSSY = "UklGRjgAAABXRUJQVlA4ICwAAACQAQCdASoEAAQAAsBMJaACdLoAA5gA/u5DH+5sc4twV/9tD/9aH/60P+lAAA=="
        const val WEBP_LOSSLESS = "UklGRhwAAABXRUJQVlA4TA8AAAAvA8AAAAcQ/Y/+ByKi/wEA"
        const val WEBP_ALPHA =
            "UklGRlwAAABXRUJQVlA4WAoAAAAQAAAAAwAAAwAAQUxQSAoAAAABB1CyiAhERP8DVlA4ICwAAACQAQCdASoEAAQAAsBMJaACdLoAA5gA/u5DH+5sc4twV/9tD/9aH/60P+lAAA=="
        const val WEBP_ANIMATED =
            "UklGRr4AAABXRUJQVlA4WAoAAAACAAAAAwAAAwAAQU5JTQYAAAAAAAAAAABBTk1GRgAAAAAAAAAAAAMAAAMAAGQAAAJWUDggLgAAADABAJ0BKgQABAACwEwloAADcAD+7kMf/8W/aP723j//" +
                "+2h//7aH//tof9KAAABBTk1GRAAAAAAAAAAAAAMAAAMAAGQAAABWUDggLAAAADQBAJ0BKgQABAAAAEwloAADcAD+9FEf//tof/+2h//7aH/Ud/6qp6/SsAAA"
        const val GIF_STILL = "R0lGODlhBAAEAIEAAP8AAAAAAAAAAAAAACH+D21hZGUgZm9yIGEgdGVzdAAsAAAAAAQABAAACAkAAQgcSLAggIAAOw=="
        const val GIF_ANIMATED =
            "R0lGODlhBAAEAIEAAP8AAAAAAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh/g9tYWRlIGZvciBhIHRlc3QAIfkEAAoAAAAsAAAAAAQABAAACAkAAQgcSLAggIAAIfkEAQoAAQAsAAAAAAQABACB" +
                "AAD/AAAAAAAAAAAACAkAAQgcSLAggIAAOw=="
    }
}
