package dev.rulz.comfyremote

import androidx.collection.LruCache
import java.util.concurrent.ConcurrentSkipListSet
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.withContext

/**
 * Pictures from the server, kept in the sizes they are shown in. The server does not scale them, so
 * every size of a picture is the same full download: one that is running is shared by everybody who
 * waits for it, and a smaller size is made from a larger one that is still there.
 *
 * [P] is the decoded picture. [ImageLoader] fills in Android's; the rules here run without a phone.
 */
class PictureStore<P : Any>(
    /**
     * Bounded by the memory the pictures take, not by how many there are: a thumbnail is a few
     * hundred kilobytes, but one result opened in the viewer can be tens of megabytes, and a
     * count would let a long look through the viewer keep gigabytes alive.
     */
    maxKilobytes: Int,
    private val fetch: suspend (url: String) -> ByteArray,
    /** Null when the bytes are not a picture. */
    private val decode: (bytes: ByteArray, maxPx: Int) -> P?,
    /** The size [decode] would give, made from a picture that was decoded larger. */
    private val shrink: (picture: P, maxPx: Int) -> P,
    kilobytes: (P) -> Int,
) {
    private data class Key(val url: String, val maxPx: Int)

    private class Download(val bytes: Deferred<ByteArray>) {
        var waiting = 0
    }

    private val cache =
        object : LruCache<Key, P>(maxKilobytes) {
            override fun sizeOf(key: Key, value: P): Int = kilobytes(value).coerceAtLeast(1)
        }

    /** Every size asked for so far; the app uses five. */
    private val sizes = ConcurrentSkipListSet<Int>()

    /** Downloads belong to the store, so a tile that scrolls away does not take the picture from another view. */
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val running = HashMap<String, Download>()

    fun cached(url: String, maxPx: Int): P? = cache[Key(url, maxPx)]

    /** The picture at [maxPx], or null when it cannot be fetched or is not a picture. */
    suspend fun load(url: String, maxPx: Int): P? {
        cached(url, maxPx)?.let { return it }
        return orNull {
            val larger = sizes.tailSet(maxPx, false).firstNotNullOfOrNull { cached(url, it) }
            if (larger != null) return@orNull keep(url, maxPx) { shrink(larger, maxPx) }
            val bytes = download(url)
            // One frame of an animation is not kept: [animation] would take the file for a still picture.
            if (isAnimated(bytes)) withContext(Dispatchers.Default) { decode(bytes, maxPx) }
            else keep(url, maxPx) { decode(bytes, maxPx) }
        }
    }

    /**
     * The file's bytes when it is an animation, which is played from them. A still picture gives
     * null, and is kept as if it had been loaded at [maxPx], so showing it does not fetch it again.
     */
    suspend fun animation(url: String, maxPx: Int): ByteArray? {
        if (cached(url, maxPx) != null) return null
        return orNull {
            val bytes = download(url)
            if (isAnimated(bytes)) return@orNull bytes
            keep(url, maxPx) { decode(bytes, maxPx) }
            null
        }
    }

    private suspend fun keep(url: String, maxPx: Int, make: () -> P?): P? {
        val picture = withContext(Dispatchers.Default) { make() } ?: return null
        sizes += maxPx
        cache.put(Key(url, maxPx), picture)
        return picture
    }

    /** Joins the download of [url] that is running, or starts it. It is given up when nobody waits for it any more. */
    private suspend fun download(url: String): ByteArray {
        val download =
            synchronized(running) {
                running.getOrPut(url) { Download(scope.async { fetch(url) }) }.also { it.waiting++ }
            }
        try {
            return download.bytes.await()
        } finally {
            synchronized(running) {
                if (--download.waiting == 0) {
                    running.remove(url)
                    download.bytes.cancel()
                }
            }
        }
    }

    private suspend fun <T> orNull(block: suspend () -> T?): T? =
        try {
            block()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            null
        }
}

/**
 * Whether an image file holds more than one frame, read from its structure without decoding it.
 * Knows WebP and GIF, the two kinds the app plays; anything else is a still picture.
 */
internal fun isAnimated(bytes: ByteArray): Boolean {
    fun at(index: Int): Int = if (index in bytes.indices) bytes[index].toInt() and 0xFF else 0
    fun isText(index: Int, text: String): Boolean = text.indices.all { at(index + it) == text[it].code }
    var frames = 0
    if (isText(0, "RIFF") && isText(8, "WEBP")) {
        // Only the extended format can be animated, and says so in a flag. Then one ANMF chunk per frame.
        if (!isText(12, "VP8X") || at(20) and 0x02 == 0) return false
        var pos = 12L
        while (pos + 8 <= bytes.size) {
            val chunk = pos.toInt()
            if (isText(chunk, "ANMF") && ++frames > 1) return true
            val length = at(chunk + 4).toLong() or (at(chunk + 5).toLong() shl 8) or (at(chunk + 6).toLong() shl 16) or (at(chunk + 7).toLong() shl 24)
            pos += 8 + length + (length and 1)
        }
        return false
    }
    if (isText(0, "GIF8")) {
        fun colors(flags: Int): Int = if (flags and 0x80 != 0) 3 shl ((flags and 0x07) + 1) else 0
        var pos = 13 + colors(at(10))
        while (pos < bytes.size) {
            when (at(pos)) {
                0x21 -> pos += 2 // an extension: its label, then data
                0x2C -> { // a frame: its place and colours, one byte about the packing, then data
                    if (++frames > 1) return true
                    pos += 11 + colors(at(pos + 9))
                }
                else -> return false
            }
            // Data comes in blocks of up to 255 bytes, each after its length; an empty one ends it.
            while (at(pos) != 0) pos += at(pos) + 1
            pos++
        }
    }
    return false
}
