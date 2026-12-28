package dev.rulz.comfyremote

import android.content.ContentResolver
import android.net.Uri
import android.provider.OpenableColumns
import android.webkit.MimeTypeMap
import kotlinx.coroutines.CancellationException

/** A file picked on the phone (photo picker or document picker). */
data class PickedFile(val uri: Uri, val name: String, val mimeType: String?, val size: Long = -1)

/** Reads files the user picked, for uploading them to the server. */
class PhoneFiles(private val resolver: ContentResolver) {
    fun describe(uri: Uri): PickedFile {
        val mime = resolver.getType(uri)
        var size = -1L
        val shown =
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
                if (!c.moveToFirst()) return@use null
                if (!c.isNull(1)) size = c.getLong(1)
                c.getString(0)
            }
        // The photo picker sometimes reports names without an extension; the server keeps the name
        // as given, and nodes pick a decoder by extension.
        val extension = mime?.let { MimeTypeMap.getSingleton().getExtensionFromMimeType(it) }
        val base = (shown ?: uri.lastPathSegment ?: "upload").substringAfterLast('/').replace(Regex("""[\\:*?"<>|]"""), "_")
        val name = if (extension != null && !base.contains('.')) "$base.$extension" else base
        return PickedFile(uri, name, mime, size)
    }

    fun open(uri: Uri): java.io.InputStream = resolver.openInputStream(uri) ?: error("Could not open the picked file.")
}

/** What [sendInOrder] got done: the files that arrived with their server paths, and what to tell the user when not all did. */
internal class SentFiles<T>(val sent: List<T>, val paths: List<String>, val notice: String?)

/** Sends [files] one after the other, up to the first that fails. */
internal suspend fun <T> sendInOrder(files: List<T>, send: suspend (index: Int, file: T) -> String): SentFiles<T> {
    val paths = ArrayList<String>()
    try {
        for ((index, file) in files.withIndex()) paths += send(index, file)
    } catch (e: CancellationException) {
        throw e
    } catch (e: Throwable) {
        val part = if (paths.isEmpty()) "" else " after ${paths.size} of ${files.size} files"
        return SentFiles(files.take(paths.size), paths, "Upload failed$part: ${friendlyError(e)}")
    }
    return SentFiles(files, paths, null)
}

/** Name order with numbers compared by value (`img2` before `img10`), as the desktop sorts uploads. */
object NaturalOrder : Comparator<String> {
    private val parts = Regex("""\d+|\D+""")

    override fun compare(a: String, b: String): Int {
        val x = parts.findAll(a.lowercase()).map { it.value }.toList()
        val y = parts.findAll(b.lowercase()).map { it.value }.toList()
        for (i in 0 until minOf(x.size, y.size)) {
            val p = x[i]
            val q = y[i]
            val c =
                if (p[0].isDigit() && q[0].isDigit()) p.trimStart('0').length.compareTo(q.trimStart('0').length).takeIf { it != 0 } ?: p.trimStart('0').compareTo(q.trimStart('0'))
                else p.compareTo(q)
            if (c != 0) return c
        }
        return x.size.compareTo(y.size)
    }
}
