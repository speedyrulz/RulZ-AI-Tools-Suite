package dev.rulz.comfyremote

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.webkit.MimeTypeMap
import androidx.core.content.FileProvider
import dev.rulz.comfy.client.ComfyApi
import dev.rulz.comfy.client.OutputFile
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Getting results out of the app: saving them to the phone's shared media folders, and handing them
 * to other apps. Files are streamed from the server at full size, exactly as the server stored them
 * (a saved PNG keeps its embedded workflow).
 */
class Exports(private val context: Context) {
    /** Where [save] put a file, for the message shown afterwards. */
    class Saved(val uri: Uri, val folder: String)

    /**
     * Copies a server file into Pictures, Movies, Music or Download, in a `ComfyUI` subfolder. Uses
     * MediaStore, which needs no storage permission from Android 10 on. A name that is taken gets a
     * number from the system.
     */
    suspend fun save(api: ComfyApi, file: OutputFile): Saved = withContext(Dispatchers.IO) {
        val mime = mimeOf(file.filename)
        val (collection, folder) =
            when {
                mime.startsWith("image/") -> MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_PICTURES
                mime.startsWith("video/") -> MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_MOVIES
                mime.startsWith("audio/") -> MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_MUSIC
                else -> MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_DOWNLOADS
            }
        val resolver = context.contentResolver
        val values =
            ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, safeName(file.filename))
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, "$folder/$FOLDER")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
        val uri = resolver.insert(collection, values) ?: error("The phone refused to create the file.")
        try {
            (resolver.openOutputStream(uri) ?: error("The phone refused to open the new file.")).use { api.download(api.viewUrl(file), it) }
            if (resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null) != 1) error("The phone did not keep the file.")
        } catch (e: Throwable) {
            // A half-written file must not stay in the gallery.
            runCatching { resolver.delete(uri, null, null) }
            throw e
        }
        Saved(uri, "$folder/$FOLDER")
    }

    /** Downloads a server file into the app's cache and returns a link other apps may read. */
    suspend fun cacheForSharing(api: ComfyApi, file: OutputFile): Uri = withContext(Dispatchers.IO) {
        val root = File(context.cacheDir, SHARED)
        val cutoff = System.currentTimeMillis() - KEEP_MS
        root.listFiles()?.filter { it.lastModified() < cutoff }?.forEach { it.deleteRecursively() }
        // One folder per server file: two outputs can share a name in different subfolders.
        val dir = File(root, "%08x".format("${api.address}|${file.type}|${file.subfolder}|${file.filename}".hashCode())).apply { mkdirs() }
        dir.setLastModified(System.currentTimeMillis())
        val target = File(dir, safeName(file.filename))
        val temp = File(dir, target.name + ".part")
        try {
            temp.outputStream().use { api.download(api.viewUrl(file), it) }
            target.delete()
            if (!temp.renameTo(target)) error("Could not prepare the file for sharing.")
        } finally {
            temp.delete()
        }
        FileProvider.getUriForFile(context, context.packageName + AUTHORITY_SUFFIX, target)
    }

    /** Opens the system share sheet for files prepared with [cacheForSharing]. */
    fun share(uris: List<Uri>, mime: String) {
        if (uris.isEmpty()) return
        val send =
            if (uris.size == 1) Intent(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, uris[0])
            else Intent(Intent.ACTION_SEND_MULTIPLE).putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(uris))
        send.type = mime
        // The clip data is what carries the read permission to the chooser and its preview.
        send.clipData = ClipData.newRawUri(null, uris[0]).apply { uris.drop(1).forEach { addItem(ClipData.Item(it)) } }
        send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        context.startActivity(Intent.createChooser(send, null).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    fun shareText(text: String) {
        val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
        context.startActivity(Intent.createChooser(send, null).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    companion object {
        const val FOLDER = "ComfyUI"
        const val AUTHORITY_SUFFIX = ".files"
        private const val SHARED = "shared"
        private const val KEEP_MS = 24L * 60 * 60 * 1000

        fun mimeOf(filename: String): String {
            val extension = filename.substringAfterLast('.', "").lowercase()
            return MimeTypeMap.getSingleton().getMimeTypeFromExtension(extension) ?: KNOWN[extension] ?: "application/octet-stream"
        }

        /** The type for a share of several files: their common type, or the common family. */
        fun commonMime(names: List<String>): String {
            val types = names.map(::mimeOf).distinct()
            if (types.size == 1) return types[0]
            val families = types.map { it.substringBefore('/') }.distinct()
            return if (families.size == 1) families[0] + "/*" else "*/*"
        }

        /** A file name without folders or characters the media store rejects. */
        fun safeName(filename: String): String =
            filename.substringAfterLast('/').substringAfterLast('\\').replace(Regex("""[:*?"<>|]"""), "_").ifBlank { "comfyui-output" }

        // Types some phones' tables lack.
        private val KNOWN = mapOf("webp" to "image/webp", "avif" to "image/avif", "heic" to "image/heic", "mkv" to "video/x-matroska", "flac" to "audio/flac", "opus" to "audio/ogg")
    }
}
