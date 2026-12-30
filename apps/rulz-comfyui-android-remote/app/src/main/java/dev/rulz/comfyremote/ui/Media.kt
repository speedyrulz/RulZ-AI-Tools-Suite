package dev.rulz.comfyremote.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.JobRow
import dev.rulz.comfyremote.ImageLoader

/** What stands in the place of a picture that is not there: the file's type, or why there is none. */
internal fun missingImageText(name: String?, failed: Boolean): String =
    name.orEmpty().substringAfterLast('.', "").uppercase().take(5).ifEmpty { if (failed) "Could not load" else "—" }

/** What a tile without a picture shows: [icon], then [text]. A screen reader says [spoken] instead, when there is one. */
internal data class TileLabel(val text: String, val spoken: String? = null, val icon: ImageVector? = null)

/** A result file that is not shown as a picture. */
internal fun mediaLabel(kind: JobOutput.File.Kind?, name: String): TileLabel =
    when (kind) {
        JobOutput.File.Kind.VIDEO -> TileLabel(name, "Video, $name", Icons.Filled.PlayArrow)
        // The app's icon set has no note, so the sign stays on screen and only what is said changes.
        JobOutput.File.Kind.AUDIO -> TileLabel("♪ $name", "Sound, $name")
        else -> TileLabel(name)
    }

/** A job that has no picture to stand for it. */
internal fun jobLabel(job: JobRow): TileLabel {
    val preview = job.previewOutput
    val file = preview?.file
    return when {
        file != null -> mediaLabel(preview.kind, file.filename)
        preview?.content != null -> TileLabel(preview.content.orEmpty())
        job.status == "failed" -> TileLabel("", "Failed", Icons.Filled.Close)
        else -> TileLabel("—", "No picture")
    }
}

/** The words of a tile, with its icon in the line of text, where a sign would stand. */
@Composable
internal fun TileText(label: TileLabel, modifier: Modifier = Modifier, color: Color = LocalContentColor.current) {
    val icon = label.icon
    val text =
        buildAnnotatedString {
            if (icon != null) {
                appendInlineContent(TILE_ICON)
                if (label.text.isNotEmpty()) append(" ")
            }
            append(label.text)
        }
    val inline =
        if (icon == null) emptyMap()
        else mapOf(TILE_ICON to InlineTextContent(Placeholder(1.4.em, 1.4.em, PlaceholderVerticalAlign.TextCenter)) { Icon(icon, null, Modifier.fillMaxSize(), tint = color) })
    Text(
        text,
        inlineContent = inline,
        style = MaterialTheme.typography.labelSmall,
        color = color,
        maxLines = 4,
        overflow = TextOverflow.Ellipsis,
        modifier = label.spoken?.let { said -> modifier.clearAndSetSemantics { contentDescription = said } } ?: modifier,
    )
}

private const val TILE_ICON = "icon"

/** An image from the server, scaled to at most [maxPx] while decoding. A spinner until it arrives. */
@Composable
fun RemoteImage(
    loader: ImageLoader?,
    url: String?,
    maxPx: Int,
    contentDescription: String?,
    modifier: Modifier = Modifier,
    contentScale: ContentScale = ContentScale.Crop,
    /** Told the picture once it is there, for a caller that needs its size. */
    onLoaded: ((ImageBitmap) -> Unit)? = null,
) {
    // Null while loading; a loaded image, or no image when the server could not make one.
    val result: Pair<ImageBitmap?, Boolean> by produceState(url?.let { loader?.cached(it, maxPx) }.let { it to (it != null) }, loader, url) {
        // The state outlives a change of URL, so start again from what the cache has for this one.
        val cached = url?.let { loader?.cached(it, maxPx) }
        value = cached to (cached != null)
        if (loader != null && url != null && cached == null) value = loader.load(url, maxPx) to true
    }
    val (image, done) = result
    if (image != null) {
        if (onLoaded != null) LaunchedEffect(image) { onLoaded(image) }
        Image(image, contentDescription, modifier, contentScale = contentScale)
    } else {
        Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant), contentAlignment = Alignment.Center) {
            if (done || url == null) {
                Text(
                    missingImageText(contentDescription, failed = done),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
            }
        }
    }
}

/** Hands a server URL to another app (video player, browser). Tailscale covers the whole phone, so it can reach it. */
fun openExternally(context: Context, url: String, mimeType: String) {
    try {
        context.startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(Uri.parse(url), mimeType).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    } catch (e: ActivityNotFoundException) {
        Toast.makeText(context, "No app on this phone can open $mimeType", Toast.LENGTH_SHORT).show()
    }
}
