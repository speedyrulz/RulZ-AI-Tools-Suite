package dev.rulz.comfyremote.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import dev.rulz.comfyremote.ImageLoader

/** What stands in the place of a picture that is not there: the file's type, or why there is none. */
internal fun missingImageText(name: String?, failed: Boolean): String =
    name.orEmpty().substringAfterLast('.', "").uppercase().take(5).ifEmpty { if (failed) "Could not load" else "—" }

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
