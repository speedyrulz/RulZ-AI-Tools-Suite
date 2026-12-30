package dev.rulz.comfyremote.ui

import android.graphics.drawable.AnimatedImageDrawable
import android.graphics.drawable.Drawable
import android.graphics.ImageDecoder
import android.view.TextureView
import android.widget.ImageView
import androidx.annotation.OptIn
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.border
import androidx.compose.foundation.focusable
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import dev.rulz.comfy.client.JobOutput
import dev.rulz.comfy.client.OutputFile
import dev.rulz.comfy.client.ResultItem
import dev.rulz.comfyremote.AppViewModel
import dev.rulz.comfyremote.ImageLoader
import java.io.File
import java.nio.ByteBuffer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * A job's results, one at a time, filling the screen: images with pinch zoom, videos and audio with
 * a player, before/after pairs with a slider, text. Save and share act on the one shown.
 */
@Composable
fun ResultViewer(vm: AppViewModel, items: List<ResultItem>, start: Int, onClose: () -> Unit) {
    if (items.isEmpty()) {
        LaunchedEffect(Unit) { onClose() }
        return
    }
    var index by rememberSaveable { mutableIntStateOf(start.coerceIn(0, items.lastIndex)) }
    val item = items[index.coerceIn(0, items.lastIndex)]
    val exporting by vm.exporting.collectAsStateWithLifecycle()
    val loader = vm.images
    val context = LocalContext.current
    val files = filesOf(item)

    Dialog(onDismissRequest = onClose, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Column(Modifier.fillMaxSize().background(Color.Black)) {
            Row(Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onClose) { Icon(Icons.Filled.Close, "Close", tint = Color.White) }
                Text(
                    exporting ?: if (items.size > 1) "${index + 1} of ${items.size}" else "",
                    color = Color.White,
                    style = MaterialTheme.typography.labelLarge,
                    modifier = Modifier.weight(1f).padding(horizontal = 8.dp),
                )
                when (item) {
                    is ResultItem.Text -> IconButton(onClick = { vm.shareText(item.text) }) { Icon(Icons.Filled.Share, "Share text", tint = Color.White) }
                    else -> {
                        TextButton(onClick = { vm.saveToPhone(files) }, enabled = exporting == null) { Text("Save", color = Color.White) }
                        IconButton(onClick = { vm.share(files) }, enabled = exporting == null) { Icon(Icons.Filled.Share, "Share", tint = Color.White) }
                    }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                // A new page starts from scratch: no zoom, a fresh player.
                key(index) {
                    when (item) {
                        is ResultItem.Text ->
                            SelectionContainer(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
                                Text(item.text, color = Color.White, style = MaterialTheme.typography.bodyMedium)
                            }
                        is ResultItem.Compare -> CompareView(loader, item.before, item.after, Modifier.fillMaxSize())
                        is ResultItem.Media ->
                            when (item.output.kind) {
                                JobOutput.File.Kind.IMAGE -> ImagePage(loader, item.output.file)
                                JobOutput.File.Kind.VIDEO, JobOutput.File.Kind.AUDIO ->
                                    if (loader != null) VideoPlayer(loader.fullUrl(item.output.file), Modifier.fillMaxSize(), audioOnly = item.output.kind == JobOutput.File.Kind.AUDIO)
                                JobOutput.File.Kind.OTHER ->
                                    Text(
                                        "This kind of file can't be shown here. Save it to the phone or open it in another app.",
                                        color = Color.White, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(24.dp),
                                    )
                            }
                    }
                }
            }
            Row(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { index-- }, enabled = index > 0) {
                    Icon(Icons.AutoMirrored.Filled.KeyboardArrowLeft, "Previous", tint = Color.White.copy(alpha = if (index > 0) 1f else 0.3f))
                }
                Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        when (item) {
                            is ResultItem.Media -> item.output.file.filename
                            is ResultItem.Compare -> "Before / after · drag the line"
                            is ResultItem.Text -> "Text result"
                        },
                        color = Color.White.copy(alpha = 0.7f), style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                    if (item is ResultItem.Media && item.output.kind != JobOutput.File.Kind.IMAGE && loader != null) {
                        TextButton(onClick = { openExternally(context, loader.fullUrl(item.output.file), dev.rulz.comfyremote.Exports.mimeOf(item.output.file.filename)) }) {
                            Text("Open in another app", color = Color.White.copy(alpha = 0.8f), style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
                IconButton(onClick = { index++ }, enabled = index < items.lastIndex) {
                    Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, "Next", tint = Color.White.copy(alpha = if (index < items.lastIndex) 1f else 0.3f))
                }
            }
        }
    }
}

/** The server files behind one result: one, or the two of a comparison. */
fun filesOf(item: ResultItem): List<OutputFile> =
    when (item) {
        is ResultItem.Media -> listOf(item.output.file)
        is ResultItem.Compare -> listOf(item.before, item.after)
        is ResultItem.Text -> emptyList()
    }

/** A square stand-in for one result in a row or grid. */
@Composable
fun ResultTile(loader: ImageLoader?, item: ResultItem, maxPx: Int, modifier: Modifier = Modifier) {
    when {
        item is ResultItem.Media && item.output.kind == JobOutput.File.Kind.IMAGE ->
            RemoteImage(loader, loader?.thumbnailUrl(item.output.file), maxPx, item.output.file.filename, modifier)
        item is ResultItem.Compare ->
            Box(modifier) {
                RemoteImage(loader, loader?.thumbnailUrl(item.after), maxPx, item.after.filename, Modifier.fillMaxSize())
                Text("A | B", color = Color.White, style = MaterialTheme.typography.labelSmall, modifier = Modifier.align(Alignment.BottomEnd).background(Color.Black.copy(alpha = 0.6f)).padding(horizontal = 4.dp))
            }
        else -> {
            val label =
                when (item) {
                    is ResultItem.Media -> (if (item.output.kind == JobOutput.File.Kind.VIDEO) "▶ " else if (item.output.kind == JobOutput.File.Kind.AUDIO) "♪ " else "") + item.output.file.filename
                    is ResultItem.Text -> item.text
                    is ResultItem.Compare -> ""
                }
            Box(modifier.background(MaterialTheme.colorScheme.secondaryContainer), contentAlignment = Alignment.Center) {
                Text(label, style = MaterialTheme.typography.labelSmall, maxLines = 4, overflow = TextOverflow.Ellipsis, modifier = Modifier.padding(6.dp))
            }
        }
    }
}

/** The size full-screen images are decoded at. */
private const val VIEWER_PX = 2048

/** An image result: animated GIF and WebP files play; everything else zooms and pans. */
@Composable
private fun ImagePage(loader: ImageLoader?, file: OutputFile) {
    val extension = file.filename.substringAfterLast('.', "").lowercase()
    if (loader != null && (extension == "gif" || extension == "webp")) {
        // Null while loading; then the bytes if they hold an animation, or an empty array if not.
        val animation by produceState<ByteArray?>(null, file) { value = loader.animation(loader.fullUrl(file), VIEWER_PX) ?: ByteArray(0) }
        val bytes = animation
        when {
            bytes == null -> CircularProgressIndicator(Modifier.size(28.dp), strokeWidth = 2.dp)
            bytes.isNotEmpty() -> AnimatedImage(bytes, Modifier.fillMaxSize())
            else -> ZoomableImage(loader, file)
        }
    } else {
        ZoomableImage(loader, file)
    }
}

/** Pinch to zoom, drag to pan while zoomed, double tap to reset. */
@Composable
private fun ZoomableImage(loader: ImageLoader?, file: OutputFile) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    // The picture's own width and height, once it has loaded; (0, 0) before.
    var picture by remember { mutableStateOf(Offset.Zero) }
    Box(
        Modifier.fillMaxSize()
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, zoom, _ ->
                    scale = (scale * zoom).coerceIn(1f, 8f)
                    // Without a limit a drag took the picture off the screen altogether, and zooming
                    // back out left it there. See panReach for how far it may go.
                    val reachX = panReach(size.width.toFloat(), size.height.toFloat(), picture.x, picture.y, scale)
                    val reachY = panReach(size.height.toFloat(), size.width.toFloat(), picture.y, picture.x, scale)
                    offset = Offset((offset.x + pan.x).coerceIn(-reachX, reachX), (offset.y + pan.y).coerceIn(-reachY, reachY))
                }
            }
            .pointerInput(Unit) {
                detectTapGestures(onDoubleTap = {
                    scale = 1f
                    offset = Offset.Zero
                })
            },
    ) {
        RemoteImage(
            loader = loader,
            url = loader?.fullUrl(file),
            maxPx = VIEWER_PX,
            contentDescription = file.filename,
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize().graphicsLayer {
                scaleX = scale
                scaleY = scale
                translationX = offset.x
                translationY = offset.y
            },
            onLoaded = { picture = Offset(it.width.toFloat(), it.height.toFloat()) },
        )
    }
}

/**
 * Two images on top of each other with a dividing line: [before] left of the line, [after] right of
 * it. Tap or drag to move the line.
 */
@Composable
fun CompareView(loader: ImageLoader?, before: OutputFile, after: OutputFile, modifier: Modifier = Modifier) {
    var fraction by rememberSaveable { mutableFloatStateOf(0.5f) }
    var focused by remember { mutableStateOf(false) }
    Box(
        modifier
            // The line for a keyboard, a switch or a screen reader, which cannot drag.
            .semantics {
                contentDescription = "Before and after divider"
                progressBarRangeInfo = ProgressBarRangeInfo(fraction, 0f..1f)
                setProgress {
                    fraction = it.coerceIn(0f, 1f)
                    true
                }
            }
            .onFocusChanged { focused = it.isFocused }
            .onKeyEvent { event ->
                val step = when (event.key) {
                    Key.DirectionLeft -> -0.05f
                    Key.DirectionRight -> 0.05f
                    else -> return@onKeyEvent false
                }
                if (event.type == KeyEventType.KeyDown) fraction = (fraction + step).coerceIn(0f, 1f)
                true
            }
            .border(2.dp, if (focused) MaterialTheme.colorScheme.primary else Color.Transparent)
            .focusable()
            .pointerInput(Unit) { detectTapGestures { fraction = (it.x / size.width).coerceIn(0f, 1f) } }
            .pointerInput(Unit) {
                detectHorizontalDragGestures { change, _ ->
                    change.consume()
                    fraction = (change.position.x / size.width).coerceIn(0f, 1f)
                }
            },
    ) {
        RemoteImage(loader, loader?.fullUrl(after), VIEWER_PX, after.filename, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        RemoteImage(
            loader, loader?.fullUrl(before), VIEWER_PX, before.filename,
            Modifier.fillMaxSize().drawWithContent {
                clipRect(right = size.width * fraction) { this@drawWithContent.drawContent() }
                val x = size.width * fraction
                drawLine(Color.White, Offset(x, 0f), Offset(x, size.height), strokeWidth = 2.dp.toPx())
            },
            contentScale = ContentScale.Fit,
        )
        Text("A", color = Color.White, style = MaterialTheme.typography.labelMedium, modifier = Modifier.align(Alignment.TopStart).padding(8.dp).background(Color.Black.copy(alpha = 0.5f)).padding(horizontal = 6.dp))
        Text("B", color = Color.White, style = MaterialTheme.typography.labelMedium, modifier = Modifier.align(Alignment.TopEnd).padding(8.dp).background(Color.Black.copy(alpha = 0.5f)).padding(horizontal = 6.dp))
    }
}

/** A video or audio file from the server with the usual controls. Seeking works because `/view` serves byte ranges. */
@OptIn(UnstableApi::class)
@Composable
fun VideoPlayer(url: String, modifier: Modifier = Modifier, audioOnly: Boolean = false) {
    val context = LocalContext.current
    val player = remember { ExoPlayer.Builder(context).build() }
    DisposableEffect(Unit) { onDispose { player.release() } }
    LaunchedEffect(url) {
        player.setMediaItem(MediaItem.fromUri(url))
        player.prepare()
        player.playWhenReady = true
    }
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { player.pause() }
    AndroidView(
        factory = {
            PlayerView(it).apply {
                this.player = player
                setShowNextButton(false)
                setShowPreviousButton(false)
                // Audio files have no picture; keep the controls up so there is something to see (0: never hidden).
                controllerShowTimeoutMs = if (audioOnly) 0 else 3000
            }
        },
        modifier = modifier,
    )
}

/**
 * The animated sampling preview: plays [clip] in a loop without sound. When the next step's clip
 * arrives ([token] changes) the picture stays on the last frame until the new one starts, since a
 * texture keeps what was last drawn on it.
 */
@Composable
fun LoopingClip(clip: File, token: Int, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val player = remember {
        ExoPlayer.Builder(context).build().apply {
            repeatMode = Player.REPEAT_MODE_ONE
            volume = 0f
            playWhenReady = true
        }
    }
    DisposableEffect(Unit) { onDispose { player.release() } }
    LaunchedEffect(token) {
        player.setMediaItem(MediaItem.fromUri(android.net.Uri.fromFile(clip)))
        player.prepare()
    }
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { player.pause() }
    LifecycleEventEffect(Lifecycle.Event.ON_START) { player.play() }
    // A texture view, not a surface view: it clips to rounded corners and scrolls with the list.
    AndroidView(factory = { TextureView(it).also(player::setVideoTextureView) }, modifier = modifier)
}

private fun decodeDrawable(bytes: ByteArray): Drawable? =
    runCatching { ImageDecoder.decodeDrawable(ImageDecoder.createSource(ByteBuffer.wrap(bytes))) }.getOrNull()

/** An animated WebP or GIF held in memory, playing in a loop. A still image shows as it is. */
@Composable
fun AnimatedImage(bytes: ByteArray, modifier: Modifier = Modifier) {
    val drawable by produceState<Drawable?>(null, bytes) { value = withContext(Dispatchers.Default) { decodeDrawable(bytes) } }
    AndroidView(
        factory = { ImageView(it).apply { scaleType = ImageView.ScaleType.FIT_CENTER } },
        update = { view ->
            val next = drawable
            if (next != null && view.drawable !== next) {
                (view.drawable as? AnimatedImageDrawable)?.stop()
                view.setImageDrawable(next)
                (next as? AnimatedImageDrawable)?.apply {
                    repeatCount = AnimatedImageDrawable.REPEAT_INFINITE
                    start()
                }
            }
        },
        modifier = modifier,
    )
}
