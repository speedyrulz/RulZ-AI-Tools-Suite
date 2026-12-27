package dev.rulz.comfy.client

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay

/**
 * Notices a socket that is open but gets no events any more.
 *
 * ComfyUI keeps one socket per client id, and the handler of a connection removes that id when it
 * ends, also when a newer connection has taken the id over. So after a network drop the phone
 * reconnects first, and once the PC finds out that the old connection is dead (seconds to minutes
 * later) the new one is forgotten too. It stays open and still answers pings; only a new
 * connection brings the events back.
 *
 * While a run is open and nothing at all has arrived for a while, the server is asked about that
 * run. When its answer does not fit what the events said, events were lost. A run that both sides
 * call running may just be in a slow step, so for that alone the socket is opened again only a few
 * times, after a connection that ended without a goodbye.
 *
 * Not thread safe: the calls must come from one thread, the main thread in the app.
 */
class SocketWatch(
    private val nowMs: () -> Long = { System.nanoTime() / 1_000_000 },
    /** Asks the server for one job; null when it does not know the job. */
    private val job: suspend (promptId: String) -> JobRow?,
) {
    private var heardAt = nowMs()
    private var waitMs = FIRST_WAIT_MS
    private var guesses = 0

    /** A connection ended without being closed by either side, so the server may still hold it. */
    fun lost() {
        waitMs = FIRST_WAIT_MS
        guesses = MAX_GUESSES
    }

    /** Something arrived on the socket. */
    fun heard() {
        heardAt = nowMs()
    }

    /** Returns when the socket should be opened again. [run] is the run that is followed now, or null while there is none or the socket is not open. */
    suspend fun untilDeaf(run: () -> JobProgress?) {
        var watched: String? = null
        var quietSince = nowMs()
        while (true) {
            delay(TICK_MS)
            val shown = run()
            if (shown?.promptId != watched) {
                watched = shown?.promptId
                quietSince = nowMs()
            }
            if (shown == null || nowMs() - maxOf(heardAt, quietSince) < waitMs) continue
            quietSince = nowMs()
            val row =
                try {
                    job(shown.promptId)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    continue // not reachable now; the pings find that out
                }
            // The events may be on their way at this very moment.
            delay(GRACE_MS)
            if (heardAt >= quietSince || run() != shown) continue
            val missed = row == null || !row.isActive || (row.status == "in_progress" && shown.phase == JobProgress.Phase.QUEUED)
            if (!missed) {
                if (guesses == 0 || row.status != "in_progress") continue
                guesses--
            }
            // Longer each time, so that nothing the reopening cannot cure makes it a loop.
            waitMs = (waitMs * 2).coerceAtMost(MAX_WAIT_MS)
            return
        }
    }

    private companion object {
        const val TICK_MS = 5_000L
        const val GRACE_MS = 2_000L
        const val FIRST_WAIT_MS = 15_000L
        const val MAX_WAIT_MS = 120_000L
        const val MAX_GUESSES = 4
    }
}
