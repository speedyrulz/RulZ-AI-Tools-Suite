package dev.rulz.comfyremote.ui

import dev.rulz.comfy.client.JobProgress

/** A count with its noun: "1 job", "2 jobs". */
internal fun counted(count: Int, noun: String): String = "$count $noun" + if (count == 1) "" else "s"

internal fun previewFrames(count: Int): String = counted(count, "preview frame")

internal fun searchFiles(count: Int): String = "Search ${counted(count, "file")}"

internal fun galleryFooter(count: Int): String =
    "${counted(count, "job")}. The server keeps a limited history; older jobs are gone from this list, their saved files are not."

/** What switching servers does to the runs this phone is following. */
internal fun switchWarning(openRuns: Int): String =
    if (openRuns == 1) "Switching stops following the run in progress. It keeps running on its server."
    else "Switching stops following the $openRuns runs in progress. They keep running on their server."

/** Why a picker's list is empty, or null when it is not. */
internal fun nothingToPick(query: String, total: Int, shown: Int, empty: String = "No files on the server."): String? =
    when {
        shown > 0 -> null
        total == 0 -> empty
        else -> "Nothing matches \"${query.trim()}\"."
    }

/** A running job has work to lose, so it is asked about; a waiting one is quick to queue again. */
internal fun asksBeforeCancel(status: String): Boolean = status == "in_progress"

/** The same rule for a run this phone follows: it decides which Cancel its notification gets. */
internal fun asksBeforeCancel(phase: JobProgress.Phase): Boolean = phase == JobProgress.Phase.RUNNING
