package dev.rulz.comfy.core.workflow

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** Something the converter noticed about one node while building a prompt. */
data class ConversionIssue(
    val kind: Kind,
    /** The node's id in the prompt, for example `7` or `7:2` for a node inside subgraph instance 7. */
    val nodeId: String?,
    val nodeType: String?,
    /** A full sentence that can be shown to the user as it is. */
    val message: String,
) {
    enum class Kind(val blocking: Boolean) {
        /** The node's class is not installed on the server, and it is not a known frontend-only node. */
        UNKNOWN_NODE_TYPE(true),

        /** The node gets its value from something only the desktop UI can do, such as a webcam capture. */
        NEEDS_DESKTOP(true),

        /** A link, slot or subgraph that the file refers to does not exist. */
        BROKEN_LINK(true),

        /** Following the links leads back to where it started. */
        CIRCULAR_REFERENCE(true),

        /** A construct this converter has no verified rule for. */
        UNSUPPORTED(true),

        /** An old file whose widget values cannot be matched to inputs with certainty. */
        AMBIGUOUS_WIDGET_VALUES(true),

        /** A saved widget the server does not declare. Sent as saved, which is the frontend's default. */
        UNDECLARED_WIDGET(false),

        /** An input added to the node class after the workflow was saved. The class default is sent. */
        DEFAULT_USED(false),
    }

    override fun toString(): String = "${kind.name}: $message"
}

sealed interface ConversionResult {
    /** Notes that do not stop a run. */
    val warnings: List<ConversionIssue>

    /** [prompt] is what the desktop frontend would send as `prompt` in `POST /prompt`. */
    class Success(val prompt: JsonObject, override val warnings: List<ConversionIssue>) : ConversionResult

    /**
     * The workflow contains something the converter cannot translate with certainty, so no prompt is
     * produced. A prompt that is quietly wrong costs GPU time and trust; [problems] say what to fix.
     */
    class Refused(val problems: List<ConversionIssue>, override val warnings: List<ConversionIssue>) : ConversionResult
}

/**
 * Writes JSON for the server with every number exactly as it was read.
 *
 * Seeds go up to 2^64 - 1 and the desktop writes some values in forms such as `1e+21`. Sending a
 * number through a `Long` or `Double` on the way could change its digits or turn an integer into a
 * float, and the server treats `5` and `5.0` differently for integer inputs. So literals are copied
 * as text.
 */
object JsonText {
    fun write(element: JsonElement): String = StringBuilder().also { write(element, it) }.toString()

    private fun write(element: JsonElement, out: StringBuilder) {
        when (element) {
            is JsonNull -> out.append("null")
            is JsonPrimitive -> if (element.isString) writeString(element.content, out) else out.append(element.content)
            is JsonArray -> {
                out.append('[')
                element.forEachIndexed { index, item ->
                    if (index > 0) out.append(',')
                    write(item, out)
                }
                out.append(']')
            }
            is JsonObject -> {
                out.append('{')
                var first = true
                for ((key, value) in element) {
                    if (!first) out.append(',')
                    first = false
                    writeString(key, out)
                    out.append(':')
                    write(value, out)
                }
                out.append('}')
            }
        }
    }

    private fun writeString(text: String, out: StringBuilder) {
        out.append('"')
        for (char in text) {
            when (char) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                '\b' -> out.append("\\b")
                '\u000C' -> out.append("\\f")
                else -> if (char < ' ') out.append("\\u%04x".format(char.code)) else out.append(char)
            }
        }
        out.append('"')
    }
}
