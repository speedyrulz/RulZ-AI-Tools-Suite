package dev.rulz.comfy.core.workflow

import java.time.LocalDateTime
import kotlin.random.Random

/**
 * Text handling that the desktop frontend does in JavaScript at the moment a workflow is queued.
 * The server never sees the original text, so the phone has to do the same work. Each function
 * follows frontend 1.58.5 exactly, including its odd corners, because the goal is to send what the
 * desktop would send.
 */
internal object FrontendText {
    private val COMMENTS = Regex("""/\*[\s\S]*?\*/|//[^\n\r  ]*""")
    private val ESCAPED_SYNTAX = Regex("""\\([{}|])""")

    /**
     * Resolves "dynamic prompt" syntax in a text widget: `{red|green|blue}` becomes one of the
     * options, picked at random on every run. Options may nest, and `\{`, `\}` and `\|` stand for
     * the literal characters.
     *
     * It also removes `/* ... */` and `// ...` comments first. That part applies to every prompt
     * that goes through here, including ones without braces, so a URL in a prompt loses everything
     * after its `//`. The desktop behaves the same way.
     */
    fun dynamicPrompt(text: String, random: Random): String {
        val input = COMMENTS.replace(text, "")
        val result = StringBuilder()
        var i = 0

        // A backslash keeps the next character as it is. JavaScript reads past the end of a string as
        // `undefined` and appends that as text, so a trailing backslash becomes "\undefined" there.
        fun escape(): String = "\\" + (if (i < input.length) input[i++] else "undefined")

        fun choiceBlock(): String {
            val options = ArrayList<String>()
            val choice = StringBuilder()
            var depth = 0
            while (i < input.length) {
                val char = input[i++]
                when {
                    char == '\\' -> {
                        choice.append(escape())
                        continue
                    }
                    char == '{' -> depth++
                    char == '}' -> if (depth == 0) break else depth--
                    char == '|' && depth == 0 -> {
                        options += choice.toString()
                        choice.clear()
                        continue
                    }
                }
                choice.append(char)
            }
            options += choice.toString()
            // Math.floor(Math.random() * n)
            return dynamicPrompt(options[random.nextInt(options.size)], random)
        }

        while (i < input.length) {
            when (val char = input[i++]) {
                '\\' -> result.append(escape())
                '{' -> result.append(choiceBlock())
                else -> result.append(char)
            }
        }
        return ESCAPED_SYNTAX.replace(result) { it.groupValues[1] }
    }

    private val REPLACEMENT = Regex("%([^%]+)%")
    private val DATE_PART = Regex("dd?|MM?|hh?|mm?|ss?|yyy?y?")
    private val UNSAFE_IN_FILE_NAMES = Regex("""[/?<>\\:*|"\u0000-\u001F\u007F]""")

    /**
     * Fills in the `%...%` placeholders that save nodes accept in `filename_prefix`:
     * `%date:yyyy-MM-dd%` becomes the current local date, and `%Node Name.widget%` becomes the value
     * of that widget on the node with that "Node name for S&R" or title. Anything else, including
     * the server's own `%width%` and `%year%`, is left for the server.
     *
     * @param widgetValue looks up a widget by node name and widget name; null when there is none.
     */
    fun replacePlaceholders(text: String, now: LocalDateTime, widgetValue: (node: String, widget: String) -> String?): String =
        REPLACEMENT.replace(text) { match ->
            val parts = match.groupValues[1].split('.')
            when {
                parts.size == 2 ->
                    widgetValue(parts[0], parts[1])?.let { UNSAFE_IN_FILE_NAMES.replace(it, "_") } ?: match.value
                // The frontend looks only at the text before the first dot, so a date format cannot contain one.
                parts[0].startsWith("date:") -> formatDate(parts[0].substring(5), now)
                else -> match.value
            }
        }

    /** `d`, `M`, `h`, `m`, `s` once or twice (zero padded), and `yy` or `yyyy`. Other text is kept. */
    fun formatDate(format: String, date: LocalDateTime): String =
        DATE_PART.replace(format) { match ->
            val part = match.value
            when {
                part == "yy" -> date.year.toString().drop(2)
                part == "yyyy" -> date.year.toString()
                else ->
                    when (part[0]) {
                        'd' -> date.dayOfMonth
                        'M' -> date.monthValue
                        'h' -> date.hour
                        'm' -> date.minute
                        's' -> date.second
                        else -> return@replace part // "yyy" matches the pattern but has no meaning
                    }.toString().padStart(part.length, '0')
            }
        }
}

/** Socket type compatibility, as litegraph decides it. */
internal object SlotTypes {
    /** An empty type, `*` and the number 0 all mean "anything". */
    private fun isAny(type: String) = type.isEmpty() || type == "*" || type == "0"

    /** Types match when either is "anything" or they share a name. A type may list several names, comma separated. */
    fun isValidConnection(a: String, b: String): Boolean {
        if (isAny(a) || isAny(b) || a == b) return true
        val left = a.lowercase()
        val right = b.lowercase()
        if (',' !in left && ',' !in right) return left == right
        return left.split(',').any { x -> right.split(',').any { y -> isValidConnection(x, y) } }
    }
}

/**
 * The node pack details the frontend copies from a node's properties into `_meta`. The server
 * ignores them. Values that fail the frontend's validation are left out there, so they are here.
 */
internal object PackMetadata {
    private val REPO_LIKE_ID = Regex("^[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?$")
    private val GITHUB_USER = Regex("^(?!-)(?!.*--)[a-zA-Z0-9-]+(?<!-)$")
    private val GIT_HASH = Regex("^[0-9a-fA-F]{4,40}$")
    private val SEMVER =
        Regex(
            """^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([\da-z-]+(?:\.[\da-z-]+)*))?(?:\+([\da-z-]+(?:\.[\da-z-]+)*))?$""",
        )

    private fun isRepoLikeId(text: String) = text.length in 1..100 && REPO_LIKE_ID.matches(text)

    fun cnrId(value: String?): String? = value?.takeIf(::isRepoLikeId)

    fun auxId(value: String?): String? {
        val parts = value?.split('/') ?: return null
        if (parts.size != 2 || parts.any { it.isEmpty() }) return null
        val (user, repo) = parts
        return value.takeIf { user.length <= 39 && GITHUB_USER.matches(user) && isRepoLikeId(repo) }
    }

    /** A semantic version or git hash, without a leading `v`; or the word `unknown`. */
    fun version(value: String?): String? {
        if (value == null) return null
        val stripped = value.removePrefix("v")
        return when {
            SEMVER.matches(stripped) || GIT_HASH.matches(stripped) -> stripped
            value == "unknown" -> value
            else -> null
        }
    }
}
