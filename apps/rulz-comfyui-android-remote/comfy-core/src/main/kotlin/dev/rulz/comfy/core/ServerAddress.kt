package dev.rulz.comfy.core

/**
 * A normalised ComfyUI server address.
 *
 * Accepts what people actually type: `my-pc.tailnet.ts.net`, `https://my-pc.tailnet.ts.net/`,
 * `http://127.0.0.1:8188`, or an address behind a reverse-proxy path such as `https://host/comfy`.
 *
 * - No scheme: `https` is assumed, because Tailscale Serve and Funnel always terminate TLS.
 *   A bare IP address or `localhost` gets `http`, since those cannot have a valid certificate.
 * - Trailing slashes are removed so paths can be appended with a single `/`.
 */
class ServerAddress private constructor(
    val scheme: String,
    val hostPort: String,
    val basePath: String,
) {
    /** Base for REST calls, e.g. `https://host` or `https://host/comfy`. Never ends with `/`. */
    val httpBase: String get() = "$scheme://$hostPort$basePath"

    /** Base for the WebSocket, `wss` for `https` and `ws` for `http`. */
    val wsBase: String get() = "${if (scheme == "https") "wss" else "ws"}://$hostPort$basePath"

    val isEncrypted: Boolean get() = scheme == "https"

    fun http(path: String): String = httpBase + "/" + path.trimStart('/')

    fun socketUrl(clientId: String): String = "$wsBase/ws?clientId=$clientId"

    override fun toString(): String = httpBase
    override fun equals(other: Any?): Boolean = other is ServerAddress && other.httpBase == httpBase
    override fun hashCode(): Int = httpBase.hashCode()

    companion object {
        private val SCHEME = Regex("^([a-zA-Z][a-zA-Z0-9+.-]*)://")
        private val IPV4 = Regex("^\\d{1,3}(\\.\\d{1,3}){3}(:\\d+)?$")

        /** Fails with a user-readable message when the input cannot be a server address. */
        fun parse(input: String): Result<ServerAddress> {
            val raw = input.trim()
            if (raw.isEmpty()) return Result.failure(IllegalArgumentException("Enter a server address"))

            val match = SCHEME.find(raw)
            val explicitScheme = match?.groupValues?.get(1)?.lowercase()
            val rest = if (match != null) raw.substring(match.range.last + 1) else raw

            if (explicitScheme != null && explicitScheme !in setOf("http", "https")) {
                return Result.failure(IllegalArgumentException("Use an http or https address"))
            }

            val slash = rest.indexOf('/')
            val hostPort = (if (slash >= 0) rest.substring(0, slash) else rest).lowercase()
            val path = if (slash >= 0) rest.substring(slash).substringBefore('?').substringBefore('#') else ""

            if (hostPort.isEmpty() || hostPort.any { it.isWhitespace() }) {
                return Result.failure(IllegalArgumentException("That doesn't look like a host name"))
            }

            val host = hostPort.substringBefore(':')
            val scheme = explicitScheme ?: when {
                IPV4.matches(hostPort) || host == "localhost" || hostPort.startsWith("[") -> "http"
                else -> "https"
            }

            return Result.success(ServerAddress(scheme, hostPort, path.trimEnd('/')))
        }
    }
}
