package dev.rulz.comfy.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ServerAddressTest {
    private fun ok(input: String) = ServerAddress.parse(input).getOrThrow()

    @Test fun bareTailnetHostDefaultsToHttps() {
        val a = ok("my-pc.tail1234.ts.net")
        assertEquals("https://my-pc.tail1234.ts.net", a.httpBase)
        assertEquals("wss://my-pc.tail1234.ts.net/ws?clientId=abc", a.socketUrl("abc"))
    }

    @Test fun trailingSlashAndCaseAreNormalised() {
        assertEquals("https://my-pc.ts.net", ok("  HTTPS://My-PC.ts.net/  ").httpBase)
    }

    @Test fun ipAndLocalhostDefaultToHttp() {
        assertEquals("http://127.0.0.1:8188", ok("127.0.0.1:8188").httpBase)
        assertEquals("ws://localhost:8188/ws?clientId=x", ok("localhost:8188").socketUrl("x"))
    }

    @Test fun reverseProxyPathIsKept() {
        val a = ok("https://host.example/comfy/")
        assertEquals("https://host.example/comfy/system_stats", a.http("system_stats"))
        assertEquals("wss://host.example/comfy/ws?clientId=1", a.socketUrl("1"))
    }

    @Test fun queryAndFragmentAreDropped() {
        assertEquals("https://h.ts.net", ok("https://h.ts.net/?x=1#y").httpBase)
    }

    @Test fun rejectsBadInput() {
        assertTrue(ServerAddress.parse("").isFailure)
        assertTrue(ServerAddress.parse("ftp://host").isFailure)
        assertTrue(ServerAddress.parse("https://").isFailure)
        assertTrue(ServerAddress.parse("my host").isFailure)
    }
}
