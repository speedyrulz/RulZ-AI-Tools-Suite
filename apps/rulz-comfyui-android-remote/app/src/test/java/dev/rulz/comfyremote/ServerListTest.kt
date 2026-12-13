package dev.rulz.comfyremote

import kotlin.test.Test
import kotlin.test.assertEquals

class ServerListTest {
    @Test
    fun theLastUsedServerComesFirstAndIsListedOnce() {
        var list = emptyList<String>()
        list = ServerList.with(list, "pc.example.ts.net")
        list = ServerList.with(list, "http://192.168.1.5:8188")
        list = ServerList.with(list, " PC.example.ts.net/ ")
        assertEquals(listOf("PC.example.ts.net/", "http://192.168.1.5:8188"), list)
        assertEquals(listOf("http://192.168.1.5:8188"), ServerList.without(list, "pc.example.ts.net"))
        assertEquals(list, ServerList.with(list, "  "))
    }

    @Test
    fun theListSurvivesBeingStored() {
        val list = listOf("a.example", "http://b.example:8188")
        assertEquals(list, ServerList.parse(ServerList.format(list)))
        assertEquals(emptyList(), ServerList.parse(null))
        assertEquals(emptyList(), ServerList.parse("not json"))
        assertEquals(listOf("a.example"), ServerList.parse("""["a.example", 5, "", "A.example"]"""))
    }

    @Test
    fun theListIsKeptShort() {
        val many = (1..20).fold(emptyList<String>()) { list, i -> ServerList.with(list, "host$i") }
        assertEquals(ServerList.MAX, many.size)
        assertEquals("host20", many.first())
    }
}
