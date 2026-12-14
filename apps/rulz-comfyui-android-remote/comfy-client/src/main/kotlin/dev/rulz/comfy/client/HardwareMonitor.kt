package dev.rulz.comfy.client

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.doubleOrNull

/**
 * Live load figures broadcast by the ComfyUI-Crystools custom node as the `crystools.monitor`
 * socket event (every few seconds, to every client). Crystools uses -1 for "not available";
 * those become null here.
 */
data class HardwareMonitor(
    val cpuPercent: Double?,
    val ramPercent: Double?,
    val gpus: List<Gpu>,
) {
    /** [index] is the NVML (PCI bus) order, which can differ from ComfyUI's `cuda:N` numbering. */
    data class Gpu(
        val index: Int,
        val utilizationPercent: Double?,
        val temperatureC: Double?,
        val vramPercent: Double?,
    )

    companion object {
        const val CRYSTOOLS_EVENT = "crystools.monitor"

        fun fromCrystools(data: JsonObject): HardwareMonitor {
            fun JsonObject.num(key: String): Double? =
                (this[key] as? JsonPrimitive)?.doubleOrNull?.takeIf { it >= 0 }

            val gpus = (data["gpus"] as? JsonArray).orEmpty().mapIndexedNotNull { i, el ->
                val g = el as? JsonObject ?: return@mapIndexedNotNull null
                Gpu(i, g.num("gpu_utilization"), g.num("gpu_temperature"), g.num("vram_used_percent"))
            }
            return HardwareMonitor(data.num("cpu_utilization"), data.num("ram_used_percent"), gpus)
        }
    }
}
