package dev.rulz.comfy.client

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class HardwareMonitorTest {
    @Test fun parsesCrystoolsPayload() {
        // Shape from ComfyUI-Crystools general/hardware.py + gpu.py.
        val m = HardwareMonitor.fromCrystools(jsonObjectOf("""
            {"cpu_utilization":0.3,"ram_total":84337565696,"ram_used":64539394048,"ram_used_percent":76.5,
             "hdd_total":-1,"hdd_used":-1,"hdd_used_percent":-1,"device_type":"cuda",
             "gpus":[{"gpu_utilization":97,"gpu_temperature":64,"vram_total":17074421760,"vram_used":12000000000,"vram_used_percent":70.3},
                     {"gpu_utilization":-1,"gpu_temperature":-1,"vram_total":-1,"vram_used":-1,"vram_used_percent":-1}]}
        """))
        assertEquals(0.3, m.cpuPercent)
        assertEquals(76.5, m.ramPercent)
        assertEquals(2, m.gpus.size)
        assertEquals(HardwareMonitor.Gpu(0, 97.0, 64.0, 70.3), m.gpus[0])
        assertNull(m.gpus[1].utilizationPercent)
        assertNull(m.gpus[1].temperatureC)
    }

    @Test fun toleratesMissingFields() {
        val m = HardwareMonitor.fromCrystools(jsonObjectOf("""{"cpu_utilization":-1}"""))
        assertNull(m.cpuPercent)
        assertNull(m.ramPercent)
        assertEquals(emptyList(), m.gpus)
    }
}
