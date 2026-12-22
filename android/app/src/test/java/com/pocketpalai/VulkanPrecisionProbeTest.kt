package com.pocketpal

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VulkanPrecisionProbeTest {
    @Test
    fun ordinaryMatmulPolicyRequiresExactExperimentalDebugPackage() {
        val cases = listOf(
            Triple(false, true, "com.pocketpalai.vulkan"),
            Triple(true, false, "com.pocketpalai.vulkan"),
            Triple(true, true, "com.pocketpalai"),
            Triple(true, true, "com.pocketpalai.vulkan.probe"),
            Triple(true, true, "com.pocketpalai.vulkan.other"),
            Triple(true, true, ""),
        )
        for ((debug, experimental, packageId) in cases) {
            VulkanPrecisionProbe.configureOrdinaryMatmul(
                debug, experimental, packageId,
                applyPolicy = { error("Unrelated package must not set policy") },
                policyPresent = { error("Unrelated package must not read environment") },
                log = { error("Unrelated package must not log policy") },
            )
        }
    }

    @Test
    fun ordinaryMatmulPolicyReportsActualRequestStateAfterSetting() {
        for (applied in listOf(true, false)) {
            val events = mutableListOf<String>()
            VulkanPrecisionProbe.configureOrdinaryMatmul(
                true, true, "com.pocketpalai.vulkan",
                applyPolicy = { events.add("set") },
                policyPresent = { events.add("read"); applied },
                log = { events.add(it) },
            )
            assertEquals(listOf("set", "read", "MATMUL_TILE_POLICY requested=$applied scope=Mali-G925"), events)
        }
    }

    @Test
    fun ordinaryMatmulPolicyFailureDoesNotCrashStartup() {
        for (failAtRead in listOf(true, false)) {
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configureOrdinaryMatmul(
                true, true, "com.pocketpalai.vulkan",
                applyPolicy = { if (!failAtRead) throw SecurityException("set failed") },
                policyPresent = { throw SecurityException("read failed") },
                log = { logs.add(it) },
            )
            assertEquals(listOf("MATMUL_TILE_POLICY requested=false failure=SecurityException"), logs)
        }
    }

    @Test
    fun unrelatedPackagesAndBuildsHaveNoEffects() {
        val cases = listOf(
            Triple(false, true, "com.pocketpalai.vulkan.probe"),
            Triple(true, false, "com.pocketpalai.vulkan.probe"),
            Triple(true, true, "com.pocketpalai"),
            Triple(true, true, "com.pocketpalai.vulkan"),
            Triple(true, true, "com.pocketpalai.e2e"),
            Triple(true, true, "com.pocketpalai.vulkan.probe.other"),
            Triple(true, true, ""),
        )
        for ((debug, experimental, packageId) in cases) {
            VulkanPrecisionProbe.configure(
                debug, experimental, packageId,
                markerExists = { error("Marker must not be read for $packageId") },
                applyOverride = { error("Environment must not be set") },
                restoreDefault = { error("Environment must not be cleared") },
                overridePresent = { error("Environment must not be read") },
                log = { error("No diagnostic for unrelated builds") },
            )
        }
    }

    @Test
    fun presentMarkerAppliesOverrideBeforeReportingSuccess() {
        var environment: String? = null
        val order = mutableListOf<String>()
        val logs = mutableListOf<String>()
        VulkanPrecisionProbe.configure(
            true, true, "com.pocketpalai.vulkan.probe",
            markerExists = { order.add("marker"); true },
            applyOverride = { order.add("set"); environment = "1" },
            restoreDefault = { error("Wrong mode") },
            overridePresent = { order.add("read"); environment != null },
            log = { order.add("log"); logs.add(it) },
        )
        assertEquals("1", environment)
        assertEquals(listOf("marker", "set", "read", "log"), order)
        assertEquals(listOf("FP16_PRECISION_PROBE applied=true disableF16=true"), logs)
    }

    @Test
    fun absentMarkerUnsetsEvenAnInheritedZeroValue() {
        for (initial in listOf(null, "0", "1")) {
            var environment: String? = initial
            var unsetCalls = 0
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = { false },
                applyOverride = { error("Baseline must not set a value") },
                restoreDefault = { unsetCalls++; environment = null },
                overridePresent = { environment != null },
                log = { logs.add(it) },
            )
            assertNull(environment)
            assertEquals(1, unsetCalls)
            assertEquals(listOf("FP16_PRECISION_PROBE applied=true disableF16=false"), logs)
        }
    }

    @Test
    fun ignoredSetOrUnsetIsNotReportedAsApplied() {
        for (requested in listOf(false, true)) {
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = { requested },
                applyOverride = {}, restoreDefault = {},
                overridePresent = { !requested },
                log = { logs.add(it) },
            )
            assertEquals(1, logs.size)
            assertTrue(logs[0].contains("applied=false"))
            assertFalse(logs[0].contains("applied=true"))
        }
    }

    @Test
    fun configurationFailuresAreBoundedAndDoNotCrashStartup() {
        for (stage in listOf("marker", "set", "unset", "read")) {
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = {
                    if (stage == "marker") throw SecurityException("private synthetic detail")
                    stage != "unset"
                },
                applyOverride = { if (stage == "set") error("private synthetic detail") },
                restoreDefault = { if (stage == "unset") error("private synthetic detail") },
                overridePresent = {
                    if (stage == "read") error("private synthetic detail")
                    false
                },
                log = { logs.add(it) },
            )
            assertEquals(1, logs.size)
            assertTrue(logs[0].startsWith("FP16_PRECISION_PROBE applied=false failure="))
            assertFalse(logs[0].contains("private synthetic detail"))
        }
    }
    @Test
    fun mmvqDiagnosticsPreserveIndependentSetAndBaselineModes() {
        for (requested in listOf(false, true)) {
            var environment: String? = "0"
            val order = mutableListOf<String>()
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = { order.add("marker"); requested },
                applyOverride = { order.add("set"); environment = "1" },
                restoreDefault = { order.add("unset"); environment = null },
                overridePresent = { order.add("read"); environment != null },
                log = { order.add("log"); logs.add(it) },
                diagnostic = VulkanPrecisionProbe.MMVQ_DIAGNOSTIC,
                stateName = "disableMmvq",
            )
            assertEquals(if (requested) "1" else null, environment)
            assertEquals(listOf("marker", if (requested) "set" else "unset", "read", "log"), order)
            assertEquals(listOf("MMVQ_KERNEL_PROBE applied=true disableMmvq=$requested"), logs)
        }
    }

    @Test
    fun mmvqFailuresKeepTheirOwnDiagnosticAndNeverReportApplied() {
        for (throws in listOf(false, true)) {
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = { true },
                applyOverride = { if (throws) error("private synthetic detail") },
                restoreDefault = { error("Wrong mode") },
                overridePresent = { false },
                log = { logs.add(it) },
                diagnostic = VulkanPrecisionProbe.MMVQ_DIAGNOSTIC,
                stateName = "disableMmvq",
            )
            assertEquals(1, logs.size)
            assertEquals(
                if (throws) "MMVQ_KERNEL_PROBE applied=false failure=IllegalStateException"
                else "MMVQ_KERNEL_PROBE applied=false disableMmvq=true",
                logs[0],
            )
            assertFalse(logs[0].contains("FP16_PRECISION_PROBE"))
            assertFalse(logs[0].contains("private synthetic detail"))
        }
    }

    @Test
    fun mulMatLDiagnosticsPreserveIndependentSetAndBaselineModes() {
        for (requested in listOf(false, true)) {
            var environment: String? = "0"
            val order = mutableListOf<String>()
            val logs = mutableListOf<String>()
            VulkanPrecisionProbe.configure(
                true, true, "com.pocketpalai.vulkan.probe",
                markerExists = { order.add("marker"); requested },
                applyOverride = { order.add("set"); environment = "1" },
                restoreDefault = { order.add("unset"); environment = null },
                overridePresent = { order.add("read"); environment != null },
                log = { order.add("log"); logs.add(it) },
                diagnostic = VulkanPrecisionProbe.MUL_MAT_L_DIAGNOSTIC,
                stateName = "disableMulMatL",
            )
            assertEquals(if (requested) "1" else null, environment)
            assertEquals(listOf("marker", if (requested) "set" else "unset", "read", "log"), order)
            assertEquals(listOf("MUL_MAT_L_KERNEL_PROBE applied=true disableMulMatL=$requested"), logs)
        }
    }

}
