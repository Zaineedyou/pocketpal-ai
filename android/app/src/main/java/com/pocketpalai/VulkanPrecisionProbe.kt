package com.pocketpal

/** Process-start Vulkan policy and isolated diagnostics, before native loading. */
internal object VulkanPrecisionProbe {
    const val MARKER_FILE = "vulkan-disable-f16"
    const val ENVIRONMENT_KEY = "GGML_VK_DISABLE_F16"
    const val DIAGNOSTIC = "FP16_PRECISION_PROBE"
    const val MMVQ_MARKER_FILE = "vulkan-disable-mmvq"
    const val MMVQ_ENVIRONMENT_KEY = "GGML_VK_DISABLE_MMVQ"
    const val MMVQ_DIAGNOSTIC = "MMVQ_KERNEL_PROBE"
    const val COOPMAT_MARKER_FILE = "vulkan-disable-coopmat"
    const val COOPMAT_ENVIRONMENT_KEY = "GGML_VK_DISABLE_COOPMAT"
    const val COOPMAT_DIAGNOSTIC = "COOPMAT_KERNEL_PROBE"
    const val MUL_MAT_L_MARKER_FILE = "vulkan-disable-mul-mat-l"
    const val MUL_MAT_L_ENVIRONMENT_KEY = "GGML_VK_DISABLE_MUL_MAT_L"
    const val MUL_MAT_L_DIAGNOSTIC = "MUL_MAT_L_KERNEL_PROBE"

    /** Enable the native Mali-G925 policy without reading any Probe marker. */
    fun configureOrdinaryMatmul(
        debug: Boolean,
        experimentalVulkan: Boolean,
        applicationId: String,
        applyPolicy: () -> Unit,
        policyPresent: () -> Boolean,
        log: (String) -> Unit,
    ) {
        if (!debug || !experimentalVulkan || applicationId != "com.pocketpalai.vulkan") {
            return
        }
        try {
            applyPolicy()
            // This confirms the environment request, not actual GPU offload.
            // Native MATMUL_TILES reports the resulting hardware-specific mode.
            log("MATMUL_TILE_POLICY requested=${policyPresent()} scope=Mali-G925")
        } catch (error: Exception) {
            log("MATMUL_TILE_POLICY requested=false failure=${error.javaClass.simpleName}")
        }
    }

    fun configure(
        debug: Boolean,
        experimentalVulkan: Boolean,
        applicationId: String,
        markerExists: () -> Boolean,
        applyOverride: () -> Unit,
        restoreDefault: () -> Unit,
        overridePresent: () -> Boolean,
        log: (String) -> Unit,
        diagnostic: String = DIAGNOSTIC,
        stateName: String = "disableF16",
    ) {
        if (!debug || !experimentalVulkan || applicationId != "com.pocketpalai.vulkan.probe") {
            return
        }
        try {
            val requested = markerExists()
            // The backend checks presence, so setting "0" is not a baseline.
            if (requested) applyOverride() else restoreDefault()
            val applied = overridePresent() == requested
            log("$diagnostic applied=$applied $stateName=$requested")
        } catch (error: Exception) {
            // Do not convert a diagnostic experiment into a startup crash.
            // The host must reject this state instead of timing a wrong mode.
            log("$diagnostic applied=false failure=${error.javaClass.simpleName}")
        }
    }
}
