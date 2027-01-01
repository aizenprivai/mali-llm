package com.malillm.core.model

import kotlinx.serialization.Serializable

@Serializable
enum class ModelFormat(val label: String) {
    MALI_V1("MALI v1"),
    MALI_V2("MALI v2"),
    MALI_V3("MALI v3"),
    MTOK_V1("MTOK v1"),
    MTOK_V2("MTOK v2"),
    UNKNOWN("Inconnu");

    companion object {
        fun fromLabel(label: String): ModelFormat = when {
            label.contains("v3", ignoreCase = true) -> MALI_V3
            label.contains("v2", ignoreCase = true) && label.contains("MTOK", true) -> MTOK_V2
            label.contains("v2", ignoreCase = true) -> MALI_V2
            label.contains("v1", ignoreCase = true) && label.contains("MTOK", true) -> MTOK_V1
            label.contains("v1", ignoreCase = true) -> MALI_V1
            else -> UNKNOWN
        }
    }
}

@Serializable
enum class ModelStatus(val label: String) {
    READY("Prêt"),
    INSTALLED_NO_TOKENIZER("Tokenizer manquant"),
    INCOMPLETE("Incomplet"),
    UNAVAILABLE("Non installé"),
    UNSUPPORTED("Incompatible")
}

@Serializable
data class ModelMetadata(
    val format: ModelFormat = ModelFormat.UNKNOWN,
    val version: Int = 0,
    val arch: String = "",
    val quant: String = "",
    val layers: Int = 0,
    val dim: Int = 0,
    val ffnDim: Int = 0,
    val heads: Int = 0,
    val kvHeads: Int = 0,
    val headDim: Int = 0,
    val vocabSize: Int = 0,
    val maxPosEmbed: Int = 4096,
    val fileSizeBytes: Long = 0L,
    val expectedFileSizeBytes: Long = 0L,
    val isIntact: Boolean = true,
    val estimatedGpuBytes: Long = 0L,
    val estimatedKv4kBytes: Long = 0L,
    val modelNameInHeader: String = ""
) {
    val estimatedRamBytes: Long
        get() = estimatedGpuBytes + estimatedKv4kBytes + (160L * 1024L * 1024L)
}

@Serializable
data class LocalModel(
    val id: String,
    val name: String,
    val path: String,
    val tokenizerPath: String = "",
    val format: ModelFormat = ModelFormat.UNKNOWN,
    val arch: String = "",
    val quant: String = "",
    val backend: String = "Vulkan 1.3",
    val description: String = "",
    val perfHint: String = "",
    val status: ModelStatus = ModelStatus.UNAVAILABLE,
    val unavailableReason: String = "",
    val metadata: ModelMetadata = ModelMetadata(),
    val supportsCpu: Boolean = false,
    val isActive: Boolean = false,
    val isDefault: Boolean = false,
    val sha256: String? = null
) {
    val isAvailable: Boolean get() = status == ModelStatus.READY
    val sizeBytes: Long get() = metadata.fileSizeBytes
}

@Serializable
data class DownloadableModel(
    val id: String,
    val name: String,
    val arch: String,
    val quant: String,
    val format: ModelFormat,
    val description: String,
    val fileName: String,
    val downloadUrl: String,
    val tokenizerFileName: String? = null,
    val tokenizerUrl: String? = null,
    val sizeBytes: Long,
    val sha256: String? = null,
    val licenseName: String,
    val licenseUrl: String,
    val sourceId: String,
    val requiresManualUrl: Boolean = false
)

/**
 * Pluggable model source contract so new repositories/mirrors can be registered
 * without modifying the Download Manager or Chat UI.
 */
interface ModelSource {
    val id: String
    val displayName: String
    val description: String
    fun catalog(): List<DownloadableModel>
}

/**
 * Default curated catalog of architectures natively supported by mali-llm.
 * No files are ever downloaded automatically; users must explicitly provide/confirm a URL
 * or import locally packed MALI checkpoints while respecting upstream model licenses.
 */
object OfficialArchitectureSource : ModelSource {
    override val id: String = "mali-official-specs"
    override val displayName: String = "Architectures mali-llm (OpenBMB & Qwen)"
    override val description: String =
        "Modèles compatibles avec le moteur Vulkan 1.3 Mali-G720 (formats MALI v1/v2/v3). " +
            "Importez un fichier local ou renseignez une URL directe HTTP/HTTPS."

    override fun catalog(): List<DownloadableModel> = listOf(
        DownloadableModel(
            id = "minicpm5-2b-q4",
            name = "MiniCPM5-2B Q4_0",
            arch = "MiniCPM5-2B",
            quant = "Q4_0",
            format = ModelFormat.MALI_V3,
            description = "42 couches GQA 8:1, 1.80 Go sur disque (~1.30 Go GPU @ 2K ctx), ~24 tok/s sur Mali-G720.",
            fileName = "minicpm5_2b_q4.bin",
            downloadUrl = "",
            tokenizerFileName = "minicpm5_tok.bin",
            sizeBytes = 1_800_646_656L,
            licenseName = "Apache-2.0 (OpenBMB MiniCPM5)",
            licenseUrl = "https://huggingface.co/openbmb/MiniCPM5-2B",
            sourceId = id,
            requiresManualUrl = true
        ),
        DownloadableModel(
            id = "minicpm5-2b-q4-q8h",
            name = "MiniCPM5-2B Q4_0 + Q8_head",
            arch = "MiniCPM5-2B",
            quant = "Q4_0+Q8_head",
            format = ModelFormat.MALI_V3,
            description = "Compromis vitesse/précision : couches Q4_0 + lm_head Q8_0 (1.93 Go, ~23 tok/s).",
            fileName = "minicpm5_2b_q4_q8h.bin",
            downloadUrl = "",
            tokenizerFileName = "minicpm5_tok.bin",
            sizeBytes = 1_934_340_096L,
            licenseName = "Apache-2.0 (OpenBMB MiniCPM5)",
            licenseUrl = "https://huggingface.co/openbmb/MiniCPM5-2B",
            sourceId = id,
            requiresManualUrl = true
        ),
        DownloadableModel(
            id = "minicpm5-2b-q8",
            name = "MiniCPM5-2B Q8_0",
            arch = "MiniCPM5-2B",
            quant = "Q8_0",
            format = ModelFormat.MALI_V3,
            description = "Fidélité quasi-BF16 (cos 0.9998) avec SDOT int8 natif (2.93 Go, ~16 tok/s).",
            fileName = "minicpm5_2b_q8.bin",
            downloadUrl = "",
            tokenizerFileName = "minicpm5_tok.bin",
            sizeBytes = 2_925_244_416L,
            licenseName = "Apache-2.0 (OpenBMB MiniCPM5)",
            licenseUrl = "https://huggingface.co/openbmb/MiniCPM5-2B",
            sourceId = id,
            requiresManualUrl = true
        ),
        DownloadableModel(
            id = "qwen3-4b-q4",
            name = "Qwen3-4B Q4_0",
            arch = "Qwen3-Dense",
            quant = "Q4_0",
            format = ModelFormat.MALI_V1,
            description = "Dense 4B 36 couches avec QK-Norm & GQA 4:1 (3.04 Go, ~15 tok/s sur Mali-G720).",
            fileName = "qwen3_4b_q4.bin",
            downloadUrl = "",
            tokenizerFileName = "qwen3_tok.bin",
            sizeBytes = 3_041_341_440L,
            licenseName = "Apache-2.0 (Qwen3)",
            licenseUrl = "https://huggingface.co/Qwen/Qwen3-4B",
            sourceId = id,
            requiresManualUrl = true
        )
    )
}

fun formatByteSize(bytes: Long): String {
    if (bytes <= 0L) return "0 o"
    val kb = bytes / 1024.0
    if (kb < 1024.0) return String.format("%.1f Ko", kb)
    val mb = kb / 1024.0
    if (mb < 1024.0) return String.format("%.1f Mo", mb)
    val gb = mb / 1024.0
    return String.format("%.2f Go", gb)
}
