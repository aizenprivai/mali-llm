package com.malillm.core.model

import kotlinx.serialization.Serializable

@Serializable
enum class InferenceProfile(
    val displayName: String,
    val subtitle: String,
    val temperature: Float,
    val topP: Float,
    val topK: Int,
    val minP: Float,
    val repeatPenalty: Float,
    val presencePenalty: Float,
    val maxTokens: Int,
    val contextLength: Int,
    val enableThinking: Boolean
) {
    FAST(
        displayName = "Rapide",
        subtitle = "Réponses concises, latence minimale",
        temperature = 0.45f,
        topP = 0.85f,
        topK = 24,
        minP = 0.05f,
        repeatPenalty = 1.05f,
        presencePenalty = 0.0f,
        maxTokens = 384,
        contextLength = 2048,
        enableThinking = false
    ),
    BALANCED(
        displayName = "Équilibré",
        subtitle = "Polyvalent pour chat, code et français",
        temperature = 0.65f,
        topP = 0.90f,
        topK = 40,
        minP = 0.03f,
        repeatPenalty = 1.08f,
        presencePenalty = 0.1f,
        maxTokens = 1024,
        contextLength = 4096,
        enableThinking = false
    ),
    HIGH_FIDELITY(
        displayName = "Haute fidélité",
        subtitle = "Raisonnement approfondi, température basse",
        temperature = 0.25f,
        topP = 0.92f,
        topK = 32,
        minP = 0.02f,
        repeatPenalty = 1.04f,
        presencePenalty = 0.0f,
        maxTokens = 2048,
        contextLength = 4096,
        enableThinking = true
    ),
    LONG_CONTEXT(
        displayName = "Long contexte",
        subtitle = "Fenêtre 8K–16K tokens pour longs documents",
        temperature = 0.55f,
        topP = 0.90f,
        topK = 40,
        minP = 0.03f,
        repeatPenalty = 1.06f,
        presencePenalty = 0.15f,
        maxTokens = 1536,
        contextLength = 8192,
        enableThinking = false
    ),
    CUSTOM(
        displayName = "Personnalisé",
        subtitle = "Réglages manuels avancés",
        temperature = 0.65f,
        topP = 0.90f,
        topK = 40,
        minP = 0.03f,
        repeatPenalty = 1.08f,
        presencePenalty = 0.1f,
        maxTokens = 1024,
        contextLength = 4096,
        enableThinking = false
    )
}

@Serializable
data class GenerationConfig(
    val profile: InferenceProfile = InferenceProfile.BALANCED,
    val temperature: Float = 0.65f,
    val topP: Float = 0.90f,
    val topK: Int = 40,
    val minP: Float = 0.03f,
    val presencePenalty: Float = 0.10f,
    val repeatPenalty: Float = 1.08f,
    val maxTokens: Int = 1024,
    val contextLength: Int = 4096,
    val seed: Long = 0L, // 0 = random
    val enableThinking: Boolean = false,
    val useCpuBackend: Boolean = false,
    val systemPrompt: String = ""
) {
    fun applyProfile(p: InferenceProfile): GenerationConfig = copy(
        profile = p,
        temperature = p.temperature,
        topP = p.topP,
        topK = p.topK,
        minP = p.minP,
        repeatPenalty = p.repeatPenalty,
        presencePenalty = p.presencePenalty,
        maxTokens = p.maxTokens,
        contextLength = p.contextLength,
        enableThinking = p.enableThinking
    )
}

@Serializable
data class ModelCapabilities(
    val supportsCpuBackend: Boolean = false,
    val supportsThinking: Boolean = true,
    val implicitThinking: Boolean = false,
    val maxContextLength: Int = 16384,
    val supportsSeed: Boolean = true,
    val supportsMinP: Boolean = true,
    val supportsPresencePenalty: Boolean = true
)

@Serializable
data class ChatTurn(
    val role: String,
    val content: String
)

@Serializable
data class MessageStats(
    val modelId: String = "",
    val modelName: String = "",
    val promptTokens: Int = 0,
    val kvReusedTokens: Int = 0,
    val genTokens: Int = 0,
    val prefillMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val prefillTokS: Double = 0.0,
    val decodeTokS: Double = 0.0,
    val gpuMb: Double = 0.0
)

@Serializable
data class EngineHealth(
    val initialized: Boolean = false,
    val vulkanOk: Boolean = false,
    val vulkanError: String = "",
    val deviceName: String = "Non initialisé",
    val subgroupSize: Int = 0,
    val hasFp16: Boolean = false,
    val hasSdot: Boolean = false,
    val activeModelId: String = "",
    val activeModelName: String = "Aucun modèle chargé",
    val quant: String = "",
    val backendMode: String = "gpu",
    val supportsCpu: Boolean = false,
    val implicitThink: Boolean = false,
    val layers: Int = 0,
    val dim: Int = 0,
    val maxSeqLen: Int = 0,
    val kvUsedTokens: Int = 0,
    val kvCacheMb: Double = 0.0,
    val gpuMb: Double = 0.0
)

@Serializable
data class EngineLogEntry(
    val timestampMs: Long,
    val level: String,
    val message: String
)

@Serializable
data class TokenPiece(
    val id: Int,
    val text: String,
    val byteLength: Int
)

@Serializable
data class TokenizeResult(
    val ok: Boolean,
    val vocabSize: Int = 0,
    val chatMode: Int = 0,
    val count: Int = 0,
    val tokens: List<TokenPiece> = emptyList(),
    val error: String? = null
)

@Serializable
data class BenchmarkResult(
    val ok: Boolean,
    val modelId: String = "",
    val modelName: String = "",
    val quant: String = "",
    val backend: String = "gpu",
    val deviceName: String = "",
    val promptTokens: Int = 0,
    val genTokens: Int = 0,
    val prefillMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val prefillTokS: Double = 0.0,
    val decodeTokS: Double = 0.0,
    val gpuMb: Double = 0.0,
    val kvCacheMb: Double = 0.0,
    val timestampMs: Long = System.currentTimeMillis(),
    val error: String? = null
)
