package com.malillm.core.inference

import com.malillm.core.model.BenchmarkResult
import com.malillm.core.model.ChatTurn
import com.malillm.core.model.EngineHealth
import com.malillm.core.model.EngineLogEntry
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.LocalModel
import com.malillm.core.model.MessageStats
import com.malillm.core.model.ModelCapabilities
import com.malillm.core.model.TokenizeResult
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

sealed interface InferenceEvent {
    data class Prefill(
        val promptTokens: Int,
        val prefillMs: Double,
        val prefillTokS: Double
    ) : InferenceEvent

    data class Token(
        val text: String,
        val tokenId: Int,
        val decodeTokS: Double,
        val generatedTokens: Int
    ) : InferenceEvent

    data class Completed(
        val stats: MessageStats,
        val aborted: Boolean
    ) : InferenceEvent

    data class Error(val message: String) : InferenceEvent
}

data class ModelSwitchResult(
    val ok: Boolean,
    val modelId: String = "",
    val modelName: String = "",
    val loadMs: Double = 0.0,
    val gpuMb: Double = 0.0,
    val kvCacheMb: Double = 0.0,
    val error: String? = null
)

/**
 * High-level engine abstraction decoupling UI & feature modules from JNI/Vulkan.
 * Replacing the underlying inference runtime requires implementing only this contract.
 */
interface InferenceEngine {
    val health: StateFlow<EngineHealth>
    val models: StateFlow<List<LocalModel>>
    val logs: StateFlow<List<EngineLogEntry>>
    val isGenerating: StateFlow<Boolean>
    val isSwitchingModel: StateFlow<Boolean>

    suspend fun initialize(shaderDir: String, modelsDir: String): EngineHealth
    suspend fun rescanModels(extraDir: String? = null): List<LocalModel>
    suspend fun selectModel(
        modelIdOrPath: String,
        tokenizerPath: String? = null,
        contextLength: Int = 4096,
        useCpu: Boolean = false
    ): ModelSwitchResult
    suspend fun unloadModel()
    suspend fun resetCache()
    fun abortGeneration()
    fun generateChat(turns: List<ChatTurn>, config: GenerationConfig): Flow<InferenceEvent>
    suspend fun runBenchmark(prompt: String, genTokens: Int = 64): BenchmarkResult
    suspend fun tokenize(text: String): TokenizeResult
    suspend fun refreshHealth(): EngineHealth
    suspend fun refreshLogs(): List<EngineLogEntry>
    fun activeCapabilities(): ModelCapabilities
    fun close()
}
