package com.malillm.core.inference

import com.malillm.core.model.BenchmarkResult
import com.malillm.core.model.ChatTurn
import com.malillm.core.model.EngineHealth
import com.malillm.core.model.EngineLogEntry
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.LocalModel
import com.malillm.core.model.MaliHeaderParser
import com.malillm.core.model.MessageStats
import com.malillm.core.model.ModelCapabilities
import com.malillm.core.model.ModelFormat
import com.malillm.core.model.ModelMetadata
import com.malillm.core.model.ModelStatus
import com.malillm.core.model.TokenPiece
import com.malillm.core.model.TokenizeResult
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/**
 * Production JNI implementation backed by `libmali_llm_jni.so` (C11 + Vulkan 1.3 Mali-G720).
 * All GPU/Vulkan calls execute strictly on a dedicated single-thread dispatcher so the Android
 * UI thread is never blocked and Vulkan command buffers remain thread-confined.
 */
class JniInferenceEngine : InferenceEngine {
    private val json = Json { ignoreUnknownKeys = true; isLenient = true }
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "mali-vulkan-engine").apply { isDaemon = true }
    }
    private val engineDispatcher = executor.asCoroutineDispatcher()
    private val nativeHandle = AtomicLong(0L)

    private val _health = MutableStateFlow(EngineHealth())
    override val health: StateFlow<EngineHealth> = _health.asStateFlow()

    private val _models = MutableStateFlow<List<LocalModel>>(emptyList())
    override val models: StateFlow<List<LocalModel>> = _models.asStateFlow()

    private val _logs = MutableStateFlow<List<EngineLogEntry>>(emptyList())
    override val logs: StateFlow<List<EngineLogEntry>> = _logs.asStateFlow()

    private val _isGenerating = MutableStateFlow(false)
    override val isGenerating: StateFlow<Boolean> = _isGenerating.asStateFlow()

    private val _isSwitchingModel = MutableStateFlow(false)
    override val isSwitchingModel: StateFlow<Boolean> = _isSwitchingModel.asStateFlow()

    override suspend fun initialize(shaderDir: String, modelsDir: String): EngineHealth =
        withContext(engineDispatcher) {
            if (!NativeBridge.isNativeLibraryLoaded) {
                val err = EngineHealth(
                    initialized = false,
                    vulkanOk = false,
                    vulkanError = "Bibliothèque native indisponible : ${NativeBridge.loadError ?: "inconnu"}",
                    deviceName = "Indisponible"
                )
                _health.value = err
                return@withContext err
            }
            if (nativeHandle.get() == 0L) {
                val h = NativeBridge.nativeInit(shaderDir, modelsDir)
                nativeHandle.set(h)
            }
            val hState = refreshHealthInternal()
            refreshModelsInternal()
            refreshLogsInternal()
            hState
        }

    override suspend fun rescanModels(extraDir: String?): List<LocalModel> =
        withContext(engineDispatcher) {
            val h = nativeHandle.get()
            if (h == 0L) return@withContext emptyList()
            NativeBridge.nativeRescan(h, extraDir)
            val list = refreshModelsInternal()
            refreshLogsInternal()
            list
        }

    override suspend fun selectModel(
        modelIdOrPath: String,
        tokenizerPath: String?,
        contextLength: Int,
        useCpu: Boolean
    ): ModelSwitchResult = withContext(engineDispatcher) {
        val h = nativeHandle.get()
        if (h == 0L) return@withContext ModelSwitchResult(ok = false, error = "Moteur non initialisé")
        _isSwitchingModel.value = true
        try {
            val raw = NativeBridge.nativeSelectModel(h, modelIdOrPath, tokenizerPath, contextLength, useCpu)
            val obj = parseObj(raw)
            val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
            refreshHealthInternal()
            refreshModelsInternal()
            refreshLogsInternal()
            if (ok) {
                ModelSwitchResult(
                    ok = true,
                    modelId = obj["model_id"]?.jsonPrimitive?.content ?: "",
                    modelName = obj["model"]?.jsonPrimitive?.content ?: "",
                    loadMs = obj["load_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    gpuMb = obj["gpu_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    kvCacheMb = obj["kv_cache_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                )
            } else {
                ModelSwitchResult(
                    ok = false,
                    error = obj?.get("error")?.jsonPrimitive?.content ?: "Échec du chargement du modèle"
                )
            }
        } finally {
            _isSwitchingModel.value = false
        }
    }

    override suspend fun unloadModel() = withContext(engineDispatcher) {
        val h = nativeHandle.get()
        if (h != 0L) {
            NativeBridge.nativeUnloadModel(h)
            refreshHealthInternal()
            refreshModelsInternal()
            refreshLogsInternal()
        }
    }

    override suspend fun resetCache() = withContext(engineDispatcher) {
        val h = nativeHandle.get()
        if (h != 0L) {
            NativeBridge.nativeResetCache(h)
            refreshHealthInternal()
            refreshLogsInternal()
        }
    }

    override fun abortGeneration() {
        val h = nativeHandle.get()
        if (h != 0L) NativeBridge.nativeAbort(h)
    }

    override fun generateChat(
        turns: List<ChatTurn>,
        config: GenerationConfig
    ): Flow<InferenceEvent> = callbackFlow {
        val h = nativeHandle.get()
        if (h == 0L) {
            trySend(InferenceEvent.Error("Moteur natif non initialisé"))
            close()
            return@callbackFlow
        }
        _isGenerating.value = true
        try {
            val roles = turns.map { it.role }.toTypedArray()
            val contents = turns.map { it.content }.toTypedArray()
            val cb = object : NativeBridge.StreamCallback {
                override fun onPrefill(promptTokens: Int, prefillMs: Double, prefillTokS: Double) {
                    trySend(InferenceEvent.Prefill(promptTokens, prefillMs, prefillTokS))
                }

                override fun onToken(
                    piece: String,
                    tokenId: Int,
                    decodeTokS: Double,
                    genTokens: Int
                ): Boolean {
                    trySend(InferenceEvent.Token(piece, tokenId, decodeTokS, genTokens))
                    return !isClosedForSend
                }
            }
            val raw = NativeBridge.nativeGenerateChat(
                h,
                roles,
                contents,
                config.temperature,
                config.topP,
                config.topK,
                config.minP,
                config.presencePenalty,
                config.repeatPenalty,
                config.maxTokens,
                config.enableThinking,
                config.seed,
                cb
            )
            val obj = parseObj(raw)
            val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
            refreshHealthInternal()
            refreshLogsInternal()
            if (ok) {
                val stats = MessageStats(
                    modelId = obj["model_id"]?.jsonPrimitive?.content ?: "",
                    modelName = obj["model"]?.jsonPrimitive?.content ?: "",
                    promptTokens = obj["prompt_tokens"]?.jsonPrimitive?.intOrNull ?: 0,
                    kvReusedTokens = obj["kv_reused"]?.jsonPrimitive?.intOrNull ?: 0,
                    genTokens = obj["gen_tokens"]?.jsonPrimitive?.intOrNull ?: 0,
                    prefillMs = obj["prefill_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    decodeMs = obj["decode_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    prefillTokS = obj["prefill_tok_s"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    decodeTokS = obj["decode_tok_s"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                    gpuMb = obj["gpu_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                )
                val aborted = obj["aborted"]?.jsonPrimitive?.booleanOrNull == true
                trySend(InferenceEvent.Completed(stats, aborted))
            } else {
                trySend(
                    InferenceEvent.Error(
                        obj?.get("error")?.jsonPrimitive?.content ?: "Erreur d'inférence"
                    )
                )
            }
        } catch (t: Throwable) {
            trySend(InferenceEvent.Error(t.message ?: "Exception native JNI"))
        } finally {
            _isGenerating.value = false
            close()
        }
        awaitClose { abortGeneration() }
    }.buffer(kotlinx.coroutines.channels.Channel.UNLIMITED).flowOn(engineDispatcher)

    override suspend fun runBenchmark(prompt: String, genTokens: Int): BenchmarkResult =
        withContext(engineDispatcher) {
            val h = nativeHandle.get()
            if (h == 0L) return@withContext BenchmarkResult(ok = false, error = "Moteur non initialisé")
            _isGenerating.value = true
            try {
                val raw = NativeBridge.nativeRunBenchmark(h, prompt, genTokens)
                val obj = parseObj(raw)
                refreshHealthInternal()
                refreshLogsInternal()
                val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
                if (!ok) {
                    BenchmarkResult(
                        ok = false,
                        error = obj?.get("error")?.jsonPrimitive?.content ?: "Benchmark échoué"
                    )
                } else {
                    BenchmarkResult(
                        ok = true,
                        modelId = obj["model_id"]?.jsonPrimitive?.content ?: "",
                        modelName = obj["model"]?.jsonPrimitive?.content ?: "",
                        quant = obj["quant"]?.jsonPrimitive?.content ?: "",
                        backend = obj["backend"]?.jsonPrimitive?.content ?: "gpu",
                        deviceName = obj["device"]?.jsonPrimitive?.content ?: "",
                        promptTokens = obj["prompt_tokens"]?.jsonPrimitive?.intOrNull ?: 0,
                        genTokens = obj["gen_tokens"]?.jsonPrimitive?.intOrNull ?: 0,
                        prefillMs = obj["prefill_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                        decodeMs = obj["decode_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                        prefillTokS = obj["prefill_tok_s"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                        decodeTokS = obj["decode_tok_s"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                        gpuMb = obj["gpu_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
                        kvCacheMb = obj["kv_cache_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                    )
                }
            } finally {
                _isGenerating.value = false
            }
        }

    override suspend fun tokenize(text: String): TokenizeResult = withContext(engineDispatcher) {
        val h = nativeHandle.get()
        if (h == 0L) return@withContext TokenizeResult(ok = false, error = "Moteur non initialisé")
        val raw = NativeBridge.nativeTokenize(h, text)
        val obj = parseObj(raw) ?: return@withContext TokenizeResult(ok = false, error = "JSON invalide")
        val ok = obj["ok"]?.jsonPrimitive?.booleanOrNull == true
        if (!ok) {
            return@withContext TokenizeResult(
                ok = false,
                error = obj["error"]?.jsonPrimitive?.content ?: "Chargez un modèle d'abord"
            )
        }
        val tokens = obj["tokens"]?.jsonArray?.mapNotNull { el ->
            val o = el.jsonObject
            TokenPiece(
                id = o["id"]?.jsonPrimitive?.intOrNull ?: 0,
                text = o["text"]?.jsonPrimitive?.content ?: "",
                byteLength = o["bytes"]?.jsonPrimitive?.intOrNull ?: 0
            )
        } ?: emptyList()

        TokenizeResult(
            ok = true,
            vocabSize = obj["vocab_size"]?.jsonPrimitive?.intOrNull ?: 0,
            chatMode = obj["chat_mode"]?.jsonPrimitive?.intOrNull ?: 0,
            count = obj["count"]?.jsonPrimitive?.intOrNull ?: tokens.size,
            tokens = tokens
        )
    }

    override suspend fun refreshHealth(): EngineHealth = withContext(engineDispatcher) {
        refreshHealthInternal()
    }

    override suspend fun refreshLogs(): List<EngineLogEntry> = withContext(engineDispatcher) {
        refreshLogsInternal()
    }

    override fun activeCapabilities(): ModelCapabilities {
        val h = _health.value
        val activeModel = _models.value.firstOrNull { it.isActive }
        val maxPos = activeModel?.metadata?.maxPosEmbed?.coerceAtMost(16384) ?: 16384
        return ModelCapabilities(
            supportsCpuBackend = h.supportsCpu,
            supportsThinking = true,
            implicitThinking = h.implicitThink,
            maxContextLength = maxOf(2048, maxPos),
            supportsSeed = true,
            supportsMinP = true,
            supportsPresencePenalty = true
        )
    }

    override fun close() {
        val h = nativeHandle.getAndSet(0L)
        if (h != 0L) {
            NativeBridge.nativeAbort(h)
            executor.execute {
                NativeBridge.nativeDestroy(h)
                executor.shutdown()
            }
        } else {
            executor.shutdown()
        }
    }

    private fun refreshHealthInternal(): EngineHealth {
        val h = nativeHandle.get()
        if (h == 0L) return _health.value
        val obj = parseObj(NativeBridge.nativeGetHealthJson(h)) ?: return _health.value
        val state = EngineHealth(
            initialized = true,
            vulkanOk = obj["vulkan_ok"]?.jsonPrimitive?.booleanOrNull == true,
            vulkanError = obj["vulkan_error"]?.jsonPrimitive?.content ?: "",
            deviceName = obj["device"]?.jsonPrimitive?.content ?: "ARM64 CPU",
            subgroupSize = obj["subgroup_size"]?.jsonPrimitive?.intOrNull ?: 0,
            hasFp16 = obj["has_fp16"]?.jsonPrimitive?.booleanOrNull == true,
            hasSdot = obj["sdot"]?.jsonPrimitive?.booleanOrNull == true,
            activeModelId = obj["model_id"]?.jsonPrimitive?.content ?: "",
            activeModelName = obj["model"]?.jsonPrimitive?.content ?: "Aucun modèle",
            quant = obj["quant"]?.jsonPrimitive?.content ?: "",
            backendMode = obj["backend"]?.jsonPrimitive?.content ?: "gpu",
            supportsCpu = obj["supports_cpu"]?.jsonPrimitive?.booleanOrNull == true,
            implicitThink = obj["implicit_think"]?.jsonPrimitive?.booleanOrNull == true,
            layers = obj["layers"]?.jsonPrimitive?.intOrNull ?: 0,
            dim = obj["dim"]?.jsonPrimitive?.intOrNull ?: 0,
            maxSeqLen = obj["max_seq_len"]?.jsonPrimitive?.intOrNull ?: 0,
            kvUsedTokens = obj["kv_used_tokens"]?.jsonPrimitive?.intOrNull ?: 0,
            kvCacheMb = obj["kv_cache_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0,
            gpuMb = obj["gpu_mb"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        )
        _health.value = state
        return state
    }

    private fun refreshModelsInternal(): List<LocalModel> {
        val h = nativeHandle.get()
        if (h == 0L) return emptyList()
        val obj = parseObj(NativeBridge.nativeListModelsJson(h)) ?: return emptyList()
        val arr = obj["models"]?.jsonArray ?: return emptyList()
        val list = arr.map { el ->
            val m = el.jsonObject
            val path = m["path"]?.jsonPrimitive?.content ?: ""
            val tokPath = m["tok_path"]?.jsonPrimitive?.content ?: ""
            val available = m["available"]?.jsonPrimitive?.booleanOrNull == true
            val unavailReason = m["unavail_reason"]?.jsonPrimitive?.content ?: ""
            val formatStr = m["format"]?.jsonPrimitive?.content ?: ""
            val sizeBytes = m["size_bytes"]?.jsonPrimitive?.longOrNull ?: 0L
            val parsedMeta = if (path.isNotBlank()) MaliHeaderParser.inspectFile(File(path)) else null

            val meta = parsedMeta ?: ModelMetadata(
                format = ModelFormat.fromLabel(formatStr),
                arch = m["arch"]?.jsonPrimitive?.content ?: "",
                quant = m["quant"]?.jsonPrimitive?.content ?: "",
                layers = m["layers"]?.jsonPrimitive?.intOrNull ?: 0,
                dim = m["dim"]?.jsonPrimitive?.intOrNull ?: 0,
                ffnDim = m["ffn_dim"]?.jsonPrimitive?.intOrNull ?: 0,
                heads = m["heads"]?.jsonPrimitive?.intOrNull ?: 0,
                kvHeads = m["kv_heads"]?.jsonPrimitive?.intOrNull ?: 0,
                vocabSize = m["vocab_size"]?.jsonPrimitive?.intOrNull ?: 0,
                maxPosEmbed = m["max_pos_embed"]?.jsonPrimitive?.intOrNull ?: 4096,
                fileSizeBytes = sizeBytes,
                expectedFileSizeBytes = sizeBytes,
                isIntact = available
            )
            val status = when {
                available -> ModelStatus.READY
                unavailReason.contains("Truncated", true) || unavailReason.contains("corrupt", true) ->
                    ModelStatus.INCOMPLETE
                unavailReason.contains("Tokenizer", true) -> ModelStatus.INSTALLED_NO_TOKENIZER
                else -> ModelStatus.UNAVAILABLE
            }
            LocalModel(
                id = m["id"]?.jsonPrimitive?.content ?: "",
                name = m["name"]?.jsonPrimitive?.content ?: "",
                path = path,
                tokenizerPath = tokPath,
                format = ModelFormat.fromLabel(formatStr),
                arch = m["arch"]?.jsonPrimitive?.content ?: "",
                quant = m["quant"]?.jsonPrimitive?.content ?: "",
                backend = m["backend"]?.jsonPrimitive?.content ?: "Vulkan 1.3",
                description = m["description"]?.jsonPrimitive?.content ?: "",
                perfHint = m["perf_hint"]?.jsonPrimitive?.content ?: "",
                status = status,
                unavailableReason = unavailReason,
                metadata = meta,
                supportsCpu = m["supports_cpu"]?.jsonPrimitive?.booleanOrNull == true,
                isActive = m["active"]?.jsonPrimitive?.booleanOrNull == true
            )
        }
        _models.value = list
        return list
    }

    private fun refreshLogsInternal(): List<EngineLogEntry> {
        val h = nativeHandle.get()
        if (h == 0L) return emptyList()
        val raw = NativeBridge.nativeGetLogsJson(h)
        val arr = runCatching { json.parseToJsonElement(raw) as? JsonArray }.getOrNull() ?: return emptyList()
        val entries = arr.mapNotNull { el ->
            val o = el as? JsonObject ?: return@mapNotNull null
            EngineLogEntry(
                timestampMs = o["ts"]?.jsonPrimitive?.longOrNull ?: 0L,
                level = o["level"]?.jsonPrimitive?.content ?: "INFO",
                message = o["msg"]?.jsonPrimitive?.content ?: ""
            )
        }
        _logs.value = entries
        return entries
    }

    private fun parseObj(raw: String): JsonObject? =
        runCatching { json.parseToJsonElement(raw) as? JsonObject }.getOrNull()
}
