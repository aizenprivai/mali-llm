package com.malillm.core.inference

/**
 * Low-level JNI declarations mapped 1:1 to `jni/mali_llm_jni.c`.
 * Consumers should depend on [InferenceEngine], never directly on [NativeBridge].
 */
object NativeBridge {
    @Volatile
    var isNativeLibraryLoaded: Boolean = false
        private set

    @Volatile
    var loadError: String? = null
        private set

    init {
        try {
            System.loadLibrary("mali_llm_jni")
            isNativeLibraryLoaded = true
        } catch (t: Throwable) {
            isNativeLibraryLoaded = false
            loadError = t.message ?: t.javaClass.simpleName
        }
    }

    interface StreamCallback {
        fun onPrefill(promptTokens: Int, prefillMs: Double, prefillTokS: Double)
        fun onToken(piece: String, tokenId: Int, decodeTokS: Double, genTokens: Int): Boolean
    }

    @JvmStatic external fun nativeInit(shaderDir: String, modelsDir: String): Long
    @JvmStatic external fun nativeDestroy(handle: Long)
    @JvmStatic external fun nativeRescan(handle: Long, extraDir: String?)
    @JvmStatic external fun nativeListModelsJson(handle: Long): String
    @JvmStatic external fun nativeGetHealthJson(handle: Long): String
    @JvmStatic external fun nativeSelectModel(
        handle: Long,
        modelIdOrPath: String,
        tokPath: String?,
        ctxLen: Int,
        useCpu: Boolean
    ): String
    @JvmStatic external fun nativeUnloadModel(handle: Long)
    @JvmStatic external fun nativeResetCache(handle: Long)
    @JvmStatic external fun nativeAbort(handle: Long)
    @JvmStatic external fun nativeGenerateChat(
        handle: Long,
        roles: Array<String>,
        contents: Array<String>,
        temperature: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        presencePenalty: Float,
        repeatPenalty: Float,
        maxTokens: Int,
        enableThinking: Boolean,
        seed: Long,
        callback: StreamCallback?
    ): String
    @JvmStatic external fun nativeRunBenchmark(handle: Long, prompt: String, genTokens: Int): String
    @JvmStatic external fun nativeTokenize(handle: Long, text: String): String
    @JvmStatic external fun nativeGetLogsJson(handle: Long): String
}
