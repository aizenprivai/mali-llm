package com.malillm.feature.benchmarks

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.BenchmarkRepository
import com.malillm.core.database.BenchmarkRunEntity
import com.malillm.core.inference.InferenceEngine
import com.malillm.core.inference.InferenceEvent
import com.malillm.core.model.BenchmarkResult
import com.malillm.core.model.ChatTurn
import com.malillm.core.model.EngineHealth
import com.malillm.core.model.EngineLogEntry
import com.malillm.core.model.GenerationConfig
import com.malillm.core.model.TokenizeResult
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class BenchmarksViewModel(
    private val appContext: Context,
    private val engine: InferenceEngine,
    private val benchRepo: BenchmarkRepository
) : ViewModel() {

    val health: StateFlow<EngineHealth> = engine.health
    val logs: StateFlow<List<EngineLogEntry>> = engine.logs
    val isBusy: StateFlow<Boolean> = engine.isGenerating

    val history: StateFlow<List<BenchmarkRunEntity>> = benchRepo.observeHistory()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    private val _telemetry = MutableStateFlow(DeviceTelemetryReader.read(appContext))
    val telemetry: StateFlow<DeviceTelemetrySnapshot> = _telemetry.asStateFlow()

    private val _lastBench = MutableStateFlow<BenchmarkResult?>(null)
    val lastBench: StateFlow<BenchmarkResult?> = _lastBench.asStateFlow()

    private val _tokResult = MutableStateFlow<TokenizeResult?>(null)
    val tokResult: StateFlow<TokenizeResult?> = _tokResult.asStateFlow()

    private val _playgroundOutput = MutableStateFlow("")
    val playgroundOutput: StateFlow<String> = _playgroundOutput.asStateFlow()

    private val _playgroundMetrics = MutableStateFlow("")
    val playgroundMetrics: StateFlow<String> = _playgroundMetrics.asStateFlow()

    fun refreshDiagnostics() {
        _telemetry.value = DeviceTelemetryReader.read(appContext)
        viewModelScope.launch {
            engine.refreshHealth()
            engine.refreshLogs()
        }
    }

    fun runBenchmark(prompt: String, genTokens: Int) {
        viewModelScope.launch {
            _telemetry.value = DeviceTelemetryReader.read(appContext)
            val res = engine.runBenchmark(prompt, genTokens)
            _lastBench.value = res
            if (res.ok) {
                benchRepo.record(res)
            }
            _telemetry.value = DeviceTelemetryReader.read(appContext)
        }
    }

    fun clearHistory() {
        viewModelScope.launch { benchRepo.clear() }
    }

    fun inspectTokens(text: String) {
        viewModelScope.launch {
            _tokResult.value = engine.tokenize(text)
        }
    }

    fun runPlayground(prompt: String, temperature: Float, maxTokens: Int) {
        if (prompt.isBlank()) return
        viewModelScope.launch {
            _playgroundOutput.value = ""
            _playgroundMetrics.value = "Exécution en cours…"
            val sb = StringBuilder()
            val cfg = GenerationConfig(
                temperature = temperature,
                topP = 0.9f,
                topK = 40,
                maxTokens = maxTokens,
                enableThinking = false
            )
            engine.generateChat(listOf(ChatTurn("user", prompt.trim())), cfg).collect { ev ->
                when (ev) {
                    is InferenceEvent.Token -> {
                        sb.append(ev.text)
                        _playgroundOutput.value = sb.toString()
                        _playgroundMetrics.value = String.format("%.1f tok/s · %d tok", ev.decodeTokS, ev.generatedTokens)
                    }
                    is InferenceEvent.Completed -> {
                        val s = ev.stats
                        _playgroundMetrics.value = String.format(
                            "Prefill %.1f tok/s (%.0f ms) · Decode %.1f tok/s (%d tok)",
                            s.prefillTokS, s.prefillMs, s.decodeTokS, s.genTokens
                        )
                    }
                    is InferenceEvent.Error -> {
                        _playgroundMetrics.value = "Erreur : ${ev.message}"
                    }
                    else -> Unit
                }
            }
        }
    }

    fun stopPlayground() = engine.abortGeneration()
}
