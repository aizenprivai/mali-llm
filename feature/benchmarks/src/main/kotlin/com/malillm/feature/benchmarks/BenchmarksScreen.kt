package com.malillm.feature.benchmarks

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.database.BenchmarkRunEntity
import com.malillm.core.model.formatByteSize
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private enum class DiagTab(val label: String) {
    DASHBOARD("Performances"),
    TOKENIZER("Tokenizer"),
    PLAYGROUND("Playground"),
    LOGS("Logs Vulkan")
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BenchmarksScreen(
    viewModel: BenchmarksViewModel,
    onBack: () -> Unit
) {
    val palette = LocalMaliPalette.current
    val health by viewModel.health.collectAsState()
    val telemetry by viewModel.telemetry.collectAsState()
    val history by viewModel.history.collectAsState()
    val lastBench by viewModel.lastBench.collectAsState()
    val tokResult by viewModel.tokResult.collectAsState()
    val logs by viewModel.logs.collectAsState()
    val isBusy by viewModel.isBusy.collectAsState()
    val pgOutput by viewModel.playgroundOutput.collectAsState()
    val pgMetrics by viewModel.playgroundMetrics.collectAsState()

    var activeTab by remember { mutableStateOf(DiagTab.DASHBOARD) }
    var benchTokens by remember { mutableIntStateOf(64) }
    var tokInput by remember { mutableStateOf("Bonjour Mali-G720 MC7! Vulkan 1.3 + SDOT int8.") }
    var pgPrompt by remember { mutableStateOf("Donne 3 conseils clés pour optimiser un shader compute Vulkan.") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.background)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            CircularTopButton(Icons.Outlined.ArrowBack, "Retour", onBack)
            Text(
                text = "Performances & Diagnostic",
                style = MaterialTheme.typography.titleMedium,
                color = palette.textPrimary,
                modifier = Modifier.weight(1f)
            )
            CircularTopButton(Icons.Outlined.Refresh, "Actualiser", viewModel::refreshDiagnostics)
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
                .padding(horizontal = 14.dp, vertical = 10.dp)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                DiagTab.entries.forEach { tab ->
                    FilterChip(
                        selected = activeTab == tab,
                        onClick = { activeTab = tab },
                        label = { Text(tab.label, fontSize = 12.5.sp) }
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            when (activeTab) {
                DiagTab.DASHBOARD -> {
                    LazyColumn(
                        contentPadding = PaddingValues(bottom = 24.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        item {
                            if (health.vulkanError.isNotBlank()) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(12.dp))
                                        .background(palette.danger.copy(alpha = 0.14f))
                                        .border(1.dp, palette.danger.copy(alpha = 0.4f), RoundedCornerShape(12.dp))
                                        .padding(12.dp)
                                ) {
                                    Text("Erreur Vulkan : ${health.vulkanError}", color = palette.danger, fontSize = 12.5.sp)
                                }
                                Spacer(Modifier.height(8.dp))
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                MetricTile("GPU / Backend", health.deviceName, if (health.hasSdot) "Vulkan 1.3 · SDOT" else health.backendMode, Modifier.weight(1f))
                                MetricTile("Modèle chargé", health.activeModelName, health.quant.ifBlank { "—" }, Modifier.weight(1f))
                            }
                            Spacer(Modifier.height(8.dp))
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                MetricTile(
                                    "Mémoire GPU / KV",
                                    String.format("%.0f Mo GPU", health.gpuMb),
                                    String.format("KV %.0f Mo · %d/%d tok", health.kvCacheMb, health.kvUsedTokens, health.maxSeqLen),
                                    Modifier.weight(1f)
                                )
                                MetricTile(
                                    "RAM & Thermique",
                                    "${formatByteSize(telemetry.usedRamBytes)} / ${formatByteSize(telemetry.totalRamBytes)}",
                                    telemetry.batteryTempCelsius?.let { String.format("%s · %.1f °C", telemetry.thermalStatusLabel, it) }
                                        ?: telemetry.thermalStatusLabel,
                                    Modifier.weight(1f)
                                )
                            }
                        }

                        item {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(16.dp))
                                    .background(palette.elevated)
                                    .border(1.dp, palette.border, RoundedCornerShape(16.dp))
                                    .padding(14.dp)
                            ) {
                                Text("Benchmark reproductible (greedy seed=42)", color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.5.sp)
                                Spacer(Modifier.height(6.dp))
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    listOf(32, 64, 128).forEach { n ->
                                        FilterChip(
                                            selected = benchTokens == n,
                                            onClick = { benchTokens = n },
                                            label = { Text("$n tok") }
                                        )
                                    }
                                }
                                Spacer(Modifier.height(8.dp))
                                Button(
                                    onClick = {
                                        viewModel.runBenchmark(
                                            "Explain how Vulkan compute subgroups accelerate quantized matrix-vector multiplication on ARM Mali GPUs.",
                                            benchTokens
                                        )
                                    },
                                    enabled = !isBusy && health.activeModelId.isNotBlank(),
                                    colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                                    shape = RoundedCornerShape(12.dp),
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Icon(Icons.Outlined.PlayArrow, null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(if (isBusy) "Benchmark en cours…" else "Lancer le benchmark réel")
                                }
                                lastBench?.let { b ->
                                    Spacer(Modifier.height(8.dp))
                                    if (b.ok) {
                                        val avgMs = if (b.genTokens > 0) b.decodeMs / b.genTokens else 0.0
                                        Text(
                                            text = String.format(
                                                "Decode : %.2f tok/s (%.1f ms/tok) · Prefill : %.1f tok/s (TTFT %.0f ms)",
                                                b.decodeTokS, avgMs, b.prefillTokS, b.prefillMs
                                            ),
                                            color = palette.success,
                                            fontSize = 12.5.sp,
                                            fontWeight = FontWeight.Medium
                                        )
                                    } else {
                                        Text(b.error ?: "Erreur", color = palette.danger, fontSize = 12.5.sp)
                                    }
                                }
                            }
                        }

                        item {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text("Historique mesuré (${history.size})", color = palette.textSecondary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                                if (history.isNotEmpty()) {
                                    OutlinedButton(onClick = viewModel::clearHistory) {
                                        Icon(Icons.Outlined.DeleteOutline, null, tint = palette.textSecondary, modifier = Modifier.size(15.dp))
                                        Spacer(Modifier.width(4.dp))
                                        Text("Vider", color = palette.textSecondary, fontSize = 12.sp)
                                    }
                                }
                            }
                        }

                        items(history, key = { it.id }) { run ->
                            BenchmarkHistoryRow(run)
                        }
                    }
                }

                DiagTab.TOKENIZER -> {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        OutlinedTextField(
                            value = tokInput,
                            onValueChange = { tokInput = it },
                            label = { Text("Texte à tokeniser (modèle actif)") },
                            minLines = 3,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = palette.accent,
                                unfocusedBorderColor = palette.border,
                                focusedTextColor = palette.textPrimary,
                                unfocusedTextColor = palette.textPrimary
                            ),
                            modifier = Modifier.fillMaxWidth()
                        )
                        Button(
                            onClick = { viewModel.inspectTokens(tokInput) },
                            colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text("Analyser les tokens")
                        }
                        tokResult?.let { res ->
                            if (!res.ok) {
                                Text(res.error ?: "Erreur", color = palette.warning, fontSize = 13.sp)
                            } else {
                                Text(
                                    text = "${res.count} tokens · Vocabulaire : ${res.vocabSize}",
                                    color = palette.textSecondary,
                                    fontSize = 13.sp
                                )
                                LazyColumn(modifier = Modifier.weight(1f)) {
                                    item {
                                        FlowRow(
                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                            verticalArrangement = Arrangement.spacedBy(6.dp)
                                        ) {
                                            res.tokens.forEach { piece ->
                                                Column(
                                                    modifier = Modifier
                                                        .clip(RoundedCornerShape(8.dp))
                                                        .background(palette.elevated)
                                                        .border(1.dp, palette.border, RoundedCornerShape(8.dp))
                                                        .padding(horizontal = 8.dp, vertical = 4.dp)
                                                ) {
                                                    Text(
                                                        text = piece.text.replace("\n", "↵").ifEmpty { "␣" },
                                                        color = palette.textPrimary,
                                                        fontFamily = FontFamily.Monospace,
                                                        fontSize = 13.sp
                                                    )
                                                    Text(
                                                        text = "#${piece.id}",
                                                        color = palette.accent,
                                                        fontFamily = FontFamily.Monospace,
                                                        fontSize = 10.sp
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                DiagTab.PLAYGROUND -> {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        OutlinedTextField(
                            value = pgPrompt,
                            onValueChange = { pgPrompt = it },
                            label = { Text("Prompt de test rapide") },
                            minLines = 3,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = palette.accent,
                                unfocusedBorderColor = palette.border,
                                focusedTextColor = palette.textPrimary,
                                unfocusedTextColor = palette.textPrimary
                            ),
                            modifier = Modifier.fillMaxWidth()
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(
                                onClick = { viewModel.runPlayground(pgPrompt, 0.2f, 256) },
                                enabled = !isBusy,
                                colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                                shape = RoundedCornerShape(12.dp),
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Outlined.PlayArrow, null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Exécuter")
                            }
                            if (isBusy) {
                                OutlinedButton(onClick = viewModel::stopPlayground, shape = RoundedCornerShape(12.dp)) {
                                    Icon(Icons.Outlined.Stop, null, tint = palette.danger, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("Stop", color = palette.danger)
                                }
                            }
                        }
                        if (pgMetrics.isNotBlank()) {
                            Text(pgMetrics, color = palette.accent, fontSize = 12.sp)
                        }
                        LazyColumn(
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(14.dp))
                                .background(palette.codeBackground)
                                .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                                .padding(12.dp)
                        ) {
                            item {
                                Text(
                                    text = pgOutput.ifBlank { "La sortie générée apparaîtra ici en temps réel." },
                                    color = palette.textPrimary,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 13.sp
                                )
                            }
                        }
                    }
                }

                DiagTab.LOGS -> {
                    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.getDefault()) }
                    LazyColumn(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(palette.codeBackground)
                            .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        if (logs.isEmpty()) {
                            item { Text("Aucun log moteur disponible.", color = palette.textMuted, fontSize = 12.5.sp) }
                        } else {
                            items(logs.reversed()) { entry ->
                                val color = if (entry.level == "ERROR") palette.danger else palette.textSecondary
                                Text(
                                    text = "[${fmt.format(Date(entry.timestampMs))}] ${entry.level} · ${entry.message}",
                                    color = color,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.5.sp
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun MetricTile(title: String, value: String, sub: String, modifier: Modifier = Modifier) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(14.dp))
            .background(palette.elevated)
            .border(1.dp, palette.border, RoundedCornerShape(14.dp))
            .padding(12.dp)
    ) {
        Text(title, color = palette.textMuted, fontSize = 11.5.sp)
        Spacer(Modifier.height(3.dp))
        Text(value, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, maxLines = 1)
        Spacer(Modifier.height(2.dp))
        Text(sub, color = palette.textSecondary, fontSize = 11.5.sp, maxLines = 1)
    }
}

@Composable
private fun BenchmarkHistoryRow(run: BenchmarkRunEntity) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(palette.elevated)
            .border(1.dp, palette.border, RoundedCornerShape(14.dp))
            .padding(12.dp)
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("${run.modelName} (${run.quant})", color = palette.textPrimary, fontWeight = FontWeight.Medium, fontSize = 13.5.sp)
            Text(run.backend.uppercase(), color = palette.accent, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        }
        Spacer(Modifier.height(4.dp))
        Text(
            text = String.format(
                "Decode %.2f tok/s · Prefill %.1f tok/s · TTFT %.0f ms · GPU %.0f Mo · KV %.0f Mo",
                run.decodeTokS, run.prefillTokS, run.prefillMs, run.gpuMb, run.kvCacheMb
            ),
            color = palette.textSecondary,
            fontSize = 12.sp
        )
    }
}
