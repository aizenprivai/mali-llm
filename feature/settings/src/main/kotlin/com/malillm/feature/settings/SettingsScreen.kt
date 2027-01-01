package com.malillm.feature.settings

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.model.InferenceProfile
import com.malillm.core.ui.AppThemeMode
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette
import kotlinx.coroutines.launch

@Composable
fun SettingsScreen(
    viewModel: SettingsViewModel,
    onBack: () -> Unit,
    onExportBackup: (String) -> Unit,
    onRequestImportBackup: () -> Unit
) {
    val palette = LocalMaliPalette.current
    val scope = rememberCoroutineScope()
    val prefs by viewModel.preferences.collectAsState()
    val health by viewModel.health.collectAsState()
    val status by viewModel.status.collectAsState()
    val caps = remember(health) { viewModel.capabilities() }
    val gen = prefs.generation

    var seedText by remember(gen.seed) { mutableStateOf(if (gen.seed == 0L) "" else gen.seed.toString()) }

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
            Text("Paramètres", style = MaterialTheme.typography.titleMedium, color = palette.textPrimary)
        }

        LazyColumn(
            contentPadding = PaddingValues(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
        ) {
            if (!status.isNullOrBlank()) {
                item {
                    Text(
                        text = status ?: "",
                        color = palette.accent,
                        fontSize = 13.sp,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(palette.accent.copy(alpha = 0.14f))
                            .clickable { viewModel.clearStatus() }
                            .padding(10.dp)
                    )
                }
            }

            // Appearance
            item {
                SectionCard("Apparence") {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        AppThemeMode.entries.forEach { mode ->
                            FilterChip(
                                selected = prefs.themeMode == mode,
                                onClick = { viewModel.setTheme(mode) },
                                label = { Text(mode.label) }
                            )
                        }
                    }
                }
            }

            // Profiles
            item {
                SectionCard("Profils d'inférence") {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        InferenceProfile.entries.forEach { p ->
                            FilterChip(
                                selected = gen.profile == p,
                                onClick = { viewModel.applyProfile(p) },
                                label = { Text(p.displayName, fontSize = 12.5.sp) }
                            )
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(gen.profile.subtitle, color = palette.textSecondary, fontSize = 12.sp)
                    if (health.activeModelId.isNotBlank()) {
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(
                            onClick = viewModel::saveProfileForActiveModel,
                            shape = RoundedCornerShape(10.dp)
                        ) {
                            Text("Enregistrer ce profil pour ${health.activeModelName}", color = palette.accent, fontSize = 12.sp)
                        }
                    }
                }
            }

            // Sampling sliders
            item {
                SectionCard("Paramètres de génération") {
                    ParamSlider("Température", gen.temperature, 0f..1.5f, String.format("%.2f", gen.temperature)) { v ->
                        viewModel.updateGeneration { it.copy(temperature = v) }
                    }
                    ParamSlider("Top-p", gen.topP, 0.1f..1.0f, String.format("%.2f", gen.topP)) { v ->
                        viewModel.updateGeneration { it.copy(topP = v) }
                    }
                    ParamSlider("Top-k", gen.topK.toFloat(), 0f..100f, "${gen.topK}") { v ->
                        viewModel.updateGeneration { it.copy(topK = v.toInt()) }
                    }
                    if (caps.supportsMinP) {
                        ParamSlider("Min-p", gen.minP, 0f..0.25f, String.format("%.2f", gen.minP)) { v ->
                            viewModel.updateGeneration { it.copy(minP = v) }
                        }
                    }
                    ParamSlider("Repeat penalty", gen.repeatPenalty, 1.0f..1.4f, String.format("%.2f", gen.repeatPenalty)) { v ->
                        viewModel.updateGeneration { it.copy(repeatPenalty = v) }
                    }
                    if (caps.supportsPresencePenalty) {
                        ParamSlider("Presence penalty", gen.presencePenalty, 0f..1.0f, String.format("%.2f", gen.presencePenalty)) { v ->
                            viewModel.updateGeneration { it.copy(presencePenalty = v) }
                        }
                    }
                    ParamSlider("Tokens max générés", gen.maxTokens.toFloat(), 64f..4096f, "${gen.maxTokens}") { v ->
                        viewModel.updateGeneration { it.copy(maxTokens = (v.toInt() / 64) * 64) }
                    }
                    Spacer(Modifier.height(6.dp))
                    Text("Taille du contexte (KV cache FP16)", color = palette.textSecondary, fontSize = 12.5.sp)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        listOf(2048, 4096, 8192, 16384).filter { it <= caps.maxContextLength }.forEach { ctx ->
                            FilterChip(
                                selected = gen.contextLength == ctx,
                                onClick = { viewModel.updateGeneration { it.copy(contextLength = ctx) } },
                                label = { Text("${ctx / 1024}K") }
                            )
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                    OutlinedTextField(
                        value = seedText,
                        onValueChange = { txt ->
                            seedText = txt.filter { it.isDigit() }
                            viewModel.updateGeneration { it.copy(seed = seedText.toLongOrNull() ?: 0L) }
                        },
                        label = { Text("Seed (vide ou 0 = aléatoire)") },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = palette.accent,
                            unfocusedBorderColor = palette.border,
                            focusedTextColor = palette.textPrimary,
                            unfocusedTextColor = palette.textPrimary
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(8.dp))
                    ToggleRow("Mode réflexion (<think>)", gen.enableThinking) { on ->
                        viewModel.updateGeneration { it.copy(enableThinking = on) }
                    }
                    if (caps.supportsCpuBackend) {
                        ToggleRow("Backend CPU de référence (au lieu de Vulkan GPU)", gen.useCpuBackend) { on ->
                            viewModel.updateGeneration { it.copy(useCpuBackend = on) }
                        }
                    }
                }
            }

            // Privacy & Backups
            item {
                SectionCard("Vie privée & Sauvegardes") {
                    ToggleRow("Fonctionnement 100 % hors-ligne (bloque tout réseau)", prefs.offlineOnly) {
                        viewModel.setOfflineOnly(it)
                    }
                    Text(
                        text = "Aucune télémétrie. Toutes les conversations restent chiffrées par le stockage Android local.",
                        color = palette.textMuted,
                        fontSize = 12.sp
                    )
                    Spacer(Modifier.height(10.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        Button(
                            onClick = { scope.launch { onExportBackup(viewModel.exportBackupJson()) } },
                            colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Exporter JSON", fontSize = 13.sp)
                        }
                        OutlinedButton(
                            onClick = onRequestImportBackup,
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Restaurer", color = palette.textPrimary, fontSize = 13.sp)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SectionCard(title: String, content: @Composable () -> Unit) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(palette.elevated)
            .border(1.dp, palette.border, RoundedCornerShape(16.dp))
            .padding(14.dp)
    ) {
        Text(title, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Spacer(Modifier.height(8.dp))
        content()
    }
}

@Composable
private fun ParamSlider(label: String, value: Float, range: ClosedFloatingPointRange<Float>, display: String, onChange: (Float) -> Unit) {
    val palette = LocalMaliPalette.current
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, color = palette.textSecondary, fontSize = 13.sp)
            Text(display, color = palette.accent, fontSize = 13.sp, fontWeight = FontWeight.Medium)
        }
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onChange,
            valueRange = range,
            colors = SliderDefaults.colors(thumbColor = palette.accent, activeTrackColor = palette.accent)
        )
    }
}

@Composable
private fun ToggleRow(label: String, checked: Boolean, onCheckedChange: (Boolean) -> Unit) {
    val palette = LocalMaliPalette.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = palette.textPrimary, fontSize = 13.5.sp, modifier = Modifier.weight(1f))
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
