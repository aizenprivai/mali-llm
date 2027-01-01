package com.malillm.feature.downloads

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.model.formatByteSize
import com.malillm.core.network.DownloadMetrics
import com.malillm.core.network.DownloadStatus
import com.malillm.core.network.DownloadTaskState
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette

@Composable
fun DownloadsScreen(
    viewModel: DownloadsViewModel,
    onBack: () -> Unit
) {
    val palette = LocalMaliPalette.current
    val tasks by viewModel.tasks.collectAsState()
    val offlineOnly by viewModel.offlineOnly.collectAsState()

    var url by remember { mutableStateOf("") }
    var fileName by remember { mutableStateOf("") }
    var sha256 by remember { mutableStateOf("") }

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
                text = "Téléchargements",
                style = MaterialTheme.typography.titleMedium,
                color = palette.textPrimary,
                modifier = Modifier.weight(1f)
            )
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
            if (offlineOnly) {
                item {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(palette.warning.copy(alpha = 0.14f))
                            .border(1.dp, palette.warning.copy(alpha = 0.4f), RoundedCornerShape(14.dp))
                            .padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Mode hors-ligne actif. Autorisez le réseau pour télécharger.",
                            color = palette.textPrimary,
                            fontSize = 12.5.sp,
                            modifier = Modifier.weight(1f)
                        )
                        Spacer(Modifier.width(8.dp))
                        OutlinedButton(onClick = { viewModel.setOfflineOnly(false) }) {
                            Text("Autoriser", color = palette.warning, fontSize = 12.sp)
                        }
                    }
                }
            }

            item {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(16.dp))
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "Téléchargement direct reprenable (HTTP Range + SHA-256)",
                        color = palette.textPrimary,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.5.sp
                    )
                    val tfColors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = palette.accent,
                        unfocusedBorderColor = palette.border,
                        focusedTextColor = palette.textPrimary,
                        unfocusedTextColor = palette.textPrimary
                    )
                    OutlinedTextField(
                        value = url,
                        onValueChange = { url = it },
                        label = { Text("URL HTTPS du fichier .bin ou tokenizer") },
                        singleLine = true,
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    OutlinedTextField(
                        value = fileName,
                        onValueChange = { fileName = it },
                        label = { Text("Nom de fichier cible (ex: minicpm5_2b_q4.bin)") },
                        singleLine = true,
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    OutlinedTextField(
                        value = sha256,
                        onValueChange = { sha256 = it },
                        label = { Text("SHA-256 attendu (optionnel)") },
                        singleLine = true,
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    Button(
                        onClick = {
                            viewModel.startCustomDownload(fileName, url, fileName, sha256)
                            url = ""
                            sha256 = ""
                        },
                        enabled = url.isNotBlank() && !offlineOnly,
                        colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Icon(Icons.Outlined.Download, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Démarrer le téléchargement")
                    }
                }
            }

            if (tasks.isNotEmpty()) {
                item {
                    Text("Tâches en cours et récentes", color = palette.textSecondary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                }
                items(tasks, key = { it.id }) { task ->
                    DownloadTaskCard(
                        task = task,
                        onPause = { viewModel.pauseTask(task.id) },
                        onResume = { viewModel.resumeTask(task) },
                        onCancel = { viewModel.cancelTask(task.id) }
                    )
                }
            }

            item {
                Text("Spécifications compatibles & licences", color = palette.textSecondary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            }

            items(viewModel.catalog, key = { it.id }) { item ->
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                        .padding(14.dp)
                ) {
                    Text(item.name, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
                    Spacer(Modifier.height(3.dp))
                    Text("${item.format.label} · ${item.quant} · ${formatByteSize(item.sizeBytes)}", color = palette.accent, fontSize = 12.sp)
                    Spacer(Modifier.height(4.dp))
                    Text(item.description, color = palette.textSecondary, fontSize = 12.5.sp)
                    Spacer(Modifier.height(4.dp))
                    Text("Licence amont : ${item.licenseName}", color = palette.textMuted, fontSize = 11.5.sp)
                    Spacer(Modifier.height(8.dp))
                    OutlinedButton(
                        onClick = { fileName = item.fileName },
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Text("Pré-remplir ${item.fileName}", color = palette.textPrimary, fontSize = 12.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun DownloadTaskCard(
    task: DownloadTaskState,
    onPause: () -> Unit,
    onResume: () -> Unit,
    onCancel: () -> Unit
) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(palette.elevated)
            .border(1.dp, palette.border, RoundedCornerShape(14.dp))
            .padding(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(task.fileName, color = palette.textPrimary, fontWeight = FontWeight.Medium, fontSize = 14.sp, modifier = Modifier.weight(1f))
            Text(
                text = task.status.label,
                color = when (task.status) {
                    DownloadStatus.COMPLETED -> palette.success
                    DownloadStatus.FAILED -> palette.danger
                    else -> palette.accent
                },
                fontSize = 12.sp
            )
        }
        Spacer(Modifier.height(6.dp))
        LinearProgressIndicator(
            progress = { task.progress },
            color = palette.accent,
            modifier = Modifier.fillMaxWidth()
        )
        Spacer(Modifier.height(6.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val metrics = if (task.status == DownloadStatus.DOWNLOADING) {
                "${formatByteSize(task.bytesDownloaded)} / ${formatByteSize(task.totalBytes)} · " +
                    "${DownloadMetrics.formatSpeed(task.bytesPerSec)} · ETA ${DownloadMetrics.formatEta(task.etaSeconds)}"
            } else {
                task.error ?: task.computedSha256?.let { "SHA-256 : ${it.take(16)}…" }
                    ?: formatByteSize(task.bytesDownloaded)
            }
            Text(metrics, color = palette.textSecondary, fontSize = 11.5.sp, modifier = Modifier.weight(1f))
            Row {
                if (task.status == DownloadStatus.DOWNLOADING) {
                    IconButton(onClick = onPause, modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Outlined.Pause, "Pause", tint = palette.textPrimary, modifier = Modifier.size(18.dp))
                    }
                } else if (task.status == DownloadStatus.PAUSED || task.status == DownloadStatus.FAILED) {
                    IconButton(onClick = onResume, modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Outlined.PlayArrow, "Reprendre", tint = palette.accent, modifier = Modifier.size(18.dp))
                    }
                }
                if (task.status != DownloadStatus.COMPLETED && task.status != DownloadStatus.CANCELLED) {
                    IconButton(onClick = onCancel, modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Outlined.Close, "Annuler", tint = palette.danger, modifier = Modifier.size(18.dp))
                    }
                }
            }
        }
    }
}
