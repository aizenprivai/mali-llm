package com.malillm.feature.downloads

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentPaste
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Search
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
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.font.FontFamily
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
    val clipboard = LocalClipboardManager.current
    val tasks by viewModel.tasks.collectAsState()
    val offlineOnly by viewModel.offlineOnly.collectAsState()
    val repoQuery by viewModel.repoQuery.collectAsState()
    val remoteFiles by viewModel.remoteFiles.collectAsState()
    val isSearching by viewModel.isSearching.collectAsState()
    val searchMessage by viewModel.searchMessage.collectAsState()

    var url by rememberSaveable { mutableStateOf("") }
    var fileName by rememberSaveable { mutableStateOf("") }
    var sha256 by rememberSaveable { mutableStateOf("") }

    val tfColors = OutlinedTextFieldDefaults.colors(
        focusedBorderColor = palette.accent,
        unfocusedBorderColor = palette.border,
        focusedContainerColor = palette.codeBackground,
        unfocusedContainerColor = palette.codeBackground,
        focusedTextColor = palette.textPrimary,
        unfocusedTextColor = palette.textPrimary
    )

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
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "MODEL REPOSITORY",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.accent
                )
                Text(
                    text = "Téléchargements",
                    style = MaterialTheme.typography.titleMedium,
                    color = palette.textPrimary
                )
            }
        }

        LazyColumn(
            contentPadding = PaddingValues(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .background(palette.chatSurface)
        ) {
            if (offlineOnly) {
                item {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(palette.warning.copy(alpha = 0.12f))
                            .border(1.dp, palette.warning.copy(alpha = 0.4f), RoundedCornerShape(8.dp))
                            .padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Mode hors-ligne actif. Le réseau s'activera automatiquement au téléchargement.",
                            color = palette.textPrimary,
                            fontSize = 12.sp,
                            modifier = Modifier.weight(1f)
                        )
                        Spacer(Modifier.width(8.dp))
                        OutlinedButton(
                            onClick = { viewModel.setOfflineOnly(false) },
                            shape = RoundedCornerShape(8.dp)
                        ) {
                            Text("Autoriser", color = palette.warning, fontSize = 11.5.sp)
                        }
                    }
                }
            }

            // 1. One-tap Hugging Face Explorer
            item {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(10.dp))
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "EXPLORATEUR HUGGING FACE",
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.accent
                    )
                    Text(
                        text = "Cherchez un dépôt (ex: openbmb/MiniCPM5-2B) et téléchargez en 1 clic.",
                        color = palette.textSecondary,
                        fontSize = 12.5.sp
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedTextField(
                            value = repoQuery,
                            onValueChange = viewModel::setRepoQuery,
                            placeholder = { Text("owner/repo ou mot-clé", color = palette.textMuted, fontSize = 13.sp) },
                            singleLine = true,
                            shape = RoundedCornerShape(8.dp),
                            colors = tfColors,
                            modifier = Modifier.weight(1f)
                        )
                        Button(
                            onClick = { viewModel.browseHuggingFaceRepo(repoQuery) },
                            enabled = repoQuery.isNotBlank() && !isSearching,
                            shape = RoundedCornerShape(8.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = palette.accent)
                        ) {
                            Icon(Icons.Outlined.Search, contentDescription = "Chercher", modifier = Modifier.size(18.dp))
                        }
                    }
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        listOf("openbmb/MiniCPM5-2B", "Qwen/Qwen3-4B", "mali-llm").forEach { preset ->
                            OutlinedButton(
                                onClick = { viewModel.browseHuggingFaceRepo(preset) },
                                shape = RoundedCornerShape(8.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                            ) {
                                Text(
                                    preset,
                                    color = palette.textPrimary,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp
                                )
                            }
                        }
                    }
                    if (isSearching) {
                        LinearProgressIndicator(color = palette.accent, modifier = Modifier.fillMaxWidth())
                    }
                    searchMessage?.let {
                        Text(it, color = palette.textSecondary, fontSize = 12.sp)
                    }
                    remoteFiles.forEach { file ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(palette.codeBackground)
                                .border(1.dp, palette.border, RoundedCornerShape(8.dp))
                                .padding(horizontal = 10.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    file.fileName,
                                    color = palette.textPrimary,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 12.5.sp,
                                    fontWeight = FontWeight.Medium
                                )
                                Text(
                                    "${file.repoId}" + if (file.sizeBytes > 0) " · ${formatByteSize(file.sizeBytes)}" else "",
                                    color = palette.textMuted,
                                    fontSize = 11.sp
                                )
                            }
                            Spacer(Modifier.width(8.dp))
                            Button(
                                onClick = { viewModel.downloadRemoteFile(file) },
                                shape = RoundedCornerShape(8.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                colors = ButtonDefaults.buttonColors(containerColor = palette.accent)
                            ) {
                                Icon(Icons.Outlined.Download, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Obtenir", fontSize = 11.5.sp)
                            }
                        }
                    }
                }
            }

            // 2. Smart Direct URL Download
            item {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(10.dp))
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "LIEN DIRECT (HTTP RANGE)",
                            style = MaterialTheme.typography.labelMedium,
                            color = palette.textSecondary
                        )
                        OutlinedButton(
                            onClick = {
                                val clip = clipboard.getText()?.text?.trim().orEmpty()
                                if (clip.isNotBlank()) {
                                    url = viewModel.normalizeDownloadUrl(clip)
                                    if (fileName.isBlank()) fileName = viewModel.inferFileName(url)
                                }
                            },
                            shape = RoundedCornerShape(8.dp),
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                        ) {
                            Icon(Icons.Outlined.ContentPaste, null, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Coller URL", fontSize = 11.sp)
                        }
                    }
                    OutlinedTextField(
                        value = url,
                        onValueChange = {
                            url = it
                            if (fileName.isBlank() && it.contains('/')) {
                                fileName = viewModel.inferFileName(it)
                            }
                        },
                        label = { Text("URL HTTPS (auto-convertit /blob/ → /resolve/)") },
                        singleLine = true,
                        shape = RoundedCornerShape(8.dp),
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    OutlinedTextField(
                        value = fileName,
                        onValueChange = { fileName = it },
                        label = { Text("Fichier cible (auto-rempli)") },
                        singleLine = true,
                        shape = RoundedCornerShape(8.dp),
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    OutlinedTextField(
                        value = sha256,
                        onValueChange = { sha256 = it },
                        label = { Text("SHA-256 (optionnel)") },
                        singleLine = true,
                        shape = RoundedCornerShape(8.dp),
                        colors = tfColors,
                        modifier = Modifier.fillMaxWidth()
                    )
                    Button(
                        onClick = {
                            viewModel.startCustomDownload(fileName, url, fileName, sha256)
                            url = ""
                            sha256 = ""
                        },
                        enabled = url.isNotBlank(),
                        colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Icon(Icons.Outlined.Download, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Télécharger")
                    }
                }
            }

            if (tasks.isNotEmpty()) {
                item {
                    Text(
                        "FILE DE TÉLÉCHARGEMENT",
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.textSecondary
                    )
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
                Text(
                    "ARCHITECTURES SUPPORTÉES",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.textSecondary
                )
            }

            items(viewModel.catalog, key = { it.id }) { item ->
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(10.dp))
                        .padding(14.dp)
                ) {
                    Text(item.name, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.5.sp)
                    Spacer(Modifier.height(3.dp))
                    Text(
                        "${item.format.label} · ${item.quant} · ${formatByteSize(item.sizeBytes)}",
                        color = palette.accent,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.5.sp
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(item.description, color = palette.textSecondary, fontSize = 12.5.sp)
                    Spacer(Modifier.height(4.dp))
                    Text("Licence : ${item.licenseName}", color = palette.textMuted, fontSize = 11.sp)
                    Spacer(Modifier.height(8.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = { fileName = item.fileName },
                            shape = RoundedCornerShape(8.dp)
                        ) {
                            Text("Pré-remplir", color = palette.textPrimary, fontSize = 11.5.sp)
                        }
                        if (item.licenseUrl.contains("huggingface.co/")) {
                            OutlinedButton(
                                onClick = { viewModel.browseHuggingFaceRepo(item.licenseUrl) },
                                shape = RoundedCornerShape(8.dp)
                            ) {
                                Text("Voir fichiers HF", color = palette.accent, fontSize = 11.5.sp)
                            }
                        }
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
            .clip(RoundedCornerShape(10.dp))
            .background(palette.elevated)
            .border(1.dp, palette.border, RoundedCornerShape(10.dp))
            .padding(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                task.fileName,
                color = palette.textPrimary,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Medium,
                fontSize = 13.sp,
                modifier = Modifier.weight(1f)
            )
            Text(
                text = task.status.label.uppercase(),
                style = MaterialTheme.typography.labelMedium,
                fontSize = 10.5.sp,
                color = when (task.status) {
                    DownloadStatus.COMPLETED -> palette.success
                    DownloadStatus.FAILED -> palette.danger
                    else -> palette.accent
                }
            )
        }
        Spacer(Modifier.height(6.dp))
        if (task.status == DownloadStatus.DOWNLOADING && task.totalBytes <= 0L) {
            LinearProgressIndicator(
                color = palette.accent,
                modifier = Modifier.fillMaxWidth()
            )
        } else {
            LinearProgressIndicator(
                progress = { task.progress },
                color = if (task.status == DownloadStatus.COMPLETED) palette.success else palette.accent,
                modifier = Modifier.fillMaxWidth()
            )
        }
        Spacer(Modifier.height(6.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val metrics = when (task.status) {
                DownloadStatus.DOWNLOADING -> {
                    val total = if (task.totalBytes > 0L) formatByteSize(task.totalBytes) else "?"
                    "${formatByteSize(task.bytesDownloaded)} / $total · " +
                        "${DownloadMetrics.formatSpeed(task.bytesPerSec)} · ETA ${DownloadMetrics.formatEta(task.etaSeconds)}"
                }
                DownloadStatus.FAILED -> task.error ?: "Erreur"
                else -> formatByteSize(task.bytesDownloaded)
            }
            Text(
                metrics,
                color = palette.textSecondary,
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                modifier = Modifier.weight(1f)
            )
            Row {
                if (task.status == DownloadStatus.DOWNLOADING) {
                    IconButton(onClick = onPause) {
                        Icon(Icons.Outlined.Pause, contentDescription = "Pause", tint = palette.textPrimary)
                    }
                } else if (task.status == DownloadStatus.PAUSED || task.status == DownloadStatus.FAILED) {
                    IconButton(onClick = onResume) {
                        Icon(Icons.Outlined.PlayArrow, contentDescription = "Reprendre", tint = palette.accent)
                    }
                }
                if (task.status != DownloadStatus.COMPLETED && task.status != DownloadStatus.CANCELLED) {
                    IconButton(onClick = onCancel) {
                        Icon(Icons.Outlined.Close, contentDescription = "Annuler", tint = palette.danger)
                    }
                }
            }
        }
    }
}
