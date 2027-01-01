package com.malillm.feature.models

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import com.malillm.core.model.LocalModel
import com.malillm.core.model.formatByteSize
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette

@Composable
fun ModelsScreen(
    viewModel: ModelsViewModel,
    onBack: () -> Unit,
    onRequestImportFiles: () -> Unit,
    onOpenDownloads: () -> Unit
) {
    val palette = LocalMaliPalette.current
    val models by viewModel.models.collectAsState()
    val switching by viewModel.isSwitching.collectAsState()
    val status by viewModel.status.collectAsState()
    val progress by viewModel.importProgress.collectAsState()
    var pendingDelete by remember { mutableStateOf<LocalModel?>(null) }

    Column(Modifier.fillMaxSize().background(palette.background)) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            CircularTopButton(Icons.Outlined.ArrowBack, "Retour", onBack)
            Text("Modèles", color = palette.textPrimary, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
        }
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(onClick = onRequestImportFiles) { Text("Importer") }
            OutlinedButton(onClick = onOpenDownloads) { Text("Télécharger") }
            OutlinedButton(onClick = viewModel::rescan) { Text("Rescanner") }
        }
        progress?.let {
            Column(Modifier.padding(14.dp)) {
                Text("${it.fileName} (${it.fileIndex}/${it.totalFiles})", color = palette.textMuted, fontSize = 12.sp)
                if (it.totalBytes > 0) LinearProgressIndicator(progress = { it.fraction }, modifier = Modifier.fillMaxWidth())
                else LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
        }
        if (switching) LinearProgressIndicator(Modifier.fillMaxWidth().padding(14.dp))
        status?.let {
            Text(it, color = palette.textMuted, fontSize = 13.sp, modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp))
        }
        if (models.isEmpty()) {
            Text(
                "Aucun modèle. Importez un fichier MALI .bin (et son tokenizer MTOK).",
                color = palette.textMuted,
                modifier = Modifier.padding(14.dp)
            )
        }
        LazyColumn(
            contentPadding = androidx.compose.foundation.layout.PaddingValues(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            items(models, key = { it.id.ifBlank { it.path } }) { m ->
                Column(
                    Modifier.fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .border(1.dp, palette.textMuted.copy(alpha = 0.25f), RoundedCornerShape(14.dp))
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(m.name, color = palette.textPrimary, fontWeight = FontWeight.SemiBold)
                    Text(
                        "${m.format.label} · ${m.arch} ${m.quant} · ${formatByteSize(m.sizeBytes)} · ${m.status.label}" +
                            if (m.isActive) " · actif" else "",
                        color = palette.textMuted, fontSize = 12.sp
                    )
                    if (m.unavailableReason.isNotBlank()) {
                        Text(m.unavailableReason, color = palette.textMuted, fontSize = 12.sp)
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        if (m.isAvailable && !m.isActive) TextButton(onClick = { viewModel.load(m) }) { Text("Charger") }
                        if (m.isActive) TextButton(onClick = viewModel::unload) { Text("Décharger") }
                        if (m.isAvailable) TextButton(onClick = { viewModel.setDefault(m) }) { Text("Par défaut") }
                        if (m.path.isNotBlank()) TextButton(onClick = { pendingDelete = m }) { Text("Supprimer") }
                    }
                }
            }
        }
    }

    pendingDelete?.let { m ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("Supprimer ${m.name} ?") },
            text = { Text("Le fichier sera définitivement supprimé de l'appareil.") },
            confirmButton = { TextButton(onClick = { viewModel.delete(m); pendingDelete = null }) { Text("Supprimer") } },
            dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text("Annuler") } }
        )
    }
}
