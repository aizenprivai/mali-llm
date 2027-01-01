package com.malillm.feature.artifacts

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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.ChatRepository
import com.malillm.core.model.ArtifactKind
import com.malillm.core.model.ExtractedArtifact
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.CodeBlockCard
import com.malillm.core.ui.LocalMaliPalette
import com.malillm.core.ui.MarkdownText
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn

class ArtifactsViewModel(chatRepo: ChatRepository) : ViewModel() {
    val artifacts: StateFlow<List<ExtractedArtifact>> = chatRepo.observeAllArtifacts()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())
}

@Composable
fun ArtifactsScreen(
    viewModel: ArtifactsViewModel,
    onOpenDrawer: () -> Unit,
    onShareArtifact: (String) -> Unit
) {
    val palette = LocalMaliPalette.current
    val clipboard = LocalClipboardManager.current
    val artifacts by viewModel.artifacts.collectAsState()
    var kindFilter by remember { mutableStateOf<ArtifactKind?>(null) }
    var preview by remember { mutableStateOf<ExtractedArtifact?>(null) }

    val filtered = remember(artifacts, kindFilter) {
        if (kindFilter == null) artifacts else artifacts.filter { it.kind == kindFilter }
    }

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
            CircularTopButton(Icons.Outlined.Menu, "Menu", onOpenDrawer)
            Text("Artéfacts", style = MaterialTheme.typography.titleMedium, color = palette.textPrimary)
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
                .padding(14.dp)
        ) {
            if (artifacts.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Icon(Icons.Outlined.Description, null, tint = palette.textMuted, modifier = Modifier.size(36.dp))
                    Spacer(Modifier.height(8.dp))
                    Text("Aucun artéfact enregistré", color = palette.textPrimary, fontSize = 15.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(4.dp))
                    Text("Les tableaux, scripts longs et documents générés sont indexés automatiquement.", color = palette.textSecondary, fontSize = 13.sp)
                }
            } else {
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = kindFilter == null,
                        onClick = { kindFilter = null },
                        label = { Text("Tous (${artifacts.size})", fontSize = 12.sp) }
                    )
                    ArtifactKind.entries.forEach { k ->
                        FilterChip(
                            selected = kindFilter == k,
                            onClick = { kindFilter = k },
                            label = { Text(k.label, fontSize = 12.sp) }
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
                LazyColumn(
                    contentPadding = PaddingValues(bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    items(filtered, key = { it.id }) { art ->
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(14.dp))
                                .background(palette.elevated)
                                .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                                .clickable { preview = art }
                                .padding(14.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(art.title, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.5.sp)
                                    Text("${art.kind.label} · ${art.conversationTitle}", color = palette.textSecondary, fontSize = 12.sp)
                                }
                                IconButton(onClick = { onShareArtifact(art.content) }, modifier = Modifier.size(32.dp)) {
                                    Icon(Icons.Outlined.Share, "Partager", tint = palette.textSecondary, modifier = Modifier.size(18.dp))
                                }
                            }
                            Spacer(Modifier.height(6.dp))
                            Text(
                                text = art.content.take(180).replace("\n", " "),
                                color = palette.textMuted,
                                fontSize = 12.sp,
                                maxLines = 2
                            )
                        }
                    }
                }
            }
        }
    }

    preview?.let { art ->
        AlertDialog(
            onDismissRequest = { preview = null },
            containerColor = palette.chatSurface,
            titleContentColor = palette.textPrimary,
            textContentColor = palette.textPrimary,
            title = { Text(art.title) },
            text = {
                Column(modifier = Modifier.verticalScroll(rememberScrollState())) {
                    if (art.kind == ArtifactKind.TABLE || art.kind == ArtifactKind.DOCUMENT) {
                        MarkdownText(markdown = art.content)
                    } else {
                        CodeBlockCard(language = art.language, code = art.content)
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    clipboard.setText(AnnotatedString(art.content))
                    preview = null
                }) {
                    Text("Copier", color = palette.accent)
                }
            },
            dismissButton = {
                TextButton(onClick = { preview = null }) {
                    Text("Fermer", color = palette.textSecondary)
                }
            }
        )
    }
}
