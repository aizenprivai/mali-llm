package com.malillm.feature.code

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
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Code
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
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
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.ChatRepository
import com.malillm.core.model.ExtractedCodeBlock
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.CodeBlockCard
import com.malillm.core.ui.LocalMaliPalette
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn

class CodeWorkspaceViewModel(chatRepo: ChatRepository) : ViewModel() {
    val codeBlocks: StateFlow<List<ExtractedCodeBlock>> = chatRepo.observeAllCodeBlocks()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())
}

@Composable
fun CodeScreen(
    viewModel: CodeWorkspaceViewModel,
    onOpenDrawer: () -> Unit,
    onStartCodingSession: () -> Unit,
    onOpenConversation: (String) -> Unit
) {
    val palette = LocalMaliPalette.current
    val allBlocks by viewModel.codeBlocks.collectAsState()
    var query by remember { mutableStateOf("") }
    var selectedLang by remember { mutableStateOf("Tous") }

    val languages = remember(allBlocks) {
        listOf("Tous") + allBlocks.map { it.language }.distinct().sorted()
    }
    val filtered = remember(allBlocks, query, selectedLang) {
        val q = query.trim().lowercase()
        allBlocks.filter { b ->
            (selectedLang == "Tous" || b.language == selectedLang) &&
                (q.isEmpty() || b.code.lowercase().contains(q) ||
                    b.conversationTitle.lowercase().contains(q) || b.language.contains(q))
        }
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
            Text("Code", style = MaterialTheme.typography.titleMedium, color = palette.textPrimary, modifier = Modifier.weight(1f))
            CircularTopButton(Icons.Outlined.Add, "Session code", onClick = onStartCodingSession)
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
                .padding(14.dp)
        ) {
            if (allBlocks.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Icon(Icons.Outlined.Code, null, tint = palette.textMuted, modifier = Modifier.size(36.dp))
                    Spacer(Modifier.height(8.dp))
                    Text("Espace Code", color = palette.textPrimary, fontSize = 15.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(4.dp))
                    Text("Tous les extraits et diffs générés par vos modèles locaux apparaissent ici.", color = palette.textSecondary, fontSize = 13.sp)
                    Spacer(Modifier.height(14.dp))
                    Button(
                        onClick = onStartCodingSession,
                        colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Text("Nouvelle session Code")
                    }
                }
            } else {
                OutlinedTextField(
                    value = query,
                    onValueChange = { query = it },
                    placeholder = { Text("Rechercher du code ou un langage…", color = palette.textMuted, fontSize = 13.5.sp) },
                    leadingIcon = { Icon(Icons.Outlined.Search, null, tint = palette.textSecondary, modifier = Modifier.size(18.dp)) },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = palette.accent,
                        unfocusedBorderColor = palette.border,
                        focusedContainerColor = palette.elevated,
                        unfocusedContainerColor = palette.elevated,
                        focusedTextColor = palette.textPrimary,
                        unfocusedTextColor = palette.textPrimary
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(Modifier.height(8.dp))
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    languages.forEach { lang ->
                        FilterChip(
                            selected = selectedLang == lang,
                            onClick = { selectedLang = lang },
                            label = { Text(lang, fontSize = 12.sp) }
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
                LazyColumn(
                    contentPadding = PaddingValues(bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    items(filtered, key = { it.id }) { block ->
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(14.dp))
                                .background(palette.elevated)
                                .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                                .padding(10.dp)
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { onOpenConversation(block.conversationId) }
                                    .padding(bottom = 6.dp),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(block.conversationTitle, color = palette.accent, fontSize = 12.5.sp, fontWeight = FontWeight.Medium)
                                Text("${block.lineCount} lignes", color = palette.textMuted, fontSize = 11.5.sp)
                            }
                            CodeBlockCard(language = block.language, code = block.code)
                        }
                    }
                }
            }
        }
    }
}
