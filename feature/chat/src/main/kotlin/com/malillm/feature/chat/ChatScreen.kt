package com.malillm.feature.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.database.MessageEntity
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette
import com.malillm.core.ui.ModelPickerSheet
import kotlinx.coroutines.launch

@Composable
fun ChatScreen(
    viewModel: ChatViewModel,
    externalDictationText: String?,
    onConsumeDictation: () -> Unit,
    onOpenDrawer: () -> Unit,
    onOpenModels: () -> Unit,
    onRequestAttachment: () -> Unit,
    onRequestMic: () -> Unit,
    onShareText: (String) -> Unit,
    onSpeakText: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = LocalMaliPalette.current
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()

    val conversations by viewModel.conversations.collectAsState()
    val activeConvId by viewModel.activeConversationId.collectAsState()
    val messages by viewModel.messages.collectAsState()
    val models by viewModel.models.collectAsState()
    val health by viewModel.health.collectAsState()
    val isGenerating by viewModel.isGenerating.collectAsState()
    val isSwitching by viewModel.isSwitchingModel.collectAsState()
    val streaming by viewModel.streaming.collectAsState()
    val attachments by viewModel.attachments.collectAsState()
    val banner by viewModel.bannerMessage.collectAsState()

    val activeConv = remember(conversations, activeConvId) {
        conversations.firstOrNull { it.id == activeConvId }
    }

    var input by remember { mutableStateOf("") }
    var thinkingOn by remember { mutableStateOf(false) }
    var showModelSheet by remember { mutableStateOf(false) }
    var showTopMenu by remember { mutableStateOf(false) }
    var showSystemPromptDialog by remember { mutableStateOf(false) }
    var editingMessage by remember { mutableStateOf<MessageEntity?>(null) }

    LaunchedEffect(externalDictationText) {
        if (!externalDictationText.isNullOrBlank()) {
            input = if (input.isBlank()) externalDictationText else "$input $externalDictationText"
            onConsumeDictation()
        }
    }

    LaunchedEffect(messages.size, streaming?.generatedTokens) {
        val target = messages.size + if (streaming != null) 1 else 0
        if (target > 0) {
            listState.scrollToItem(target - 1)
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(palette.background)
            .imePadding()
    ) {
        // Claude Mobile circular top bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            CircularTopButton(
                icon = Icons.Outlined.Menu,
                contentDescription = "Historique",
                onClick = onOpenDrawer
            )
            Text(
                text = activeConv?.title ?: "Nouvelle conversation",
                color = palette.textPrimary,
                fontSize = 16.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            CircularTopButton(
                icon = Icons.Outlined.EditNote,
                contentDescription = "Nouvelle conversation",
                onClick = { viewModel.startNewConversation() }
            )
            Box {
                CircularTopButton(
                    icon = Icons.Outlined.MoreVert,
                    contentDescription = "Menu",
                    onClick = { showTopMenu = true }
                )
                DropdownMenu(
                    expanded = showTopMenu,
                    onDismissRequest = { showTopMenu = false },
                    containerColor = palette.elevated
                ) {
                    DropdownMenuItem(
                        text = { Text("Prompt système de cette discussion", color = palette.textPrimary) },
                        onClick = { showTopMenu = false; showSystemPromptDialog = true }
                    )
                    DropdownMenuItem(
                        text = { Text("Exporter en Markdown", color = palette.textPrimary) },
                        onClick = {
                            showTopMenu = false
                            scope.launch {
                                viewModel.exportActiveMarkdown()?.let(onShareText)
                            }
                        }
                    )
                    DropdownMenuItem(
                        text = { Text("Exporter en JSON", color = palette.textPrimary) },
                        onClick = {
                            showTopMenu = false
                            scope.launch {
                                viewModel.exportActiveJson()?.let(onShareText)
                            }
                        }
                    )
                    DropdownMenuItem(
                        text = { Text("Changer de modèle", color = palette.accent) },
                        onClick = { showTopMenu = false; showModelSheet = true }
                    )
                }
            }
        }

        // Main anthracite conversation surface
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
        ) {
            if (!banner.isNullOrBlank()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 8.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(palette.accent.copy(alpha = 0.14f))
                        .border(1.dp, palette.accent.copy(alpha = 0.4f), RoundedCornerShape(12.dp))
                        .clickable { viewModel.clearBanner() }
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(banner ?: "", color = palette.textPrimary, fontSize = 13.sp, modifier = Modifier.weight(1f))
                }
            }

            if (messages.isEmpty() && streaming == null) {
                EmptyChatState(
                    modelName = health.activeModelName,
                    deviceName = health.deviceName,
                    onPickPrompt = { input = it },
                    modifier = Modifier.weight(1f)
                )
            } else {
                LazyColumn(
                    state = listState,
                    contentPadding = PaddingValues(top = 12.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                ) {
                    items(messages, key = { it.id }) { msg ->
                        if (msg.role == "user") {
                            UserMessageBubble(message = msg, onEditClick = { editingMessage = it })
                        } else {
                            AssistantMessageItem(
                                message = msg,
                                onShare = onShareText,
                                onSpeak = onSpeakText,
                                onFeedback = viewModel::setFeedback,
                                onRegenerate = viewModel::regenerateFrom
                            )
                        }
                    }
                    streaming?.let { st ->
                        item(key = "streaming_${st.messageId}") {
                            StreamingAssistantItem(st)
                        }
                    }
                }
            }

            val modelChipLabel = when {
                isSwitching -> "Chargement…"
                health.activeModelName.isNotBlank() && health.activeModelName != "none" -> health.activeModelName
                else -> "Choisir un modèle"
            }

            ClaudeComposer(
                input = input,
                onInputChange = { input = it },
                activeModelLabel = modelChipLabel,
                thinkingEnabled = thinkingOn,
                isGenerating = isGenerating,
                attachments = attachments,
                onRemoveAttachment = viewModel::removeAttachment,
                onAttachClick = onRequestAttachment,
                onToggleThinking = { thinkingOn = !thinkingOn },
                onModelPickerClick = { showModelSheet = true },
                onMicClick = onRequestMic,
                onVoiceModeClick = onRequestMic,
                onSend = {
                    val prompt = input
                    input = ""
                    viewModel.sendMessage(prompt, enableThinkingOverride = thinkingOn)
                },
                onStop = viewModel::stopGeneration
            )
        }
    }

    if (showModelSheet) {
        ModelPickerSheet(
            models = models,
            activeModelId = health.activeModelId,
            isSwitching = isSwitching,
            onSelect = viewModel::selectModel,
            onManageModels = onOpenModels,
            onDismiss = { showModelSheet = false }
        )
    }

    editingMessage?.let { msg ->
        TextInputDialog(
            title = "Modifier le message",
            initialValue = msg.content,
            placeholder = "Votre message…",
            confirmLabel = "Renvoyer",
            singleLine = false,
            onConfirm = { updated -> viewModel.editUserMessageAndResend(msg, updated) },
            onDismiss = { editingMessage = null }
        )
    }

    if (showSystemPromptDialog && activeConv != null) {
        TextInputDialog(
            title = "Prompt système",
            initialValue = activeConv.systemPrompt,
            placeholder = "Instructions personnalisées pour cette conversation…",
            confirmLabel = "Enregistrer",
            singleLine = false,
            onConfirm = { prompt -> viewModel.updateConversationSystemPrompt(activeConv.id, prompt) },
            onDismiss = { showSystemPromptDialog = false }
        )
    }
}

@Composable
private fun EmptyChatState(
    modelName: String,
    deviceName: String,
    onPickPrompt: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = LocalMaliPalette.current
    val suggestions = listOf(
        "Explique comment Vulkan 1.3 accélère l'inférence LLM sur Mali-G720.",
        "Écris un script Kotlin concis pour parser un fichier binaire little-endian.",
        "Résume les avantages de la quantification Q4_0 vs Q8_0 sur mobile."
    )

    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            imageVector = Icons.Outlined.AutoAwesome,
            contentDescription = null,
            tint = palette.accent,
            modifier = Modifier.size(34.dp)
        )
        Spacer(Modifier.height(10.dp))
        Text(
            text = "mali-llm",
            style = MaterialTheme.typography.titleLarge,
            color = palette.textPrimary
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = "$modelName · $deviceName",
            color = palette.textSecondary,
            fontSize = 13.sp
        )
        Spacer(Modifier.height(22.dp))
        Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            suggestions.forEach { s ->
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(palette.elevated)
                        .border(1.dp, palette.border, RoundedCornerShape(14.dp))
                        .clickable { onPickPrompt(s) }
                        .padding(horizontal = 14.dp, vertical = 11.dp)
                ) {
                    Text(s, color = palette.textPrimary, fontSize = 13.5.sp)
                }
            }
        }
    }
}
