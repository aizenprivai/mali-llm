package com.malillm.feature.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material.icons.outlined.ThumbDown
import androidx.compose.material.icons.outlined.ThumbUp
import androidx.compose.material.icons.outlined.VolumeUp
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.database.MessageEntity
import com.malillm.core.model.MessageStats
import com.malillm.core.ui.CollapsibleThinkCard
import com.malillm.core.ui.LocalMaliPalette
import com.malillm.core.ui.MarkdownText
import kotlinx.coroutines.delay
import kotlinx.serialization.json.Json

private val statsJsonParser = Json { ignoreUnknownKeys = true }

@Composable
fun UserMessageBubble(
    message: MessageEntity,
    onEditClick: (MessageEntity) -> Unit
) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 5.dp),
        horizontalAlignment = Alignment.End
    ) {
        Row(
            modifier = Modifier
                .widthIn(max = 324.dp)
                .height(IntrinsicSize.Min)
                .clip(RoundedCornerShape(topStart = 4.dp, topEnd = 10.dp, bottomStart = 4.dp, bottomEnd = 10.dp))
                .background(palette.userBubble)
                .clickable { onEditClick(message) }
        ) {
            Box(
                modifier = Modifier
                    .width(2.5.dp)
                    .fillMaxHeight()
                    .background(palette.accent)
            )
            Text(
                text = message.content,
                style = MaterialTheme.typography.bodyLarge,
                color = palette.userBubbleText,
                modifier = Modifier.padding(horizontal = 13.dp, vertical = 10.dp)
            )
        }
        Spacer(Modifier.height(2.dp))
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .clip(RoundedCornerShape(6.dp))
                .clickable { onEditClick(message) }
                .padding(horizontal = 4.dp, vertical = 2.dp)
        ) {
            Icon(
                imageVector = Icons.Outlined.Edit,
                contentDescription = "Modifier",
                tint = palette.textMuted,
                modifier = Modifier.size(12.dp)
            )
            Spacer(Modifier.width(4.dp))
            Text("MODIFIER", style = MaterialTheme.typography.labelMedium, fontSize = 10.sp, color = palette.textMuted)
        }
    }
}

@Composable
fun AssistantMessageItem(
    message: MessageEntity,
    onShare: (String) -> Unit,
    onSpeak: (String) -> Unit,
    onFeedback: (String, Int) -> Unit,
    onRegenerate: (MessageEntity) -> Unit
) {
    val palette = LocalMaliPalette.current
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1500)
            copied = false
        }
    }

    val stats = remember(message.statsJson) {
        if (message.statsJson.isBlank()) null
        else runCatching { statsJsonParser.decodeFromString<MessageStats>(message.statsJson) }.getOrNull()
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.Start
    ) {
        if (message.thinking.isNotBlank()) {
            CollapsibleThinkCard(thinking = message.thinking, isStreamingOpen = false)
            Spacer(Modifier.height(8.dp))
        }

        MarkdownText(markdown = message.content, modifier = Modifier.fillMaxWidth())

        Spacer(Modifier.height(6.dp))

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            ActionIcon(
                icon = if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy,
                desc = "Copier",
                tint = if (copied) palette.success else palette.textSecondary,
                onClick = {
                    clipboard.setText(AnnotatedString(message.content))
                    copied = true
                }
            )
            ActionIcon(
                icon = Icons.Outlined.Share,
                desc = "Partager",
                tint = palette.textSecondary,
                onClick = { onShare(message.content) }
            )
            ActionIcon(
                icon = Icons.Outlined.VolumeUp,
                desc = "Lecture vocale",
                tint = palette.textSecondary,
                onClick = { onSpeak(message.content) }
            )
            ActionIcon(
                icon = Icons.Outlined.ThumbUp,
                desc = "Utile",
                tint = if (message.feedback == 1) palette.accent else palette.textSecondary,
                onClick = { onFeedback(message.id, if (message.feedback == 1) 0 else 1) }
            )
            ActionIcon(
                icon = Icons.Outlined.ThumbDown,
                desc = "Peu utile",
                tint = if (message.feedback == -1) palette.danger else palette.textSecondary,
                onClick = { onFeedback(message.id, if (message.feedback == -1) 0 else -1) }
            )
            ActionIcon(
                icon = Icons.Outlined.Refresh,
                desc = "Régénérer",
                tint = palette.textSecondary,
                onClick = { onRegenerate(message) }
            )
        }

        if (stats != null && stats.genTokens > 0) {
            Text(
                text = String.format(
                    "%s · %.1f tok/s · %d tok · prefill %.0f ms",
                    stats.modelName.ifBlank { stats.modelId },
                    stats.decodeTokS,
                    stats.genTokens,
                    stats.prefillMs
                ),
                color = palette.textMuted,
                fontSize = 11.sp,
                modifier = Modifier.padding(top = 2.dp)
            )
        }
    }
}

@Composable
fun StreamingAssistantItem(state: StreamingMessageState) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.Start
    ) {
        if (state.thinking.isNotBlank()) {
            CollapsibleThinkCard(thinking = state.thinking, isStreamingOpen = state.isThinkingOpen)
            Spacer(Modifier.height(8.dp))
        }
        if (state.answer.isNotBlank()) {
            MarkdownText(markdown = state.answer, modifier = Modifier.fillMaxWidth())
        } else if (state.thinking.isBlank()) {
            Text(
                text = "Génération sur GPU Mali…",
                color = palette.textSecondary,
                fontSize = 14.sp
            )
        }
        if (state.generatedTokens > 0) {
            Spacer(Modifier.height(4.dp))
            Text(
                text = String.format("%.1f tok/s · %d tokens", state.decodeTokS, state.generatedTokens),
                color = palette.textMuted,
                fontSize = 11.sp
            )
        }
    }
}

@Composable
private fun ActionIcon(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    desc: String,
    tint: androidx.compose.ui.graphics.Color,
    onClick: () -> Unit
) {
    IconButton(onClick = onClick, modifier = Modifier.size(34.dp)) {
        Icon(imageVector = icon, contentDescription = desc, tint = tint, modifier = Modifier.size(17.dp))
    }
}
