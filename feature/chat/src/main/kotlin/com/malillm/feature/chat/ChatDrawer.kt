package com.malillm.feature.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AddComment
import androidx.compose.material.icons.outlined.Archive
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.MoreHoriz
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.malillm.core.database.ConversationEntity
import com.malillm.core.ui.LocalMaliPalette

@Composable
fun ClaudeHistoryDrawer(
    conversations: List<ConversationEntity>,
    archivedConversations: List<ConversationEntity>,
    activeConversationId: String?,
    searchQuery: String,
    onSearchChange: (String) -> Unit,
    onNewChat: () -> Unit,
    onSelectConversation: (String) -> Unit,
    onRenameRequest: (ConversationEntity) -> Unit,
    onTogglePin: (String) -> Unit,
    onToggleArchive: (String) -> Unit,
    onDelete: (String) -> Unit,
    onOpenModels: () -> Unit,
    onOpenDownloads: () -> Unit,
    onOpenBenchmarks: () -> Unit,
    onOpenSettings: () -> Unit
) {
    val palette = LocalMaliPalette.current
    var showArchived by remember { mutableStateOf(false) }

    ModalDrawerSheet(
        drawerContainerColor = palette.chatSurface,
        drawerContentColor = palette.textPrimary,
        modifier = Modifier.width(310.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxHeight()
                .padding(horizontal = 14.dp, vertical = 14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "mali-llm",
                    style = MaterialTheme.typography.titleLarge,
                    color = palette.textPrimary
                )
                IconButton(onClick = onNewChat) {
                    Icon(Icons.Outlined.AddComment, contentDescription = "Nouvelle conversation", tint = palette.accent)
                }
            }

            Spacer(Modifier.height(8.dp))

            OutlinedTextField(
                value = searchQuery,
                onValueChange = onSearchChange,
                placeholder = { Text("Rechercher dans l'historique", color = palette.textMuted, fontSize = 13.5.sp) },
                leadingIcon = { Icon(Icons.Outlined.Search, contentDescription = null, tint = palette.textSecondary, modifier = Modifier.size(18.dp)) },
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

            Spacer(Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (showArchived) "Archivées (${archivedConversations.size})" else "Récentes (${conversations.size})",
                    color = palette.textSecondary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium
                )
                if (archivedConversations.isNotEmpty() || showArchived) {
                    Text(
                        text = if (showArchived) "Actives" else "Archives",
                        color = palette.accent,
                        fontSize = 12.sp,
                        modifier = Modifier.clickable { showArchived = !showArchived }
                    )
                }
            }

            Spacer(Modifier.height(6.dp))

            val list = if (showArchived) archivedConversations else conversations
            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                items(list, key = { it.id }) { conv ->
                    ConversationDrawerRow(
                        conv = conv,
                        selected = conv.id == activeConversationId,
                        onClick = { onSelectConversation(conv.id) },
                        onRename = { onRenameRequest(conv) },
                        onTogglePin = { onTogglePin(conv.id) },
                        onToggleArchive = { onToggleArchive(conv.id) },
                        onDelete = { onDelete(conv.id) }
                    )
                }
            }

            HorizontalDivider(color = palette.border, modifier = Modifier.padding(vertical = 8.dp))

            DrawerNavLink(Icons.Outlined.Memory, "Bibliothèque de modèles", onOpenModels)
            DrawerNavLink(Icons.Outlined.Download, "Téléchargements", onOpenDownloads)
            DrawerNavLink(Icons.Outlined.Speed, "Performances & Outils", onOpenBenchmarks)
            DrawerNavLink(Icons.Outlined.Settings, "Paramètres d'inférence", onOpenSettings)
        }
    }
}

@Composable
private fun ConversationDrawerRow(
    conv: ConversationEntity,
    selected: Boolean,
    onClick: () -> Unit,
    onRename: () -> Unit,
    onTogglePin: () -> Unit,
    onToggleArchive: () -> Unit,
    onDelete: () -> Unit
) {
    val palette = LocalMaliPalette.current
    var menuOpen by remember { mutableStateOf(false) }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(if (selected) palette.elevatedHover else palette.chatSurface)
            .clickable(onClick = onClick)
            .padding(start = 10.dp, end = 4.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (conv.isPinned) {
            Icon(Icons.Outlined.PushPin, contentDescription = null, tint = palette.accent, modifier = Modifier.size(14.dp))
            Spacer(Modifier.width(6.dp))
        }
        Text(
            text = conv.title,
            color = palette.textPrimary,
            fontSize = 14.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f)
        )
        IconButton(onClick = { menuOpen = true }, modifier = Modifier.size(28.dp)) {
            Icon(Icons.Outlined.MoreHoriz, contentDescription = "Options", tint = palette.textSecondary, modifier = Modifier.size(16.dp))
        }
        DropdownMenu(
            expanded = menuOpen,
            onDismissRequest = { menuOpen = false },
            containerColor = palette.elevated
        ) {
            DropdownMenuItem(
                text = { Text("Renommer", color = palette.textPrimary) },
                leadingIcon = { Icon(Icons.Outlined.Edit, null, tint = palette.textSecondary) },
                onClick = { menuOpen = false; onRename() }
            )
            DropdownMenuItem(
                text = { Text(if (conv.isPinned) "Désépingler" else "Épingler", color = palette.textPrimary) },
                leadingIcon = { Icon(Icons.Outlined.PushPin, null, tint = palette.textSecondary) },
                onClick = { menuOpen = false; onTogglePin() }
            )
            DropdownMenuItem(
                text = { Text(if (conv.isArchived) "Désarchiver" else "Archiver", color = palette.textPrimary) },
                leadingIcon = { Icon(Icons.Outlined.Archive, null, tint = palette.textSecondary) },
                onClick = { menuOpen = false; onToggleArchive() }
            )
            DropdownMenuItem(
                text = { Text("Supprimer", color = palette.danger) },
                leadingIcon = { Icon(Icons.Outlined.DeleteOutline, null, tint = palette.danger) },
                onClick = { menuOpen = false; onDelete() }
            )
        }
    }
}

@Composable
private fun DrawerNavLink(icon: ImageVector, label: String, onClick: () -> Unit) {
    val palette = LocalMaliPalette.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, contentDescription = null, tint = palette.textSecondary, modifier = Modifier.size(19.dp))
        Spacer(Modifier.width(12.dp))
        Text(label, color = palette.textPrimary, fontSize = 14.sp, fontWeight = FontWeight.Medium)
    }
}
