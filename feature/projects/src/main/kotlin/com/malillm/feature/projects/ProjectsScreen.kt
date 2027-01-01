package com.malillm.feature.projects

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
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
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.malillm.core.database.ProjectEntity
import com.malillm.core.database.ProjectRepository
import com.malillm.core.ui.CircularTopButton
import com.malillm.core.ui.LocalMaliPalette
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import java.util.UUID

class ProjectsViewModel(private val repo: ProjectRepository) : ViewModel() {
    val projects: StateFlow<List<ProjectEntity>> = repo.observeProjects()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    fun saveProject(id: String?, name: String, description: String, systemPrompt: String, modelId: String) {
        if (name.isBlank()) return
        viewModelScope.launch {
            val now = System.currentTimeMillis()
            repo.upsert(
                ProjectEntity(
                    id = id ?: UUID.randomUUID().toString(),
                    name = name.trim(),
                    description = description.trim(),
                    systemPrompt = systemPrompt.trim(),
                    preferredModelId = modelId.trim(),
                    createdAtMs = now,
                    updatedAtMs = now
                )
            )
        }
    }

    fun deleteProject(id: String) {
        viewModelScope.launch { repo.delete(id) }
    }
}

@Composable
fun ProjectsScreen(
    viewModel: ProjectsViewModel,
    onOpenDrawer: () -> Unit,
    onStartProjectChat: (ProjectEntity) -> Unit
) {
    val palette = LocalMaliPalette.current
    val projects by viewModel.projects.collectAsState()
    var editing by remember { mutableStateOf<ProjectEntity?>(null) }
    var creating by remember { mutableStateOf(false) }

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
            Text("Projets", style = MaterialTheme.typography.titleMedium, color = palette.textPrimary, modifier = Modifier.weight(1f))
            CircularTopButton(Icons.Outlined.Add, "Nouveau projet", onClick = { creating = true })
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(palette.chatSurface)
                .padding(14.dp)
        ) {
            if (projects.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Icon(Icons.Outlined.FolderOpen, null, tint = palette.textMuted, modifier = Modifier.size(36.dp))
                    Spacer(Modifier.height(8.dp))
                    Text("Aucun projet pour le moment", color = palette.textPrimary, fontSize = 15.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(4.dp))
                    Text("Créez un espace avec un prompt système dédié et un modèle favori.", color = palette.textSecondary, fontSize = 13.sp)
                    Spacer(Modifier.height(14.dp))
                    Button(
                        onClick = { creating = true },
                        colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Text("Créer un projet")
                    }
                }
            } else {
                LazyColumn(
                    contentPadding = PaddingValues(bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    items(projects, key = { it.id }) { proj ->
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .background(palette.elevated)
                                .border(1.dp, palette.border, RoundedCornerShape(16.dp))
                                .clickable { editing = proj }
                                .padding(14.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(proj.name, color = palette.textPrimary, fontWeight = FontWeight.SemiBold, fontSize = 15.5.sp)
                                IconButton(onClick = { viewModel.deleteProject(proj.id) }, modifier = Modifier.size(30.dp)) {
                                    Icon(Icons.Outlined.DeleteOutline, "Supprimer", tint = palette.textSecondary, modifier = Modifier.size(18.dp))
                                }
                            }
                            if (proj.description.isNotBlank()) {
                                Text(proj.description, color = palette.textSecondary, fontSize = 13.sp)
                            }
                            if (proj.systemPrompt.isNotBlank()) {
                                Spacer(Modifier.height(4.dp))
                                Text("Instructions : ${proj.systemPrompt.take(120)}", color = palette.textMuted, fontSize = 12.sp)
                            }
                            Spacer(Modifier.height(10.dp))
                            Button(
                                onClick = { onStartProjectChat(proj) },
                                colors = ButtonDefaults.buttonColors(containerColor = palette.accent),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Icon(Icons.Outlined.ChatBubbleOutline, null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Démarrer une conversation", fontSize = 13.sp)
                            }
                        }
                    }
                }
            }
        }
    }

    if (creating || editing != null) {
        val target = editing
        var name by remember(target) { mutableStateOf(target?.name ?: "") }
        var desc by remember(target) { mutableStateOf(target?.description ?: "") }
        var sys by remember(target) { mutableStateOf(target?.systemPrompt ?: "") }
        var model by remember(target) { mutableStateOf(target?.preferredModelId ?: "") }

        AlertDialog(
            onDismissRequest = { creating = false; editing = null },
            containerColor = palette.elevated,
            titleContentColor = palette.textPrimary,
            textContentColor = palette.textPrimary,
            title = { Text(if (target == null) "Nouveau projet" else "Modifier le projet") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(value = name, onValueChange = { name = it }, label = { Text("Nom") }, singleLine = true)
                    OutlinedTextField(value = desc, onValueChange = { desc = it }, label = { Text("Description") }, singleLine = true)
                    OutlinedTextField(value = sys, onValueChange = { sys = it }, label = { Text("Prompt système") }, minLines = 3)
                    OutlinedTextField(value = model, onValueChange = { model = it }, label = { Text("ID modèle préféré (optionnel)") }, singleLine = true)
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.saveProject(target?.id, name, desc, sys, model)
                    creating = false
                    editing = null
                }) {
                    Text("Enregistrer", color = palette.accent)
                }
            },
            dismissButton = {
                TextButton(onClick = { creating = false; editing = null }) {
                    Text("Annuler", color = palette.textSecondary)
                }
            }
        )
    }
}
