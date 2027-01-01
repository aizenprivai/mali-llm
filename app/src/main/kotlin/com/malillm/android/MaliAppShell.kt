package com.malillm.android

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.Code
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.malillm.core.database.ConversationEntity
import com.malillm.core.ui.LocalMaliPalette
import com.malillm.core.ui.MaliTheme
import com.malillm.feature.artifacts.ArtifactsScreen
import com.malillm.feature.benchmarks.BenchmarksScreen
import com.malillm.feature.chat.ChatScreen
import com.malillm.feature.chat.ClaudeHistoryDrawer
import com.malillm.feature.chat.TextInputDialog
import com.malillm.feature.code.CodeScreen
import com.malillm.feature.downloads.DownloadsScreen
import com.malillm.feature.models.ModelsScreen
import com.malillm.feature.projects.ProjectsScreen
import com.malillm.feature.settings.SettingsScreen
import kotlinx.coroutines.launch

private object Routes {
    const val CHAT = "chat"
    const val PROJECTS = "projects"
    const val CODE = "code"
    const val ARTIFACTS = "artifacts"
    const val MODELS = "models"
    const val DOWNLOADS = "downloads"
    const val BENCHMARKS = "benchmarks"
    const val SETTINGS = "settings"
}

private data class BottomNavTab(val route: String, val label: String, val icon: ImageVector)

private val primaryTabs = listOf(
    BottomNavTab(Routes.CHAT, "Conversation", Icons.Outlined.ChatBubbleOutline),
    BottomNavTab(Routes.PROJECTS, "Projets", Icons.Outlined.FolderOpen),
    BottomNavTab(Routes.CODE, "Code", Icons.Outlined.Code),
    BottomNavTab(Routes.ARTIFACTS, "Artéfacts", Icons.Outlined.Description)
)

@Composable
fun MaliAppShell(
    container: AppContainer,
    dictationText: String?,
    onConsumeDictation: () -> Unit,
    onRequestChatAttachment: () -> Unit,
    onRequestImportModels: () -> Unit,
    onRequestImportBackup: () -> Unit,
    onRequestMic: () -> Unit,
    onShareText: (String) -> Unit,
    onSpeakText: (String) -> Unit
) {
    val prefs by container.preferencesRepository.preferences.collectAsState(initial = com.malillm.core.ui.AppPreferences())

    MaliTheme(themeMode = prefs.themeMode) {
        val palette = LocalMaliPalette.current
        val navController = rememberNavController()
        val drawerState = rememberDrawerState(DrawerValue.Closed)
        val scope = rememberCoroutineScope()

        val conversations by container.chatViewModel.conversations.collectAsState()
        val archived by container.chatViewModel.archivedConversations.collectAsState()
        val activeConvId by container.chatViewModel.activeConversationId.collectAsState()
        val searchQuery by container.chatViewModel.searchQuery.collectAsState()

        val backStackEntry by navController.currentBackStackEntryAsState()
        val currentRoute = backStackEntry?.destination?.route ?: Routes.CHAT
        val showBottomNav = primaryTabs.any { it.route == currentRoute }

        var renamingConv by remember { mutableStateOf<ConversationEntity?>(null) }

        fun navigateTop(route: String) {
            scope.launch { drawerState.close() }
            navController.navigate(route) {
                launchSingleTop = true
            }
        }

        ModalNavigationDrawer(
            drawerState = drawerState,
            gesturesEnabled = showBottomNav,
            drawerContent = {
                ClaudeHistoryDrawer(
                    conversations = conversations,
                    archivedConversations = archived,
                    activeConversationId = activeConvId,
                    searchQuery = searchQuery,
                    onSearchChange = container.chatViewModel::setSearchQuery,
                    onNewChat = {
                        container.chatViewModel.startNewConversation()
                        navigateTop(Routes.CHAT)
                    },
                    onSelectConversation = { id ->
                        container.chatViewModel.openConversation(id)
                        navigateTop(Routes.CHAT)
                    },
                    onRenameRequest = { renamingConv = it },
                    onTogglePin = container.chatViewModel::togglePin,
                    onToggleArchive = container.chatViewModel::toggleArchive,
                    onDelete = container.chatViewModel::deleteConversation,
                    onOpenModels = { navigateTop(Routes.MODELS) },
                    onOpenDownloads = { navigateTop(Routes.DOWNLOADS) },
                    onOpenBenchmarks = { navigateTop(Routes.BENCHMARKS) },
                    onOpenSettings = { navigateTop(Routes.SETTINGS) }
                )
            }
        ) {
            Scaffold(
                containerColor = palette.background,
                bottomBar = {
                    if (showBottomNav) {
                        NavigationBar(
                            containerColor = palette.chatSurface,
                            tonalElevation = 0.dp
                        ) {
                            primaryTabs.forEach { tab ->
                                val selected = currentRoute == tab.route
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = { navigateTop(tab.route) },
                                    icon = {
                                        Icon(
                                            imageVector = tab.icon,
                                            contentDescription = tab.label,
                                            modifier = Modifier.size(20.dp)
                                        )
                                    },
                                    label = {
                                        Text(
                                            tab.label,
                                            style = androidx.compose.material3.MaterialTheme.typography.labelMedium,
                                            fontSize = 10.5.sp
                                        )
                                    },
                                    colors = NavigationBarItemDefaults.colors(
                                        selectedIconColor = palette.accent,
                                        selectedTextColor = palette.accent,
                                        unselectedIconColor = palette.textMuted,
                                        unselectedTextColor = palette.textMuted,
                                        indicatorColor = palette.accent.copy(alpha = 0.12f)
                                    )
                                )
                            }
                        }
                    }
                }
            ) { innerPadding ->
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(palette.background)
                        .padding(innerPadding)
                ) {
                    NavHost(navController = navController, startDestination = Routes.CHAT) {
                        composable(Routes.CHAT) {
                            ChatScreen(
                                viewModel = container.chatViewModel,
                                externalDictationText = dictationText,
                                onConsumeDictation = onConsumeDictation,
                                onOpenDrawer = { scope.launch { drawerState.open() } },
                                onOpenModels = { navigateTop(Routes.MODELS) },
                                onRequestAttachment = onRequestChatAttachment,
                                onRequestMic = onRequestMic,
                                onShareText = onShareText,
                                onSpeakText = onSpeakText
                            )
                        }
                        composable(Routes.PROJECTS) {
                            ProjectsScreen(
                                viewModel = container.projectsViewModel,
                                onOpenDrawer = { scope.launch { drawerState.open() } },
                                onStartProjectChat = { proj ->
                                    container.chatViewModel.startNewConversation(
                                        projectId = proj.id,
                                        systemPrompt = proj.systemPrompt,
                                        preferredModelId = proj.preferredModelId
                                    )
                                    navigateTop(Routes.CHAT)
                                }
                            )
                        }
                        composable(Routes.CODE) {
                            CodeScreen(
                                viewModel = container.codeViewModel,
                                onOpenDrawer = { scope.launch { drawerState.open() } },
                                onStartCodingSession = {
                                    container.chatViewModel.startNewConversation(
                                        systemPrompt = "Tu es un ingénieur logiciel senior. Réponds avec du code propre, complet et directement exécutable."
                                    )
                                    navigateTop(Routes.CHAT)
                                },
                                onOpenConversation = { id ->
                                    container.chatViewModel.openConversation(id)
                                    navigateTop(Routes.CHAT)
                                }
                            )
                        }
                        composable(Routes.ARTIFACTS) {
                            ArtifactsScreen(
                                viewModel = container.artifactsViewModel,
                                onOpenDrawer = { scope.launch { drawerState.open() } },
                                onShareArtifact = onShareText
                            )
                        }
                        composable(Routes.MODELS) {
                            ModelsScreen(
                                viewModel = container.modelsViewModel,
                                onBack = { navController.popBackStack() },
                                onRequestImportFiles = onRequestImportModels,
                                onOpenDownloads = { navigateTop(Routes.DOWNLOADS) }
                            )
                        }
                        composable(Routes.DOWNLOADS) {
                            DownloadsScreen(
                                viewModel = container.downloadsViewModel,
                                onBack = { navController.popBackStack() }
                            )
                        }
                        composable(Routes.BENCHMARKS) {
                            BenchmarksScreen(
                                viewModel = container.benchmarksViewModel,
                                onBack = { navController.popBackStack() }
                            )
                        }
                        composable(Routes.SETTINGS) {
                            SettingsScreen(
                                viewModel = container.settingsViewModel,
                                onBack = { navController.popBackStack() },
                                onExportBackup = onShareText,
                                onRequestImportBackup = onRequestImportBackup
                            )
                        }
                    }
                }
            }
        }

        renamingConv?.let { conv ->
            TextInputDialog(
                title = "Renommer la conversation",
                initialValue = conv.title,
                placeholder = "Nouveau titre…",
                confirmLabel = "Renommer",
                onConfirm = { newTitle -> container.chatViewModel.renameConversation(conv.id, newTitle) },
                onDismiss = { renamingConv = null }
            )
        }
    }
}
