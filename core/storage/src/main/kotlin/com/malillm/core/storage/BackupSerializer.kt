package com.malillm.core.storage

import com.malillm.core.model.ExportedConversation
import com.malillm.core.model.GenerationConfig
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

@Serializable
data class BackupProject(
    val id: String,
    val name: String,
    val description: String,
    val systemPrompt: String,
    val preferredModelId: String,
    val updatedAtMs: Long
)

@Serializable
data class MaliBackupBundle(
    val schemaVersion: Int = 1,
    val exportedAtMs: Long = System.currentTimeMillis(),
    val generationConfig: GenerationConfig = GenerationConfig(),
    val conversations: List<ExportedConversation> = emptyList(),
    val projects: List<BackupProject> = emptyList()
)

object BackupSerializer {
    private val json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    fun encode(bundle: MaliBackupBundle): String = json.encodeToString(bundle)
    fun decode(raw: String): MaliBackupBundle = json.decodeFromString(raw)
}
