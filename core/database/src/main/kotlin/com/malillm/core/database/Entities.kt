package com.malillm.core.database

import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(tableName = "conversations")
data class ConversationEntity(
    @PrimaryKey val id: String,
    val title: String,
    val modelId: String = "",
    val projectId: String? = null,
    val systemPrompt: String = "",
    val isPinned: Boolean = false,
    val isArchived: Boolean = false,
    val createdAtMs: Long = System.currentTimeMillis(),
    val updatedAtMs: Long = System.currentTimeMillis()
)

@Entity(
    tableName = "messages",
    foreignKeys = [
        ForeignKey(
            entity = ConversationEntity::class,
            parentColumns = ["id"],
            childColumns = ["conversationId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("conversationId")]
)
data class MessageEntity(
    @PrimaryKey val id: String,
    val conversationId: String,
    val role: String, // "user" | "assistant" | "system"
    val content: String,
    val thinking: String = "",
    val feedback: Int = 0, // -1 dislike, 0 none, +1 like
    val statsJson: String = "",
    val createdAtMs: Long = System.currentTimeMillis(),
    val orderIndex: Int = 0
)

@Entity(tableName = "projects")
data class ProjectEntity(
    @PrimaryKey val id: String,
    val name: String,
    val description: String = "",
    val systemPrompt: String = "",
    val preferredModelId: String = "",
    val createdAtMs: Long = System.currentTimeMillis(),
    val updatedAtMs: Long = System.currentTimeMillis()
)

@Entity(tableName = "benchmark_runs")
data class BenchmarkRunEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val modelId: String,
    val modelName: String,
    val quant: String,
    val backend: String,
    val deviceName: String,
    val promptTokens: Int,
    val genTokens: Int,
    val prefillMs: Double,
    val decodeMs: Double,
    val prefillTokS: Double,
    val decodeTokS: Double,
    val gpuMb: Double,
    val kvCacheMb: Double,
    val createdAtMs: Long = System.currentTimeMillis()
)

@Entity(tableName = "model_profiles")
data class ModelProfileEntity(
    @PrimaryKey val modelId: String,
    val configJson: String,
    val updatedAtMs: Long = System.currentTimeMillis()
)
