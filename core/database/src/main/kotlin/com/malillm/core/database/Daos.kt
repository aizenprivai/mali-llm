package com.malillm.core.database

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Update
import kotlinx.coroutines.flow.Flow

@Dao
interface ConversationDao {
    @Query("SELECT * FROM conversations WHERE isArchived = 0 ORDER BY isPinned DESC, updatedAtMs DESC")
    fun observeActive(): Flow<List<ConversationEntity>>

    @Query("SELECT * FROM conversations WHERE isArchived = 1 ORDER BY updatedAtMs DESC")
    fun observeArchived(): Flow<List<ConversationEntity>>

    @Query("SELECT * FROM conversations ORDER BY isPinned DESC, updatedAtMs DESC")
    suspend fun getAll(): List<ConversationEntity>

    @Query("SELECT * FROM conversations WHERE id = :id LIMIT 1")
    suspend fun getById(id: String): ConversationEntity?

    @Query(
        "SELECT DISTINCT c.* FROM conversations c " +
            "LEFT JOIN messages m ON c.id = m.conversationId " +
            "WHERE c.title LIKE '%' || :query || '%' OR m.content LIKE '%' || :query || '%' " +
            "ORDER BY c.isPinned DESC, c.updatedAtMs DESC"
    )
    fun search(query: String): Flow<List<ConversationEntity>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(conv: ConversationEntity)

    @Update
    suspend fun update(conv: ConversationEntity)

    @Query("DELETE FROM conversations WHERE id = :id")
    suspend fun deleteById(id: String)

    @Query("SELECT * FROM messages WHERE conversationId = :convId ORDER BY orderIndex ASC, createdAtMs ASC")
    fun observeMessages(convId: String): Flow<List<MessageEntity>>

    @Query("SELECT * FROM messages WHERE conversationId = :convId ORDER BY orderIndex ASC, createdAtMs ASC")
    suspend fun getMessages(convId: String): List<MessageEntity>

    @Query("SELECT * FROM messages WHERE role = 'assistant' ORDER BY createdAtMs DESC")
    fun observeAllAssistantMessages(): Flow<List<MessageEntity>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertMessage(msg: MessageEntity)

    @Query("DELETE FROM messages WHERE conversationId = :convId AND orderIndex >= :fromIndex")
    suspend fun deleteMessagesFrom(convId: String, fromIndex: Int)

    @Query("UPDATE messages SET feedback = :feedback WHERE id = :messageId")
    suspend fun updateFeedback(messageId: String, feedback: Int)
}

@Dao
interface ProjectDao {
    @Query("SELECT * FROM projects ORDER BY updatedAtMs DESC")
    fun observeAll(): Flow<List<ProjectEntity>>

    @Query("SELECT * FROM projects ORDER BY updatedAtMs DESC")
    suspend fun getAll(): List<ProjectEntity>

    @Query("SELECT * FROM projects WHERE id = :id LIMIT 1")
    suspend fun getById(id: String): ProjectEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(project: ProjectEntity)

    @Query("DELETE FROM projects WHERE id = :id")
    suspend fun deleteById(id: String)
}

@Dao
interface BenchmarkDao {
    @Query("SELECT * FROM benchmark_runs ORDER BY createdAtMs DESC LIMIT 100")
    fun observeHistory(): Flow<List<BenchmarkRunEntity>>

    @Insert
    suspend fun insert(run: BenchmarkRunEntity): Long

    @Query("DELETE FROM benchmark_runs WHERE id = :id")
    suspend fun deleteById(id: Long)

    @Query("DELETE FROM benchmark_runs")
    suspend fun clearAll()
}

@Dao
interface ModelProfileDao {
    @Query("SELECT * FROM model_profiles")
    fun observeAll(): Flow<List<ModelProfileEntity>>

    @Query("SELECT * FROM model_profiles WHERE modelId = :modelId LIMIT 1")
    suspend fun get(modelId: String): ModelProfileEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(profile: ModelProfileEntity)

    @Query("DELETE FROM model_profiles WHERE modelId = :modelId")
    suspend fun delete(modelId: String)
}
