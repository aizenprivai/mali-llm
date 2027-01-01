package com.malillm.core.database

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [
        ConversationEntity::class,
        MessageEntity::class,
        ProjectEntity::class,
        BenchmarkRunEntity::class,
        ModelProfileEntity::class
    ],
    version = 1,
    exportSchema = false
)
abstract class MaliDatabase : RoomDatabase() {
    abstract fun conversationDao(): ConversationDao
    abstract fun projectDao(): ProjectDao
    abstract fun benchmarkDao(): BenchmarkDao
    abstract fun modelProfileDao(): ModelProfileDao

    companion object {
        fun create(context: Context): MaliDatabase =
            Room.databaseBuilder(
                context.applicationContext,
                MaliDatabase::class.java,
                "mali_llm.db"
            ).fallbackToDestructiveMigration().build()
    }
}
