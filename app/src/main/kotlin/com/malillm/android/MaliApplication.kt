package com.malillm.android

import android.app.Application
import android.content.ComponentCallbacks2

class MaliApplication : Application() {
    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer(this)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL) {
            container.onTrimMemoryCritical()
        }
    }

    override fun onTerminate() {
        container.shutdown()
        super.onTerminate()
    }
}
