pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "mali-llm-android"

include(":app")
include(":core:model")
include(":core:inference")
include(":core:storage")
include(":core:database")
include(":core:network")
include(":core:ui")
include(":feature:chat")
include(":feature:models")
include(":feature:downloads")
include(":feature:benchmarks")
include(":feature:settings")
include(":feature:projects")
include(":feature:code")
include(":feature:artifacts")
