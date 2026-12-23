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
rootProject.name = "TrustVoiceCaller"
include(":app")      // TrustVoice phone app
include(":sound")    // noise filter, spectrogram and audio input, used by both apps
include(":cleaner")  // Noise Cleaner: the noise filter on its own
