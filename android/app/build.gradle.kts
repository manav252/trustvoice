plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.trustvoice.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.trustvoice.app"
        // RoleManager (default dialer / SMS roles) needs Android 10.
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        viewBinding = false
    }
    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("generated/vosk"))
}

// The speech models (vosk-model-small-hi-0.22 for Hindi and Hinglish, vosk-model-small-en-in-0.4
// for Indian English; Apache-2.0, about 42 MB and 36 MB) are bundled into the APK from the data
// folder, never committed. Fetch them with scripts/fetch_vosk_model.sh. A missing model is left
// out with a warning; the app then checks with the other one, or says the models are missing.
val voskModels = mapOf("model-hi" to "vosk-model-small-hi-0.22", "model-en" to "vosk-model-small-en-in-0.4")
val voskDir = providers.environmentVariable("TRUSTVOICE_DATA_ROOT")
    .orElse(System.getProperty("user.home") + "/trustvoice-data")
    .map { file("$it/models/vosk") }

val prepareVoskModel by tasks.registering(Sync::class) {
    into(layout.buildDirectory.dir("generated/vosk"))
    for ((asset, name) in voskModels) {
        val archive = voskDir.get().resolve("$name.tar.gz")
        if (!archive.exists()) { logger.warn("Vosk model not found at $archive: building without it"); continue }
        from(tarTree(resources.gzip(archive))) {
            eachFile { relativePath = RelativePath(true, asset, *relativePath.segments.drop(1).toTypedArray()) }
            includeEmptyDirs = false
        }
        // StorageService re-unpacks a model when its id changes.
        from(resources.text.fromString(name)) { into(asset); rename { "uuid" } }
    }
}
tasks.named("preBuild") { dependsOn(prepareVoskModel) }

dependencies {
    implementation(project(":sound"))
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.recyclerview:recyclerview:1.3.2")
    implementation("androidx.preference:preference-ktx:1.2.1")
    // On-device Hindi speech recognition for the scam phrase check (Apache-2.0).
    implementation("com.alphacephei:vosk-android:0.3.75")
    implementation("net.java.dev.jna:jna:5.18.1@aar")
    testImplementation("junit:junit:4.13.2")
}
