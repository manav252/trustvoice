plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The "noisy sample" button plays people speaking in strong wind, which is not in Git:
// scripts/fetch_noise_sample.py puts it into the data folder. Without it the button is hidden.
val sampleDir = providers.environmentVariable("TRUSTVOICE_DATA_ROOT")
    .orElse(System.getProperty("user.home") + "/trustvoice-data")
    .map { file("$it/wind_sample") }

// The noise filter is the web page's, not in Git: scripts/noise_cleaner_web.py --prepare gets it.
val filterFile = rootDir.resolve("../frontend/noise_cleaner/vendor/dpdfnet4.onnx")
val filterAssets = layout.buildDirectory.dir("filter")
val copyFilter by tasks.registering(Sync::class) {
    from(filterFile)
    into(filterAssets)
    doFirst { check(filterFile.exists()) { "The noise filter is missing. Run: python3 scripts/noise_cleaner_web.py --prepare" } }
}
tasks.named("preBuild") { dependsOn(copyFilter) }

android {
    namespace = "com.trustvoice.noisecleaner"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.trustvoice.noisecleaner"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "2.0"
        // 64-bit ARM phones. An Intel emulator needs -Pabi=x86_64.
        ndk { abiFilters += (findProperty("abi") as String? ?: "arm64-v8a").split(",") }
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // Test builds only. A store release needs its own key.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    sourceSets["main"].assets.srcDirs(sampleDir, filterAssets)
    packaging { jniLibs { useLegacyPackaging = true } } // compressed: a 12 MB smaller APK
}

dependencies {
    implementation(project(":sound"))
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.22.0") // the library for this computer
}
