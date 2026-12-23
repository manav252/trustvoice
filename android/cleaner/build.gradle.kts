plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The "noisy sample" button plays people speaking in strong wind, which is not in Git:
// scripts/fetch_noise_sample.py puts it into the data folder. Without it the button is hidden.
val sampleDir = providers.environmentVariable("TRUSTVOICE_DATA_ROOT")
    .orElse(System.getProperty("user.home") + "/trustvoice-data")
    .map { file("$it/wind_sample") }

android {
    namespace = "com.trustvoice.noisecleaner"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.trustvoice.noisecleaner"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            // Test builds only. A store release needs its own key.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    sourceSets["main"].assets.srcDir(sampleDir)
}

dependencies {
    implementation(project(":sound"))
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
}
