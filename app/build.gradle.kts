plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "it.macrocam"
    compileSdk = 34

    defaultConfig {
        applicationId = "it.macrocam"
        minSdk = 24        // richiesto da ONNX Runtime (Android 7.0)
        targetSdk = 34
        versionCode = 6
        versionName = "2.4"

        // Solo le architetture dei telefoni reali: l'app resta più piccola (OpenCV porta le sue librerie native)
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    // Firma fissa: ogni build ha la stessa firma, quindi gli aggiornamenti
    // si installano sopra la versione già presente (senza disinstallare).
    signingConfigs {
        getByName("debug") {
            storeFile = file("macrocamera.keystore")
            storePassword = "macrocamera"
            keyAlias = "macrocamera"
            keyPassword = "macrocamera"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // OpenCV per Android (da Maven Central): serve all'elaborazione del bokeh
    implementation("org.opencv:opencv:4.9.0")
    // ONNX Runtime: esegue il modello di profondità (OpenCV 4.9 non lo sa leggere)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}

// Modello di profondità (Depth Anything V2 Small, circa 99 MB): lo scarica la compilazione e lo mette negli assets.
val scaricaModello by tasks.registering {
    val destinazione = file("src/main/assets/depth.onnx")
    val dimensione = 99373606L
    outputs.file(destinazione)
    doLast {
        file("src/main/assets/midas.onnx").delete()
        if (destinazione.length() != dimensione) {
            destinazione.parentFile.mkdirs()
            uri("https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx").toURL()
                .openStream().use { da -> destinazione.outputStream().use { a -> da.copyTo(a) } }
            check(destinazione.length() == dimensione) { "Download del modello incompleto: ricompila" }
        }
    }
}
tasks.matching { it.name == "preBuild" }.configureEach { dependsOn(scaricaModello) }
