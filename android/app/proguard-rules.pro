# Services and receivers are referenced from the manifest and kept by default rules.

# Vosk calls native code through JNA, which uses reflection.
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-keep class org.vosk.** { *; }
-dontwarn java.awt.**
