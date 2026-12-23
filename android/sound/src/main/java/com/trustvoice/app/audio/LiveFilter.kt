package com.trustvoice.app.audio

/** A noise filter for live 16 kHz mono sound (-1 to 1). */
interface LiveFilter {
    /** How many samples later the clean sound comes out. */
    val delay: Int

    /** Takes a block of a multiple of [NoiseFilter.HOP] samples and returns as many clean ones. */
    fun push(x: FloatArray): FloatArray
}
