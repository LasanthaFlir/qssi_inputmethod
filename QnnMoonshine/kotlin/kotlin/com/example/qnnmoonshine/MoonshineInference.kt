package com.example.qnnmoonshine

class MoonshineInference {
    external fun initMoonshine(libDir: String): String
    external fun runEncoder(pcmShorts: ShortArray): FloatArray?
    external fun releaseMoonshine()

    companion object {
        init { System.loadLibrary("qnn_moonshine") }
    }
}
