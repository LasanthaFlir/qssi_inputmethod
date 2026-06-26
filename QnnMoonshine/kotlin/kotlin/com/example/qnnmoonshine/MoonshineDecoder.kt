package com.example.qnnmoonshine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.nio.LongBuffer


/**
 * Moonshine Tiny speech-to-text using QNN HTP encoder + ORT decoder:
 *   QNN HTP encoder (libmoonshine_encoder_qnn_quant.so) – INT8 quantized, 16kHz audio → hidden states [1248, 288] (30s window)
 *   moonshine_decoder_init.onnx – BOS + hidden → first-token logits + full KV cache
 *   moonshine_decoder_step.onnx – single token + KV → next-token logits + updated decoder KV
 *
 * Models are bundled in assets/ and copied to getExternalFilesDir() on first launch.
 *
 * Architecture (tiny): 6 decoder layers, 8 heads, head_dim=36, vocab=32768
 * Tokenizer: SentencePiece BPE, BOS=1, EOS=2, ▁ prefix for word boundaries
 * Long audio: split into overlapping 30s windows (20s step, 10s overlap) if audio exceeds 30s.
 * Max tokens: audio_duration_sec × 6.5 (Moonshine recommendation to avoid hallucination loops)
 */
class MoonshineDecoder(context: Context) {

    private val ortEnv = OrtEnvironment.getEnvironment()
    private val initSession: OrtSession
    private val stepSession: OrtSession
    private val vocab: Array<String>
    private val qnnEncoder = MoonshineInference()

    companion object {
        private const val TAG       = "QnnMoonshine"
        private const val BOS       = 1
        private const val EOS       = 2
        private const val N_LAYERS  = 6
        private const val N_HEADS   = 8
        private const val HEAD_DIM  = 36
        private const val T_ENC            = 1248  // fixed: QNN encoder always outputs [1, 1248, 288] (30s window)
        private const val ENCODER_SAMPLES  = 480000 // 30s at 16kHz
        private const val STEP_SAMPLES     = 320000 // 20s step → 10s overlap between consecutive windows
        // RMS amplitude below which a chunk is considered truly silent (more robust than peak amplitude)
        private const val SILENCE_RMS_THRESHOLD = 300.0
        // Moonshine recommends capping at 6.5 tokens per second of input audio
        private const val MAX_TOKENS_PER_SEC = 6.5f

        /** Copy an asset file to destDir only if it does not already exist there. */
        fun copyAssetIfMissing(context: Context, assetName: String, destDir: File) {
            val dest = File(destDir, assetName)
            if (dest.exists()) return
            Log.i(TAG, "Copying asset $assetName → ${dest.absolutePath}")
            context.assets.open(assetName).use { input ->
                FileOutputStream(dest).use { output -> input.copyTo(output) }
            }
            Log.i(TAG, "Copied $assetName (${dest.length() / 1_000_000}MB)")
        }
    }

    init {
        val extDir = context.getExternalFilesDir(null)!!
        // Copy bundled assets to external files dir on first launch (skips if already present)
        copyAssetIfMissing(context, "moonshine_decoder_init.onnx", extDir)
        copyAssetIfMissing(context, "moonshine_decoder_step.onnx", extDir)
        copyAssetIfMissing(context, "moonshine_vocab.json", extDir)

        fun model(name: String): File = File(extDir, name).also {
            Log.i(TAG, "$name  exists=${it.exists()}  ${it.length() / 1_000_000}MB")
            check(it.exists()) { "Model not found: ${it.absolutePath}" }
        }

        val initModelFile = model("moonshine_decoder_init.onnx")
        val stepModelFile = model("moonshine_decoder_step.onnx")
        
        Log.i(TAG, "Model files:")
        Log.i(TAG, "  Init: ${initModelFile.name} (${initModelFile.length()} bytes)")
        Log.i(TAG, "  Step: ${stepModelFile.name} (${stepModelFile.length()} bytes)")

        // Both sessions on CPU
        val initOpts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val stepOpts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        initSession = ortEnv.createSession(initModelFile.absolutePath, initOpts)
        stepSession = ortEnv.createSession(stepModelFile.absolutePath, stepOpts)
        
        Log.i(TAG, "Decoder sessions created successfully")

        // Initialize QNN HTP encoder
        val libDir = context.applicationInfo.nativeLibraryDir
        val err = qnnEncoder.initMoonshine(libDir)
        check(err.isEmpty()) { "QNN encoder init failed: $err" }

        // Load vocab: JSON array where array[id] = token_string
        val vocabFile = File(extDir, "moonshine_vocab.json")
        check(vocabFile.exists()) { "Vocab not found: ${vocabFile.absolutePath}" }
        val arr = JSONArray(vocabFile.readText())
        vocab = Array(arr.length()) { arr.getString(it) }
        Log.i(TAG, "Ready. Vocab size: ${vocab.size}")
        Log.i(TAG, "  Token 0: '${vocab.getOrNull(0)}'")
        Log.i(TAG, "  Token 1 (BOS): '${vocab.getOrNull(1)}'")
        Log.i(TAG, "  Token 2 (EOS): '${vocab.getOrNull(2)}'")
        
        if (vocab.size != 32768) {
            Log.w(TAG, "⚠️ WARNING: Vocab size is ${vocab.size}, expected 32768 for Moonshine Tiny!")
        }

        // Pre-warm NNAPI for stepSession only (initSession runs on CPU).
        val warmT = System.currentTimeMillis()
        val dummyEncKV  = FloatArray(1 * N_HEADS * T_ENC * HEAD_DIM)
        val dummyDecKV  = FloatArray(1 * N_HEADS * 1 * HEAD_DIM)
        val encShape    = longArrayOf(1L, N_HEADS.toLong(), T_ENC.toLong(), HEAD_DIM.toLong())
        val decShape1   = longArrayOf(1L, N_HEADS.toLong(), 1L, HEAD_DIM.toLong())

        val wStepFeed = mutableMapOf<String, OnnxTensor>()
        wStepFeed["input_ids"] = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(BOS.toLong())), longArrayOf(1L, 1L))
        for (li in 0 until N_LAYERS) {
            wStepFeed["past_key_values.$li.decoder.key"]   = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(dummyDecKV), decShape1)
            wStepFeed["past_key_values.$li.decoder.value"] = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(dummyDecKV), decShape1)
            wStepFeed["past_key_values.$li.encoder.key"]   = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(dummyEncKV), encShape)
            wStepFeed["past_key_values.$li.encoder.value"] = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(dummyEncKV), encShape)
        }
        stepSession.run(wStepFeed).close()
        wStepFeed.values.forEach { it.close() }
        Log.i(TAG, "NNAPI warm-up done (${System.currentTimeMillis() - warmT}ms)")
    }

    /**
     * Transcribe 16kHz mono PCM16 samples to text.
     * Audio up to 30s is encoded in a single pass (no chunking = no boundary artefacts).
     * Longer audio is split into overlapping 30s windows (20s step, 10s overlap).
     */
    fun transcribe(pcm: ShortArray): String {
        if (pcm.size <= ENCODER_SAMPLES) {
            return transcribeChunk(pcm)
        }
        val rawTexts   = mutableListOf<String>()  // raw output per chunk (for dedup comparison)
        val outputParts = mutableListOf<String>()  // deduplicated parts to join
        var offset = 0
        var chunkIdx = 0
        while (offset < pcm.size) {
            val end   = minOf(offset + ENCODER_SAMPLES, pcm.size)
            val chunk = pcm.copyOfRange(offset, end)
            val totalChunks = ((pcm.size - ENCODER_SAMPLES + STEP_SAMPLES - 1) / STEP_SAMPLES) + 1
            Log.i(TAG, "Chunk ${chunkIdx + 1}/$totalChunks  samples=[$offset,$end)")
            val text = transcribeChunk(chunk)
            // Trim duplicate words carried over from the overlapping region of the previous chunk.
            val part = if (rawTexts.isEmpty()) text
                       else trimOverlapDuplicate(rawTexts.last(), text)
            rawTexts.add(text)
            if (part.isNotBlank()) outputParts.add(part)
            if (end == pcm.size) break
            offset += STEP_SAMPLES
            chunkIdx++
        }
        return outputParts.joinToString(" ")
    }

    /**
     * Remove the leading words of [next] that duplicate a suffix of [prev], caused by the
     * overlapping window region being decoded twice. Comparison is case-insensitive; up to
     * [maxWords] trailing words of prev are checked.
     */
    private fun trimOverlapDuplicate(prev: String, next: String, maxWords: Int = 12): String {
        if (prev.isBlank() || next.isBlank()) return next
        val prevWords  = prev.trim().lowercase().split("\\s+".toRegex())
        val nextWords  = next.trim().split("\\s+".toRegex())
        val nextLower  = nextWords.map { it.lowercase() }
        val maxLen     = minOf(prevWords.size, nextWords.size, maxWords)
        for (len in maxLen downTo 1) {
            if (prevWords.takeLast(len) == nextLower.take(len)) {
                Log.i(TAG, "Dedup: trimmed $len word(s) from chunk overlap")
                return nextWords.drop(len).joinToString(" ")
            }
        }
        return next
    }

    /**
     * Transcribe a single chunk (≤ ENCODER_SAMPLES) of 16kHz mono PCM16.
     * Runs QNN encoder → ORT init decoder → greedy step loop.
     */
    private fun transcribeChunk(pcm: ShortArray): String {
        val chunkSec = pcm.size.toFloat() / 16000f
        val maxTokens = (chunkSec * MAX_TOKENS_PER_SEC).toInt().coerceAtLeast(10)

        // ── Encoder (QNN HTP) ─────────────────────────────────────────────
        val t0 = System.currentTimeMillis()
        val hidden = qnnEncoder.runEncoder(pcm)
            ?: throw RuntimeException("QNN encoder returned null")
        val tEnc = (hidden.size / 288).toLong()
        Log.i(TAG, "Encoder done: T_enc=$tEnc  (${System.currentTimeMillis() - t0}ms)")

        // ── Decoder init ──────────────────────────────────────────────────
        val bosTensor = OnnxTensor.createTensor(
            ortEnv, LongBuffer.wrap(longArrayOf(BOS.toLong())), longArrayOf(1L, 1L))
        val hiddenTensor = OnnxTensor.createTensor(
            ortEnv, FloatBuffer.wrap(hidden), longArrayOf(1L, tEnc, 288L))

        val t1 = System.currentTimeMillis()
        val initOut = initSession.run(
            mapOf("input_ids" to bosTensor, "encoder_hidden_states" to hiddenTensor))
        bosTensor.close(); hiddenTensor.close()
        Log.i(TAG, "Init decoder done (${System.currentTimeMillis() - t1}ms)")

        val initLogits = readTensor(initOut[0])

        var decK = Array(N_LAYERS) { li -> readTensor(initOut[1 + li * 4 + 0]) }
        var decV = Array(N_LAYERS) { li -> readTensor(initOut[1 + li * 4 + 1]) }
        val encK = Array(N_LAYERS) { li -> readTensor(initOut[1 + li * 4 + 2]) }
        val encV = Array(N_LAYERS) { li -> readTensor(initOut[1 + li * 4 + 3]) }
        initOut.close()

        // ── Greedy step loop ──────────────────────────────────────────────
        var curTok = argmax(initLogits)

        // If the decoder says EOS on the first token, try the best non-EOS token instead
        if (curTok == EOS) {
            // Find the best non-EOS token
            var bestNonEos = -1
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in initLogits.indices) {
                if (i != EOS && initLogits[i] > bestScore) {
                    bestScore = initLogits[i]
                    bestNonEos = i
                }
            }
            if (bestNonEos >= 0) {
                Log.w(TAG, "First token was EOS, using best non-EOS token: $bestNonEos (score=$bestScore)")
                curTok = bestNonEos
            } else {
                Log.i(TAG, "EOS on first token and no valid alternative — returning empty")
                return ""
            }
        }

        val tokens = mutableListOf<Int>()
        val encKShape = longArrayOf(1L, N_HEADS.toLong(), tEnc, HEAD_DIM.toLong())

        val encKTensors = Array(N_LAYERS) { li ->
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(encK[li]), encKShape)
        }
        val encVTensors = Array(N_LAYERS) { li ->
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(encV[li]), encKShape)
        }

        val t2 = System.currentTimeMillis()
        for (step in 0 until maxTokens) {
            if (curTok == EOS) {
                Log.i(TAG, "EOS at step $step")
                break
            }
            tokens.add(curTok)

            // Repetition loop detection — stop if the last 4 tokens form a repeating bigram
            // or any single token fills ≥4 of the last 6 slots.
            if (tokens.size >= 4) {
                val n = tokens.size
                if (tokens[n-4] == tokens[n-2] && tokens[n-3] == tokens[n-1]) {
                    Log.i(TAG, "Repetition loop detected (bigram) at step $step — stopping early")
                    break
                }
            }
            if (tokens.size >= 6) {
                val n = tokens.size
                val recent = tokens.subList(n - 6, n)
                if (recent.groupingBy { it }.eachCount().values.any { it >= 4 }) {
                    Log.i(TAG, "Repetition loop detected (token flood) at step $step — stopping early")
                    break
                }
            }

            val pastT = (1 + step).toLong()
            val decKShape = longArrayOf(1L, N_HEADS.toLong(), pastT, HEAD_DIM.toLong())

            val feed = mutableMapOf<String, OnnxTensor>()
            feed["input_ids"] = OnnxTensor.createTensor(
                ortEnv, LongBuffer.wrap(longArrayOf(curTok.toLong())), longArrayOf(1L, 1L))
            for (li in 0 until N_LAYERS) {
                feed["past_key_values.$li.decoder.key"]   = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(decK[li]), decKShape)
                feed["past_key_values.$li.decoder.value"] = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(decV[li]), decKShape)
                feed["past_key_values.$li.encoder.key"]   = encKTensors[li]
                feed["past_key_values.$li.encoder.value"] = encVTensors[li]
            }

            val stepOut = stepSession.run(feed)
            feed["input_ids"]!!.close()
            for (li in 0 until N_LAYERS) {
                feed["past_key_values.$li.decoder.key"]!!.close()
                feed["past_key_values.$li.decoder.value"]!!.close()
            }

            val logits = readTensor(stepOut[0])
            decK = Array(N_LAYERS) { li -> readTensor(stepOut[1 + li * 2 + 0]) }
            decV = Array(N_LAYERS) { li -> readTensor(stepOut[1 + li * 2 + 1]) }
            stepOut.close()

            curTok = argmax(logits)
        }

        encKTensors.forEach { it.close() }
        encVTensors.forEach { it.close() }

        Log.i(TAG, "Decoded ${tokens.size} tokens in ${System.currentTimeMillis() - t2}ms")
        return decodeTokens(tokens)
    }

    /** Decode token IDs using vocab: replace ▁ with space (SentencePiece convention). */
    private fun decodeTokens(tokens: List<Int>): String {
        val raw = tokens.joinToString("") { id ->
            if (id < vocab.size) vocab[id] else ""
        }
        return raw.replace('▁', ' ').trim()
    }

    /** Read a float tensor from an ORT output value into a plain FloatArray. */
    private fun readTensor(value: Any): FloatArray {
        val t = value as OnnxTensor
        val buf = t.floatBuffer
        return FloatArray(buf.remaining()).also { buf.get(it) }
    }

    /** Returns true if the chunk's RMS energy is below SILENCE_RMS_THRESHOLD. */
    private fun isSilent(pcm: ShortArray): Boolean {
        if (pcm.isEmpty()) return true
        val sumSq = pcm.sumOf { it.toLong() * it.toLong() }
        val rms = Math.sqrt(sumSq.toDouble() / pcm.size)
        return rms < SILENCE_RMS_THRESHOLD
    }

    /** Argmax without boxing. */
    private fun argmax(logits: FloatArray): Int {
        var best = 0
        for (i in 1 until logits.size) if (logits[i] > logits[best]) best = i
        return best
    }

    fun close() {
        qnnEncoder.releaseMoonshine()
        initSession.close()
        stepSession.close()
        ortEnv.close()
    }
}