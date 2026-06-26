# QnnMoonshine — AOSP Source Setup

This directory builds the QnnMoonshine speech recognizer from source as part of
the AOSP product image. The Kotlin/C++ sources and binary assets live in the
separate `QNN_VoiceToText` repository and must be copied here before building.

## Step 1 — Clone the source repository

```bash
git clone https://github.com/LasanthaFlir/QNN_VoiceToText.git /tmp/QNN_VoiceToText
```

## Step 2 — Copy sources into this directory

Run this script from `packages/inputmethods/QnnMoonshine/`:

```bash
SRC=/tmp/QNN_VoiceToText/app/src/main
DEST=packages/inputmethods/QnnMoonshine

# Kotlin sources
cp -r $SRC/kotlin/com/example/qnnmoonshine/  $DEST/kotlin/com/example/qnnmoonshine/

# JNI C++ source + QNN SDK headers
cp    $SRC/cpp/qnn_moonshine.cpp             $DEST/cpp/
cp    $SRC/cpp/QnnWrapperUtils.hpp           $DEST/cpp/
cp -r $SRC/cpp/qnn_include/                  $DEST/cpp/qnn_include/

# Prebuilt Qualcomm QNN runtime .so files (arm64 only)
cp $SRC/jniLibs/arm64-v8a/libQnnHtp.so                      $DEST/jniLibs/arm64-v8a/
cp $SRC/jniLibs/arm64-v8a/libQnnHtpPrepare.so                $DEST/jniLibs/arm64-v8a/
cp $SRC/jniLibs/arm64-v8a/libQnnHtpV68Skel.so                $DEST/jniLibs/arm64-v8a/
cp $SRC/jniLibs/arm64-v8a/libQnnHtpV68Stub.so                $DEST/jniLibs/arm64-v8a/
cp $SRC/jniLibs/arm64-v8a/libQnnSystem.so                    $DEST/jniLibs/arm64-v8a/
cp $SRC/jniLibs/arm64-v8a/libmoonshine_encoder_qnn_quant.so  $DEST/jniLibs/arm64-v8a/

# ONNX decoder models + vocabulary (large files — ~230 MB total)
cp $SRC/assets/moonshine_decoder_init.onnx  $DEST/assets/
cp $SRC/assets/moonshine_decoder_step.onnx  $DEST/assets/
cp $SRC/assets/moonshine_vocab.json         $DEST/assets/

# Android resources and manifest
cp -r $SRC/res/          $DEST/res/
cp    $SRC/AndroidManifest.xml  $DEST/
```

## Step 3 — Download ONNX Runtime AAR

The ONNX Runtime AAR is not bundled in the source repo. Download it from Maven
Central and place it at `libs/onnxruntime-android-1.22.0.aar`:

```bash
curl -L -o packages/inputmethods/QnnMoonshine/libs/onnxruntime-android-1.22.0.aar \
  https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar
```

## Step 4 — Add to product makefile

In your device's product makefile (e.g. `device/<oem>/<board>/device.mk`):

```makefile
PRODUCT_PACKAGES += QnnMoonshine
```

## Step 5 — Build

```bash
mmm packages/inputmethods/QnnMoonshine
```

Or as part of a full build:

```bash
make -j$(nproc) QnnMoonshine
```

## Directory layout after setup

```
QnnMoonshine/
├── Android.bp
├── AndroidManifest.xml
├── NOTICE
├── default-permissions-com.example.qnnmoonshine.xml
├── privapp-permissions-com.example.qnnmoonshine.xml
├── sysconfig/
│   └── qnnmoonshine-default-recognizer.xml
├── kotlin/com/example/qnnmoonshine/
│   ├── MoonshineRecognitionService.kt   ← android.speech.RecognitionService impl
│   ├── MoonshineDecoder.kt              ← core inference (encoder + ORT decoder)
│   ├── MoonshineInference.kt            ← JNI bridge (Kotlin side)
│   ├── MicRecorder.kt                   ← VAD + AudioRecord capture
│   ├── TranscriptionService.kt          ← foreground service
│   ├── WavReader.kt
│   ├── Prefs.kt
│   ├── AudioDumper.kt
│   ├── MainActivity.kt
│   └── SettingsActivity.kt
├── cpp/
│   ├── qnn_moonshine.cpp                ← JNI: dlopen QNN HTP encoder
│   ├── QnnWrapperUtils.hpp
│   └── qnn_include/                     ← Qualcomm QNN SDK headers
├── jniLibs/arm64-v8a/
│   ├── libQnnHtp.so                     ← QNN HTP runtime
│   ├── libQnnHtpPrepare.so
│   ├── libQnnHtpV68Skel.so              ← Hexagon v68 DSP skeleton
│   ├── libQnnHtpV68Stub.so              ← FastRPC ARM stub
│   ├── libQnnSystem.so
│   └── libmoonshine_encoder_qnn_quant.so ← INT16-quantized Moonshine encoder
├── assets/
│   ├── moonshine_decoder_init.onnx      ← 78 MB  decoder init (BOS → KV cache)
│   ├── moonshine_decoder_step.onnx      ← 74 MB  decoder step (autoregressive)
│   └── moonshine_vocab.json             ← 437 KB BPE vocabulary (32768 tokens)
├── libs/
│   └── onnxruntime-android-1.22.0.aar   ← download separately (see Step 3)
└── res/
```

## Notes

- `libcdsprpc.so` (Qualcomm FastRPC) is **not bundled** — it must exist on the
  target device at `/vendor/lib64/libcdsprpc.so` (present on QCS6490 devices).
- The encoder runs on the **Hexagon HTP v68 DSP** (~190 ms for 30 s audio).
  Ensure `libQnnHtpV68Skel.so` can be pushed to `/vendor/lib/rfsa/adsp/` or
  the DSP will fall back to CPU.
- To use the 6 s chunked encoder instead, swap `libmoonshine_encoder_qnn_quant`
  for `libmoonshine_encoder_6s_qnn_quant` in `Android.bp` (jni_libs +
  cc_prebuilt_library_shared).
