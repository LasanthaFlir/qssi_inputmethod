#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <string>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <sstream>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnCommon.h"
#include "QnnLog.h"
#include "HTP/QnnHtpDevice.h"
#include "QnnWrapperUtils.hpp"

using namespace qnn_wrapper_api;

#define LOG_TAG "QnnMoonshine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// Moonshine encoder expects fixed 30-second input: 16kHz × 30s = 480000 samples
// Output: [1, 1248, 288] hidden states (Moonshine Tiny)
#define N_SAMPLES_MAX 480000

typedef Qnn_ErrorHandle_t (*QnnInterfaceGetProviders_t)(const QnnInterface_t ***, uint32_t *);
typedef ModelError_t (*ModelComposeFn_t)(
        Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
        const GraphConfigInfo_t **, uint32_t, GraphInfoPtr_t **, uint32_t *,
        bool, QnnLog_Callback_t, QnnLog_Level_t);

struct QnnState {
    void *backendLib  = nullptr;
    void *modelLib    = nullptr;
    QNN_INTERFACE_VER_TYPE qnnIface{};
    Qnn_BackendHandle_t backend  = nullptr;
    Qnn_DeviceHandle_t  device   = nullptr;
    Qnn_ContextHandle_t context  = nullptr;
    GraphInfoPtr_t     *graphsInfo = nullptr;
    uint32_t            numGraphs  = 0;
    std::vector<std::vector<uint8_t>> inBufs, outBufs;
    bool initialized = false;
};
static QnnState g_qnn;

static std::string swapAbiDir(const std::string &dir) {
    constexpr const char *kArm64 = "/arm64";
    constexpr const char *kArm64v8a = "/arm64-v8a";
    if (dir.size() >= strlen(kArm64) &&
        dir.compare(dir.size() - strlen(kArm64), strlen(kArm64), kArm64) == 0) {
        return dir.substr(0, dir.size() - strlen(kArm64)) + kArm64v8a;
    }
    if (dir.size() >= strlen(kArm64v8a) &&
        dir.compare(dir.size() - strlen(kArm64v8a), strlen(kArm64v8a), kArm64v8a) == 0) {
        return dir.substr(0, dir.size() - strlen(kArm64v8a)) + kArm64;
    }
    return dir;
}

static void *dlopenWithFallback(const std::string &libDir,
                                const char *libName,
                                std::string &resolvedPath,
                                std::string &errors) {
    std::vector<std::string> candidates;
    if (!libDir.empty()) {
        candidates.push_back(libDir + "/" + libName);
        std::string swapped = swapAbiDir(libDir);
        if (swapped != libDir) candidates.push_back(swapped + "/" + libName);
    }
    // Last fallback: let the dynamic linker resolve by soname in the app namespace.
    candidates.emplace_back(libName);

    std::ostringstream oss;
    for (const auto &path : candidates) {
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h) {
            resolvedPath = path;
            return h;
        }
        const char *err = dlerror();
        oss << path << " => " << (err ? err : "unknown") << "\n";
    }
    errors = oss.str();
    return nullptr;
}

static uint32_t tensorElems(const Qnn_Tensor_t &t) {
    uint32_t n = 1;
    for (uint32_t i = 0; i < t.v1.rank; i++) n *= t.v1.dimensions[i];
    return n;
}

static uint32_t dataTypeBytes(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:          return 4;
        case QNN_DATATYPE_FLOAT_16:          return 2;
        case QNN_DATATYPE_UINT_16:
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:   return 2;
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UFIXED_POINT_8:    return 1;
        default:                             return 4;
    }
}

static void qnnLogCallback(const char *fmt, QnnLog_Level_t lvl, uint64_t /*ts*/, va_list args) {
    if (lvl > QNN_LOG_LEVEL_WARN) return;
    char buf[512];
    vsnprintf(buf, sizeof(buf), fmt, args);
    if (lvl == QNN_LOG_LEVEL_ERROR) LOGE("QNN: %s", buf);
    else                            LOGI("QNN: %s", buf);
}

// ---------------------------------------------------------------------------
// JNI: initMoonshine
// jLibDir — applicationInfo.nativeLibraryDir on the Android side
// Returns "" on success, error message on failure.
// ---------------------------------------------------------------------------
extern "C" JNIEXPORT jstring JNICALL
Java_com_example_qnnmoonshine_MoonshineInference_initMoonshine(
        JNIEnv *env, jobject /*thiz*/, jstring jLibDir) {

    auto jstr2std = [&](jstring js) -> std::string {
        const char *c = env->GetStringUTFChars(js, nullptr);
        std::string s(c);
        env->ReleaseStringUTFChars(js, c);
        return s;
    };
    auto retErr = [&](const std::string &msg) -> jstring {
        LOGE("%s", msg.c_str());
        return env->NewStringUTF(msg.c_str());
    };

    std::string libDir = jstr2std(jLibDir);
    std::string swappedLibDir = swapAbiDir(libDir);
    std::string adspPath = libDir;
    if (swappedLibDir != libDir) adspPath += ";" + swappedLibDir;
    // Include standard DSP search roots used by QNN HTP runtimes.
    adspPath += ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/system_ext/lib/rfsa/adsp";

    setenv("ADSP_LIBRARY_PATH", adspPath.c_str(), 1);
    LOGI("ADSP_LIBRARY_PATH=%s", adspPath.c_str());

    // ---- Load QNN HTP backend ----
    std::string backendResolved, backendErrors;
    g_qnn.backendLib = dlopenWithFallback(libDir, "libQnnHtp.so", backendResolved, backendErrors);
    if (!g_qnn.backendLib)
        return retErr(std::string("dlopen backend failed; attempts:\n") + backendErrors);
    LOGI("Loaded backend from: %s", backendResolved.c_str());

    auto getProviders = (QnnInterfaceGetProviders_t)
            dlsym(g_qnn.backendLib, "QnnInterface_getProviders");
    if (!getProviders)
        return retErr("QnnInterface_getProviders not found");

    const QnnInterface_t **providers = nullptr;
    uint32_t nProv = 0;
    if (getProviders(&providers, &nProv) != QNN_SUCCESS || nProv == 0)
        return retErr("No QNN providers found");

    g_qnn.qnnIface = providers[0]->QNN_INTERFACE_VER_NAME;
    auto &q = g_qnn.qnnIface;

    Qnn_LogHandle_t logHandle = nullptr;
    q.logCreate(qnnLogCallback, QNN_LOG_LEVEL_WARN, &logHandle);

    if (q.backendCreate(logHandle, nullptr, &g_qnn.backend) != QNN_SUCCESS)
        return retErr("backendCreate failed");

    // ---- Create HTP device ----
    QnnHtpDevice_CustomConfig_t htpCfg{};
    htpCfg.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
    htpCfg.useSignedProcessDomain.deviceId              = 0;
    htpCfg.useSignedProcessDomain.useSignedProcessDomain = false;
    const QnnDevice_Config_t *devCfgs[] = {
        reinterpret_cast<const QnnDevice_Config_t *>(&htpCfg), nullptr
    };
    if (q.deviceCreate(logHandle, devCfgs, &g_qnn.device) != QNN_SUCCESS) {
        LOGI("deviceCreate not supported, continuing without explicit device handle");
        g_qnn.device = nullptr;
    }

    // ---- Create context ----
    if (q.contextCreate(g_qnn.backend, g_qnn.device, nullptr, &g_qnn.context) != QNN_SUCCESS)
        return retErr("contextCreate failed");

    // ---- Load model .so and compose graphs ----
    std::string modelResolved, modelErrors;
    g_qnn.modelLib = dlopenWithFallback(libDir, "libmoonshine_encoder_qnn_quant.so", modelResolved, modelErrors);
    if (!g_qnn.modelLib)
        return retErr(std::string("dlopen model failed; attempts:\n") + modelErrors);
    LOGI("Loaded model lib from: %s", modelResolved.c_str());

    auto compose = (ModelComposeFn_t) dlsym(g_qnn.modelLib, "QnnModel_composeGraphs");
    if (!compose)
        return retErr("QnnModel_composeGraphs not found");

    ModelError_t mErr = compose(
            g_qnn.backend, q, g_qnn.context,
            nullptr, 0,
            &g_qnn.graphsInfo, &g_qnn.numGraphs,
            false, nullptr, QNN_LOG_LEVEL_WARN);
    if (mErr != MODEL_NO_ERROR || g_qnn.numGraphs == 0)
        return retErr("composeGraphs failed: " + std::to_string(mErr));

    LOGI("Composed %u graph(s)", g_qnn.numGraphs);

    for (uint32_t i = 0; i < g_qnn.numGraphs; i++) {
        if (q.graphFinalize(g_qnn.graphsInfo[i]->graph, nullptr, nullptr) != QNN_SUCCESS)
            return retErr("graphFinalize failed for graph " + std::to_string(i));
    }

    // ---- Allocate I/O buffers for graph 0 ----
    GraphInfo_t *gi = g_qnn.graphsInfo[0];

    g_qnn.inBufs.resize(gi->numInputTensors);
    for (uint32_t i = 0; i < gi->numInputTensors; i++) {
        uint32_t bytes = tensorElems(gi->inputTensors[i])
                       * dataTypeBytes(gi->inputTensors[i].v1.dataType);
        g_qnn.inBufs[i].resize(bytes);
        gi->inputTensors[i].v1.memType            = QNN_TENSORMEMTYPE_RAW;
        gi->inputTensors[i].v1.clientBuf.data     = g_qnn.inBufs[i].data();
        gi->inputTensors[i].v1.clientBuf.dataSize = bytes;
        LOGI("Input[%u]: %u elems, %u bytes, dtype=%d",
             i, tensorElems(gi->inputTensors[i]), bytes,
             (int)gi->inputTensors[i].v1.dataType);
    }

    g_qnn.outBufs.resize(gi->numOutputTensors);
    for (uint32_t i = 0; i < gi->numOutputTensors; i++) {
        uint32_t bytes = tensorElems(gi->outputTensors[i])
                       * dataTypeBytes(gi->outputTensors[i].v1.dataType);
        g_qnn.outBufs[i].resize(bytes);
        gi->outputTensors[i].v1.memType            = QNN_TENSORMEMTYPE_RAW;
        gi->outputTensors[i].v1.clientBuf.data     = g_qnn.outBufs[i].data();
        gi->outputTensors[i].v1.clientBuf.dataSize = bytes;
        LOGI("Output[%u]: %u elems, %u bytes, dtype=%d, scale=%.6f offset=%d",
             i, tensorElems(gi->outputTensors[i]), bytes,
             (int)gi->outputTensors[i].v1.dataType,
             gi->outputTensors[i].v1.quantizeParams.scaleOffsetEncoding.scale,
             gi->outputTensors[i].v1.quantizeParams.scaleOffsetEncoding.offset);
    }

    g_qnn.initialized = true;
    LOGI("QNN Moonshine encoder ready — %u input(s), %u output(s)",
         gi->numInputTensors, gi->numOutputTensors);
    return env->NewStringUTF("");
}

// ---------------------------------------------------------------------------
// JNI: runEncoder
// Accepts raw PCM-16 samples, zero-pads to N_SAMPLES_MAX (96000 = 6s) samples,
// executes the QNN Moonshine encoder graph and returns dequantized float[248*288].
// Unlike Whisper, Moonshine takes raw float32 PCM — no mel spectrogram needed.
// ---------------------------------------------------------------------------
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_example_qnnmoonshine_MoonshineInference_runEncoder(
        JNIEnv *env, jobject /*thiz*/, jshortArray jPcm) {

    if (!g_qnn.initialized) { LOGE("Not initialized"); return nullptr; }

    // Convert PCM16 → float32, zero-pad to N_SAMPLES_MAX
    jsize numSamples = env->GetArrayLength(jPcm);
    jshort *pcmData  = env->GetShortArrayElements(jPcm, nullptr);

    std::vector<float> audio(N_SAMPLES_MAX, 0.0f);
    int copy = (int)std::min((int)numSamples, N_SAMPLES_MAX);
    for (int i = 0; i < copy; i++)
        audio[i] = pcmData[i] / 32768.0f;
    env->ReleaseShortArrayElements(jPcm, pcmData, JNI_ABORT);

    LOGI("Audio: %d samples → padded to %d, range [%.3f, %.3f]",
         copy, N_SAMPLES_MAX,
         *std::min_element(audio.begin(), audio.end()),
         *std::max_element(audio.begin(), audio.end()));

    // Copy / quantise audio into input tensor buffer
    GraphInfo_t *gi   = g_qnn.graphsInfo[0];
    Qnn_Tensor_t &inT = gi->inputTensors[0];

    if (inT.v1.dataType == QNN_DATATYPE_FLOAT_32) {
        memcpy(g_qnn.inBufs[0].data(), audio.data(), audio.size() * sizeof(float));
    } else if (inT.v1.dataType == QNN_DATATYPE_UFIXED_POINT_16 ||
               inT.v1.dataType == QNN_DATATYPE_SFIXED_POINT_16 ||
               inT.v1.dataType == QNN_DATATYPE_UINT_16 ||
               inT.v1.dataType == QNN_DATATYPE_INT_16) {
        float   sc  = inT.v1.quantizeParams.scaleOffsetEncoding.scale;
        int32_t off = inT.v1.quantizeParams.scaleOffsetEncoding.offset;
        uint16_t *dst = reinterpret_cast<uint16_t *>(g_qnn.inBufs[0].data());
        for (size_t i = 0; i < audio.size(); i++) {
            int32_t q = static_cast<int32_t>(lroundf(audio[i] / sc)) - off;
            dst[i] = static_cast<uint16_t>(q < 0 ? 0 : q > 65535 ? 65535 : q);
        }
    } else {
        float   sc  = inT.v1.quantizeParams.scaleOffsetEncoding.scale;
        int32_t off = inT.v1.quantizeParams.scaleOffsetEncoding.offset;
        uint8_t *dst = g_qnn.inBufs[0].data();
        for (size_t i = 0; i < audio.size(); i++) {
            int32_t q = static_cast<int32_t>(lroundf(audio[i] / sc)) - off;
            dst[i] = static_cast<uint8_t>(q < 0 ? 0 : q > 255 ? 255 : q);
        }
    }

    if (g_qnn.qnnIface.graphExecute(
            gi->graph,
            gi->inputTensors,  gi->numInputTensors,
            gi->outputTensors, gi->numOutputTensors,
            nullptr, nullptr) != QNN_SUCCESS) {
        LOGE("graphExecute failed");
        return nullptr;
    }

    // Dequantise output → float[T_enc * 288]  (T_enc=1248 for 480000-sample input, Tiny)
    Qnn_Tensor_t &outT = gi->outputTensors[0];
    uint32_t nOut = tensorElems(outT);

    std::vector<float> out(nOut);
    if (outT.v1.dataType == QNN_DATATYPE_FLOAT_32) {
        memcpy(out.data(), g_qnn.outBufs[0].data(), nOut * sizeof(float));
    } else if (outT.v1.dataType == QNN_DATATYPE_UFIXED_POINT_16 ||
               outT.v1.dataType == QNN_DATATYPE_SFIXED_POINT_16 ||
               outT.v1.dataType == QNN_DATATYPE_UINT_16 ||
               outT.v1.dataType == QNN_DATATYPE_INT_16) {
        float   sc  = outT.v1.quantizeParams.scaleOffsetEncoding.scale;
        int32_t off = outT.v1.quantizeParams.scaleOffsetEncoding.offset;
        uint16_t *src = reinterpret_cast<uint16_t *>(g_qnn.outBufs[0].data());
        for (uint32_t i = 0; i < nOut; i++)
            out[i] = (static_cast<int32_t>(src[i]) + off) * sc;
    } else {
        float   sc  = outT.v1.quantizeParams.scaleOffsetEncoding.scale;
        int32_t off = outT.v1.quantizeParams.scaleOffsetEncoding.offset;
        uint8_t *src = g_qnn.outBufs[0].data();
        for (uint32_t i = 0; i < nOut; i++)
            out[i] = (static_cast<int32_t>(src[i]) + off) * sc;
    }

    jfloatArray result = env->NewFloatArray((jsize)nOut);
    env->SetFloatArrayRegion(result, 0, (jsize)nOut, out.data());
    return result;
}

// ---------------------------------------------------------------------------
// JNI: releaseMoonshine
// ---------------------------------------------------------------------------
extern "C" JNIEXPORT void JNICALL
Java_com_example_qnnmoonshine_MoonshineInference_releaseMoonshine(JNIEnv *, jobject) {
    if (!g_qnn.initialized) return;
    auto &q = g_qnn.qnnIface;
    q.contextFree(g_qnn.context, nullptr);
    if (g_qnn.device) q.deviceFree(g_qnn.device);
    q.backendFree(g_qnn.backend);
    if (g_qnn.modelLib)   dlclose(g_qnn.modelLib);
    if (g_qnn.backendLib) dlclose(g_qnn.backendLib);
    g_qnn = QnnState{};
    LOGI("QNN Moonshine released");
}
