# Copilot Instructions — packages/inputmethods

This repository contains two Android input method implementations that are part of the AOSP/QSSI platform build. All builds use the Android build system (Soong/`m`/`mmm`), not Gradle.

## Modules

| Module | Package | Description |
|--------|---------|-------------|
| `LatinIME` | `com.android.inputmethod.latin` | Full-featured touch keyboard with JNI suggestion engine |
| `LeanbackIME` | `com.android.inputmethod.leanback` | Minimal keyboard for Android TV (D-pad/remote input) |

## Build Commands

From an Android build environment (after `source build/envsetup.sh && lunch`):

```bash
# Build LatinIME app
mmm packages/inputmethods/LatinIME/java

# Build native JNI library
mmm packages/inputmethods/LatinIME/native/jni

# Build LeanbackIME
mmm packages/inputmethods/LeanbackIME

# Build everything in this directory
mmm packages/inputmethods/LatinIME
```

## Testing

### LatinIME — Android instrumentation tests (device/emulator)
```bash
# Full setup + run via atest (recommended)
tapas adb LatinIME LatinIMETests arm64 userdebug && \
DISABLE_PROGUARD=true make -j LatinIME && \
adb install -r $OUT/system/app/LatinIME/LatinIME.apk && \
atest LatinIMETests

# Run a single test class
atest LatinIMETests:<TestClassName>
```

### Native C++ unit tests (can run on host)
```bash
# From the native/jni directory (requires AOSP env)
source native/jni/run-tests.sh --host

# Or build and run manually
mmm packages/inputmethods/LatinIME/native/jni
$ANDROID_HOST_OUT/bin/liblatinime_host_unittests
```

## Architecture — LatinIME

### Java layer (`java/src/com/android/inputmethod/`)
- **`latin/LatinIME.java`** — top-level `InputMethodService`; entry point for all input events
- **`latin/inputlogic/InputLogic.java`** — handles key processing, composing word, auto-correction decisions
- **`latin/RichInputConnection.java`** — wraps `InputConnection` with richer state tracking
- **`keyboard/`** — keyboard rendering and layout: `Keyboard`, `KeyboardView`, `MainKeyboardView`, `KeyboardSwitcher`, `PointerTracker`
- **`latin/Suggest.java`** — coordinates suggestion fetch from `DictionaryFacilitator`
- **`latin/DictionaryFacilitatorImpl.java`** — aggregates multiple `Dictionary` sources (main, user, contacts, personalization)
- **`latin/makedict/`** — Java-side dictionary format (read/write `.dict` binary format)
- **`latin/settings/`** — `Settings`, `SettingsValues` — user preferences and per-locale config
- **`latin/define/`** — compile-time feature flags (`ProductionFlags`, `DecoderSpecificConstants`)

### Native layer (`native/jni/`)
- **`libjni_latinime`** — shared library exposing JNI methods for suggestion (proximity scoring, trie lookup)
- **`src/suggest/`** — core suggestion engine: `Suggest`, `DicNode` tree traversal, typing/gesture policy
- **`src/dictionary/`** — binary dictionary I/O: v2 (Patricia trie) and v4 (language model) formats
- **`src/suggest/policyimpl/typing/`** vs **`gesture/`** — separate scoring policies for tap-typing vs swipe/gesture

### Common library (`common/`)
- `latinime-common` — shared Java types used by both the app and host-side dicttool (host_supported)

### Dicttool (`tools/dicttool/`)
- Host-side tool for inspecting, creating, and converting `.dict` binary dictionary files

## Key Conventions

### Java↔Native boundary
Constants that must stay in sync between Java and C++ are explicitly called out in code:
- `DecoderSpecificConstants.DICTIONARY_MAX_WORD_LENGTH` (= 48) **must match** `MAX_WORD_LENGTH` in `native/jni/src/defines.h`
- `MAX_PREV_WORD_COUNT_FOR_N_GRAM` similarly mirrors a native constant

### Feature flags
- `ProductionFlags` (Java) holds boolean flags for features that are disabled for production; check here before assuming a feature is active
- `DebugFlags` provides debug-only toggles

### Dictionary resources
- `.dict` files must not be compressed by aapt: both `java/Android.bp` and `tests/Android.bp` pass `-0 .dict` to aaptflags
- Dictionary files are mmap'd at runtime; do not load them fully into heap

### Build targets
- `LatinIME` app — `product_specific: true`, signed with `shared` certificate, links `libjni_latinime`
- `LeanbackIME` app — `product_specific: true`, uses `system_current` SDK, no native dependency
- `latinime-common` library — `host_supported: true` (used by dicttool on host)
- `liblatinime_unittests` — `host_supported: true`, run natively without a device

### Test instrumentation
- `LatinIMETests` instruments `LatinIME`; both must be built together and `LatinIME.apk` must be installed before running tests
- `DISABLE_PROGUARD=true` is required when running instrumentation tests so test reflection works
