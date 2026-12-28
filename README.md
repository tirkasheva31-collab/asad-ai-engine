# Asad AI Offline Engine for Android

Asad AI Offline Engine is an Android-oriented native inference bridge that connects Java code to the `llama.cpp` C/C++ library through the Java Native Interface (JNI). It loads a local GGUF model and exposes a small Java API for generating text without sending prompts to a remote inference service.

This repository contains the native bridge and its Android build configuration. It is not a complete Android application: there is currently no app UI, Gradle project, manifest, or bundled language model in the repository.

## Current capabilities

- Load a GGUF model from a filesystem path through `NativeAI.nativeLoadModel(...)`.
- Generate a response from a prompt through `NativeAI.nativeGenerate(...)`.
- Release the loaded model and inference context through `NativeAI.nativeFree()`.
- Build the JNI shared library for Android `arm64-v8a` using the Android NDK and CMake.
- Build against an external checkout of `llama.cpp`.
- Run the native build through the GitHub Actions workflow and publish its installed libraries as a workflow artifact.

The native implementation configures a 2,048-token context and a 512-token batch, uses four threads for context and batch processing, and caps generated output at 512 tokens (192 by default when the requested limit is non-positive). These are implementation defaults, not a performance guarantee.

## Technology and architecture

- **Android NDK:** supplies the Android toolchain and JNI headers.
- **C++17 and CMake:** compile the native shared library.
- **JNI / Java:** `com.asad.ai.NativeAI` declares the native methods implemented in `asad_ai.cpp`.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp):** provides model loading, tokenization, decoding, and sampling.
- **GitHub Actions:** `.github/workflows/asad-ai-build.yml` builds the ARM64 native dependencies and bridge, then uploads the installed libraries as an artifact.

The Java class loads a library named `asad-ai`, corresponding to the native target `asad-ai` and the resulting Android shared object `libasad-ai.so`.

## Repository layout

```text
.
├── .github/
│   └── workflows/
│       └── asad-ai-build.yml
├── android/
│   └── app/
│       └── src/
│           └── main/
│               ├── cpp/
│               │   ├── CMakeLists.txt
│               │   └── asad_ai.cpp
│               └── java/
│                   └── com/
│                       └── asad/
│                           └── ai/
│                               └── NativeAI.java
├── LICENSE
└── README.md
```

## Requirements

- A host environment with CMake 3.18 or newer and Ninja.
- Android SDK command-line tools and Android NDK **27.2.12479018**.
- Git.
- A separate checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp).

The checked-in workflow currently targets **Android API 28** and **ARM64 (`arm64-v8a`)**. Other ABIs and Android API levels have not been configured or verified here.

## Build locally

The following commands mirror the repository's GitHub Actions build. Run them from the repository root in a shell where the Android SDK is installed and `ANDROID_SDK_ROOT` is set.

1. Obtain the source trees:

   ```bash
   git clone https://github.com/tirkasheva31-collab/asad-ai-engine.git
   git clone https://github.com/ggml-org/llama.cpp.git
   ```

   If you already cloned this repository, clone `llama.cpp` alongside it so both directories are children of the same workspace.

2. Set the NDK path and configure/build llama.cpp:

   ```bash
   export ANDROID_NDK="$ANDROID_SDK_ROOT/ndk/27.2.12479018"

   cmake -S ../llama.cpp -B build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
     -DANDROID_ABI=arm64-v8a \
     -DANDROID_PLATFORM=android-28 \
     -DBUILD_SHARED_LIBS=ON \
     -DGGML_NATIVE=OFF \
     -DGGML_CPU_KLEIDIAI=ON \
     -DGGML_OPENMP=OFF \
     -DGGML_LLAMAFILE=OFF \
     -DLLAMA_OPENSSL=OFF \
     -DLLAMA_BUILD_TESTS=OFF \
     -DLLAMA_BUILD_EXAMPLES=OFF \
     -DLLAMA_BUILD_SERVER=OFF \
     -DLLAMA_BUILD_APP=OFF \
     -DLLAMA_BUILD_TOOLS=OFF

   cmake --build build --config Release --parallel 2
   cmake --install build --prefix install --config Release
   ```

3. Configure and build the JNI bridge. From the repository root, the commands below assume the sibling `llama.cpp` checkout is at `../llama.cpp`:

   ```bash
   cmake -S android/app/src/main/cpp -B build-asad-ai -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
     -DANDROID_ABI=arm64-v8a \
     -DANDROID_PLATFORM=android-28 \
     -DLLAMA_CPP_DIR="$PWD/../llama.cpp"

   cmake --build build-asad-ai --target asad-ai --config Release --parallel 2
   ```

4. The bridge shared library is produced at `build-asad-ai/libasad-ai.so`. The CI workflow copies it into the installed library directory alongside the libraries installed by llama.cpp.

> **Integration note:** The Java wrapper calls `System.loadLibrary("asad-ai")`. An Android application integrating this bridge must package `libasad-ai.so` and the required llama.cpp/ggml shared libraries for the target ABI, and provide a valid local GGUF model path. This repository does not currently provide an application module or model asset.

## GitHub Actions / CI

The workflow at [`.github/workflows/asad-ai-build.yml`](.github/workflows/asad-ai-build.yml):

- runs on pushes to `main` and on manual `workflow_dispatch`;
- checks out this repository and the upstream `ggml-org/llama.cpp` repository into separate workspace directories;
- installs CMake and Ninja and provisions Android NDK 27.2.12479018;
- builds llama.cpp and the JNI bridge for `arm64-v8a` / Android API 28; and
- uploads the contents of `install/` as the `asad-ai-android-arm64` artifact.

To run it manually, open the repository's **Actions** tab, select **Build Asad AI Engine**, and choose **Run workflow**. The workflow artifact contains build outputs; it is not an APK.

## Using the Java bridge

The native interface is declared in `android/app/src/main/java/com/asad/ai/NativeAI.java`:

- `nativeLoadModel(String absoluteModelPath)` loads a local model and reports success as a boolean.
- `nativeGenerate(String prompt, int maxTokens)` generates text from a prompt.
- `nativeFree()` releases the native model/context resources.

Call these methods only after packaging and loading the native libraries in an Android application. Ensure `nativeFree()` is called when the model is no longer needed.

## License

This project is licensed under the [MIT License](LICENSE).
