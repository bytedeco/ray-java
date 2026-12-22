# Design notes

Ray upstream contains no `.cu`/`.cuh` CUDA kernels; GPU capability is represented as resource metadata (`num_gpus`, `kGPU_ResourceLabel`) plus external libraries (NCCL, PyTorch). The JavaCPP translation therefore uses a C ABI shim (`src/main/resources/org/bytedeco/ray/include/ray.h`, `src/main/cpp/ray_compat.cpp`) to expose the C++ public API surface without depending on Spark or CUDA kernels.

The two-tier native model is:

1. `libjniray.so`: the C++ runtime shim exporting 34 `ray_*` functions.
2. `libjniray_jni.so`: the JavaCPP-generated JNI bridge compiled against `libjniray.so`.

`@Platform(value = "linux", include = "ray.h", link = "jniray", library = "jniray_jni")` preloads `libjniray.so` and loads `libjniray_jni.so` via `org.bytedeco.javacpp.Loader`.

Java `FunctionPointer` callbacks (`RayTaskFn`, `RayTrainFn`, `RayInferFn`) are strongly retained by their Java wrapper instances (`TorchTrainer`, `Deployment`, `Dataset`) for the lifetime of native handles.
