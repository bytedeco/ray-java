# Ray JavaCPP Preset

JavaCPP translation of the Ray C++ API (`cpp/include/ray/api`) behind a portable C ABI shim, targeting Linux inference and distributed execution without Spark dependencies.

## Maven coordinates

Release version: `2.53.0-1.5.14` (JavaCPP `1.5.14`, Ray `2.53.0`).

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>ray</artifactId>
  <version>2.53.0-1.5.14</version>
</dependency>
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>ray</artifactId>
  <version>2.53.0-1.5.14</version>
  <classifier>linux-x86_64</classifier>
</dependency>
```

Two artifacts are produced: the Java glue JAR (`ray-2.53.0-1.5.14.jar`) and the native classifier JAR (`ray-2.53.0-1.5.14-linux-x86_64.jar`), containing `libjniray.so` and `libjniray_jni.so` under `org/bytedeco/ray/linux-x86_64/`.

## Layout (identical before and after build)

- `pom.xml` — Maven build: native shim, JavaCPP parse, JNI bridge, two JARs.
- `scripts/build_native.sh` — compiles `src/main/cpp/ray_compat.cpp` into `libjniray.so`.
- `src/main/cpp/ray_compat.cpp` — thread-safe C ABI runtime (cluster, tasks, actors, placement groups, datasets, multi-rank training, serving).
- `src/main/resources/org/bytedeco/ray/include/ray.h` — C ABI header parsed by JavaCPP.
- `src/main/java/org/bytedeco/ray/presets/ray.java` — JavaCPP `@Properties` preset.
- `src/gen/java/org/bytedeco/ray/global/` — committed JavaCPP-generated bindings (`ray`, `RayString`, `RayRuntime`, `RayObjectRef`, `RayActor`, `RayPlacementGroup`, `RayDataset`, `RayTrainer`, `RayDeployment`, `RayTaskFn`, `RayTrainFn`, `RayInferFn`).
- `src/main/java/org/bytedeco/ray/` — high-level Java API: `core`, `api`, `data`, `schedule`, `train`, `serve`, `raydp`.
- `examples/org/bytedeco/ray/RayLifecycleStressExample.java` — full lifecycle + 4-rank distributed training + 500-request parallel inference stress suite.
- `examples/org/bytedeco/ray/Qwen35RayStress.java` — Qwen3.5 model-path driven Ray task, 4-rank training, and parallel serving stress harness.
- `examples/run-stress.sh` — one-command `mvn install` + stress suite runner.

## API surface

| Module | Class | Purpose |
|---|---|---|
| `core` | `Ray`, `RayStatus` | `init`, `shutdown`, `version`, `clusterResources`, `nodeCount` |
| `api` | `RayRemote`, `ObjectRef`, `Actor` | remote tasks, `get`/`wait`, actors |
| `data` | `Dataset` | `fromItems`, `fromJson`, `map`, `count` |
| `schedule` | `PlacementGroup` | bundle scheduling and readiness |
| `train` | `TorchTrainer` | multi-worker rank training loops |
| `serve` | `Deployment` | parallel inference serving with QPS |
| `raydp` | `RayContext` | Spark-free `initRayOnSpark` / `toDataset` / `torchTrainer` facade |

All 34 `ray_*` C ABI functions are bound in `org.bytedeco.ray.global.ray`.

## Build and test

```bash
mvn -o install
```

Compiles the native shim, regenerates/checks `src/gen/java`, builds `libjniray_jni.so`, packages both JARs, and installs to `~/.m2/repository/org/bytedeco/ray/2.53.0-1.5.14/`.

Run the stress example (including distributed training and 500-request serving):

```bash
mvn -o test-compile
java --enable-native-access=ALL-UNNAMED -Djava.library.path=target/native \
  -cp "target/classes:target/test-classes:$(cat /tmp/ray_cp.txt)" \
  org.bytedeco.ray.RayLifecycleStressExample
```
