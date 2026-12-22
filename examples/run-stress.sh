#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mvn -o install
mvn -o test-compile
mvn -o dependency:build-classpath -Dmdep.outputFile=/tmp/ray_example_cp.txt -q
java --enable-native-access=ALL-UNNAMED -Djava.library.path="$ROOT/target/native" \
  -cp "$ROOT/target/classes:$ROOT/target/test-classes:$(cat /tmp/ray_example_cp.txt)" \
  org.bytedeco.ray.RayLifecycleStressExample "$@"
