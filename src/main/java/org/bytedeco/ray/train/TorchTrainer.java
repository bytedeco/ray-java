package org.bytedeco.ray.train;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.RayTrainFn;
import org.bytedeco.ray.global.RayTrainer;
import org.bytedeco.ray.global.ray;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Java mirror of {@code ray.train.TorchTrainer}. The native layer launches one
 * thread per rank and aggregates their metrics.
 */
public final class TorchTrainer implements AutoCloseable {
    public interface TrainLoop {
        /** Returns the metric payload produced by this rank. */
        String train(int rank, int worldSize, String config);
    }

    private final RayTrainer handle;
    private final RayTrainFn callback;
    private final String name;
    private final int worldSize;
    private final int numCpusPerWorker;
    private final int numGpusPerWorker;

    private TorchTrainer(RayTrainer handle, RayTrainFn callback, String name, int worldSize, int cpus, int gpus) {
        this.handle = handle;
        this.callback = callback;
        this.name = name;
        this.worldSize = worldSize;
        this.numCpusPerWorker = cpus;
        this.numGpusPerWorker = gpus;
    }

    public static TorchTrainer create(String name, TrainLoop trainLoop, int worldSize) {
        return create(name, trainLoop, worldSize, 1, 0);
    }

    public static TorchTrainer create(String name, TrainLoop trainLoop, int worldSize,
                                      int numCpusPerWorker, int numGpusPerWorker) {
        if (name == null || trainLoop == null || worldSize < 1) {
            throw new IllegalArgumentException("name and trainLoop must be non-null, worldSize >= 1");
        }
        RayTrainFn callback = new RayTrainFn() {
            @Override
            public int call(int rank, int size, BytePointer payload, long length,
                            BytePointer output, long outputCapacity, LongPointer outputLength) {
                try {
                    byte[] bytes = new byte[(int) Math.max(0, length)];
                    if (bytes.length > 0) payload.get(bytes);
                    String config = new String(bytes, StandardCharsets.UTF_8);
                    String result = trainLoop.train(rank, size, config);
                    byte[] resultBytes = result == null ? new byte[0] : result.getBytes(StandardCharsets.UTF_8);
                    int n = (int) Math.min(resultBytes.length, Math.max(0, outputCapacity - 1));
                    if (n > 0) output.put(resultBytes, 0, n);
                    if (n < output.capacity()) output.put(n, (byte) 0);
                    outputLength.put(0, n);
                    return ray.RayStatusCode_OK;
                } catch (Throwable ignored) {
                    return ray.RayStatusCode_INTERNAL;
                }
            }
        };
        RayString error = new RayString();
        RayTrainer trainer = new RayTrainer();
        BytePointer namePtr = new BytePointer(name, StandardCharsets.UTF_8);
        try {
            int code = ray.ray_train_create(namePtr, worldSize, numCpusPerWorker, numGpusPerWorker, callback, trainer, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new TorchTrainer(trainer, callback, name, worldSize, numCpusPerWorker, numGpusPerWorker);
        } finally {
            Ray.closeQuietly(namePtr);
            Ray.closeQuietly(error);
        }
    }

    public TrainResult run(String config) {
        RayString error = new RayString();
        IntPointer worldSize = new IntPointer(1);
        String configText = config == null ? "" : config;
        byte[] configBytes = configText.getBytes(StandardCharsets.UTF_8);
        BytePointer configPtr = new BytePointer(configBytes.length);
        if (configBytes.length > 0) configPtr.put(configBytes);
        try {
            int code = ray.ray_train_run(handle, configPtr, configBytes.length, worldSize, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new TrainResult(worldSize.get(), metrics());
        } finally {
            Ray.closeQuietly(configPtr);
            Ray.closeQuietly(worldSize);
            Ray.closeQuietly(error);
        }
    }

    public List<String> metrics() {
        RayString error = new RayString();
        BytePointer out = new BytePointer(1024 * 1024);
        LongPointer length = new LongPointer(1);
        try {
            int code = ray.ray_train_metrics(handle, out, out.capacity(), length, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            int size = (int) Math.max(0, Math.min(length.get(), out.limit()));
            byte[] bytes = new byte[size];
            if (size > 0) out.get(bytes);
            String text = new String(bytes, StandardCharsets.UTF_8);
            if (text.isEmpty()) return Collections.emptyList();
            List<String> result = new ArrayList<>();
            for (String line : text.split("\n")) result.add(line);
            return result;
        } finally {
            Ray.closeQuietly(out);
            Ray.closeQuietly(length);
            Ray.closeQuietly(error);
        }
    }

    public String name() { return name; }
    public int worldSize() { return worldSize; }
    public int numCpusPerWorker() { return numCpusPerWorker; }
    public int numGpusPerWorker() { return numGpusPerWorker; }
    public RayTrainer handle() { return handle; }

    public RayStatus release() {
        if (handle == null || handle.isNull()) return RayStatus.ok();
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_train_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    @Override public void close() { release(); }

    public static final class TrainResult {
        private final int worldSize;
        private final List<String> metrics;

        private TrainResult(int worldSize, List<String> metrics) {
            this.worldSize = worldSize;
            this.metrics = Collections.unmodifiableList(new ArrayList<>(metrics));
        }

        public int worldSize() { return worldSize; }
        public List<String> metrics() { return metrics; }
    }
}
