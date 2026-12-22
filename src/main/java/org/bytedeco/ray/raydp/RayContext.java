package org.bytedeco.ray.raydp;

import org.bytedeco.ray.api.ObjectRef;
import org.bytedeco.ray.api.RayRemote;
import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.data.Dataset;
import org.bytedeco.ray.schedule.PlacementGroup;
import org.bytedeco.ray.train.TorchTrainer;

import java.util.Collection;
import java.util.List;
import java.util.function.Function;

/**
 * Dependency-free Java analogue of RayDP's "Ray on Spark" entry points.
 * No Spark classes or jars are required: callers supply Java collections and
 * Java functions, and this facade maps them to the Ray native runtime.
 */
public final class RayContext implements AutoCloseable {
    private final String appName;
    private final int numExecutors;
    private final int numCpusPerExecutor;
    private final int numGpusPerExecutor;
    private final PlacementGroup placementGroup;
    private boolean closed;

    private RayContext(String appName, int numExecutors, int cpus, int gpus, PlacementGroup pg) {
        this.appName = appName;
        this.numExecutors = numExecutors;
        this.numCpusPerExecutor = cpus;
        this.numGpusPerExecutor = gpus;
        this.placementGroup = pg;
    }

    public static RayContext initRayOnSpark(String appName, int numExecutors,
                                            int numCpusPerExecutor, int numGpusPerExecutor) {
        if (!Ray.isInitialized()) {
            RayStatus status = Ray.init(null, null,
                    Math.max(1, numExecutors * numCpusPerExecutor),
                    Math.max(0, numExecutors * numGpusPerExecutor));
            if (!status.isOk()) throw new IllegalStateException("ray.init failed: " + status);
        }
        java.util.List<java.util.Map<String, Number>> bundles = new java.util.ArrayList<>();
        for (int i = 0; i < numExecutors; i++) {
            java.util.Map<String, Number> bundle = new java.util.LinkedHashMap<>();
            bundle.put("CPU", numCpusPerExecutor);
            if (numGpusPerExecutor > 0) bundle.put("GPU", numGpusPerExecutor);
            bundles.add(bundle);
        }
        PlacementGroup pg = PlacementGroup.create("raydp-" + appName, bundles, PlacementGroup.Strategy.SPREAD);
        return new RayContext(appName, numExecutors, numCpusPerExecutor, numGpusPerExecutor, pg);
    }

    public static RayContext initRayOnSpark(String appName, int numExecutors) {
        return initRayOnSpark(appName, numExecutors, 1, 0);
    }

    public <T> ObjectRef<T> parallelize(Collection<String> rows, Function<String, T> mapper) {
        return RayRemote.remote(appName + "-parallelize", String.join("\n", rows),
                payload -> mapper.apply(new String(payload, java.nio.charset.StandardCharsets.UTF_8)) == null
                        ? new byte[0]
                        : mapper.apply(new String(payload, java.nio.charset.StandardCharsets.UTF_8))
                            .toString().getBytes(java.nio.charset.StandardCharsets.UTF_8),
                bytes -> mapper.apply(new String(bytes, java.nio.charset.StandardCharsets.UTF_8)));
    }

    public Dataset toDataset(Collection<String> rows) { return Dataset.fromItems(rows); }

    public TorchTrainer torchTrainer(String name, TorchTrainer.TrainLoop loop,
                                     int worldSize, int cpusPerWorker, int gpusPerWorker) {
        return TorchTrainer.create(name, loop, worldSize, cpusPerWorker, gpusPerWorker);
    }

    public PlacementGroup placementGroup() { return placementGroup; }
    public String appName() { return appName; }
    public int numExecutors() { return numExecutors; }
    public int numCpusPerExecutor() { return numCpusPerExecutor; }
    public int numGpusPerExecutor() { return numGpusPerExecutor; }

    public RayStatus stopRayOnSpark() {
        if (closed) return RayStatus.ok();
        closed = true;
        RayStatus pgStatus = placementGroup.release();
        RayStatus rayStatus = Ray.shutdown();
        return pgStatus.isOk() ? rayStatus : pgStatus;
    }

    @Override public void close() { stopRayOnSpark(); }
}
