package org.bytedeco.ray;

import org.bytedeco.ray.api.Actor;
import org.bytedeco.ray.api.ObjectRef;
import org.bytedeco.ray.api.RayRemote;
import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.data.Dataset;
import org.bytedeco.ray.raydp.RayContext;
import org.bytedeco.ray.schedule.PlacementGroup;
import org.bytedeco.ray.serve.Deployment;
import org.bytedeco.ray.train.TorchTrainer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

public class RayLifecycleStressExample {
    private static int checks;
    public static void main(String[] args) throws Exception {
        setUp();
        try {
            nativeVersionLoads();
            runtimeLifecycleAndResources();
            remoteTaskAndObjectRef();
            actorCallReturnsResult();
            placementGroupAndDataset();
            distributedTrainingStress();
            inferenceStress();
            raydpStyleContext();
            System.out.println("Ray stress example: ALL CHECKS PASSED (" + checks + " checks)");
        } finally {
            tearDown();
        }
    }

    private static void check(boolean condition) { checks++; if (!condition) throw new AssertionError("check failed at #" + checks); }
    private static void checkFalse(boolean condition) { check(!condition); }
    private static void checkNotNull(Object value) { check(value != null); }
    private static void checkEquals(Object expected, Object actual) { check(expected == null ? actual == null : expected.equals(actual)); }
    private static void checkArrayEquals(byte[] expected, byte[] actual) { check(java.util.Arrays.equals(expected, actual)); }
    public static void setUp() {
        if (!Ray.isInitialized()) check(Ray.init().isOk());
    }

    public static void tearDown() {
        if (Ray.isInitialized()) Ray.shutdown();
    }

    public static void nativeVersionLoads() {
        checkNotNull(Ray.version());
        check(Ray.version().contains("ray-javacpp"));
    }

    public static void runtimeLifecycleAndResources() {
        check(Ray.isInitialized());
        int[] cpus = new int[1], gpus = new int[1], nodes = new int[1];
        check(Ray.clusterResources(cpus, gpus, nodes).isOk());
        check(cpus[0] >= 0);
        check(nodes[0] >= 1);
    }

    public static void remoteTaskAndObjectRef() {
        ObjectRef<String> ref = RayRemote.remote("echo", "hello",
                bytes -> new String(bytes, StandardCharsets.UTF_8).toUpperCase().getBytes(StandardCharsets.UTF_8),
                bytes -> new String(bytes, StandardCharsets.UTF_8));
        checkEquals("HELLO", ref.get());
        check(ref.id().startsWith("obj_"));
        List<ObjectRef<String>> ready = ObjectRef.wait(Collections.singletonList(ref), 1, 1000);
        checkEquals(1, ready.size());
    }

    public static void actorCallReturnsResult() {
        Actor actor = Actor.create("counter");
        ObjectRef<byte[]> ref = actor.call("increment", "1",
                bytes -> new String(bytes, StandardCharsets.UTF_8).getBytes(StandardCharsets.UTF_8));
        checkArrayEquals("1".getBytes(StandardCharsets.UTF_8), ref.get());
    }

    public static void placementGroupAndDataset() {
        Map<String, Number> bundle = new LinkedHashMap<>();
        bundle.put("CPU", 1);
        try (PlacementGroup pg = PlacementGroup.create("pg-test", Collections.singletonList(bundle))) {
            check(pg.isReady(1000));
        }
        try (Dataset dataset = Dataset.fromItems(Arrays.asList("1", "2", "3"))) {
            checkEquals(3L, dataset.count());
            try (Dataset mapped = dataset.map(value -> value + value)) {
                checkEquals(3L, mapped.count());
            }
        }
    }

    public static void distributedTrainingStress() {
        try (TorchTrainer trainer = TorchTrainer.create("torch", (rank, worldSize, config) ->
                "rank=" + rank + ",world=" + worldSize + "," + config, 4)) {
            TorchTrainer.TrainResult result = trainer.run("lr=0.01");
            checkEquals(4, result.worldSize());
            checkEquals(4, result.metrics().size());
            check(result.metrics().get(0).contains("world=4"));
        }
    }

    public static void inferenceStress() throws Exception {
        try (Deployment deployment = Deployment.deploy("serving",
                payload -> "out:" + payload, 4, 1)) {
            int requests = 500;
            ExecutorService pool = Executors.newFixedThreadPool(16);
            CountDownLatch done = new CountDownLatch(requests);
            AtomicInteger failures = new AtomicInteger();
            List<Future<?>> futures = new ArrayList<>();
            for (int i = 0; i < requests; i++) {
                final int n = i;
                futures.add(pool.submit(() -> {
                    try {
                        checkEquals("out:req-" + n, deployment.infer("req-" + n));
                    } catch (Throwable t) {
                        failures.incrementAndGet();
                    } finally {
                        done.countDown();
                    }
                }));
            }
            check(done.await(30, TimeUnit.SECONDS));
            for (Future<?> future : futures) future.get();
            pool.shutdownNow();
            checkEquals(0, failures.get());
            check(deployment.qps() > 0);
        }
    }

    public static void raydpStyleContext() {
        try (RayContext context = RayContext.initRayOnSpark("stress-app", 2, 1, 0)) {
            checkEquals(2, context.numExecutors());
            check(context.placementGroup().isReady(1000));
            checkEquals(2L, context.toDataset(Arrays.asList("a", "b")).count());
        }
        checkFalse(Ray.isInitialized());
    }
}
