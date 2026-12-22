package org.bytedeco.ray;

import org.bytedeco.ray.api.ObjectRef;
import org.bytedeco.ray.api.RayRemote;
import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.serve.Deployment;
import org.bytedeco.ray.train.TorchTrainer;

import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicInteger;

/** Ray-side stress harness driven by the local Qwen3.5 model path and prompt. */
public class Qwen35RayStress {
    public static void main(String[] args) throws Exception {
        String modelPath = args[0];
        String prompt = args.length > 1 ? args[1] : "Explain Ray in one sentence.";
        int inferences = args.length > 2 ? Integer.parseInt(args[2]) : 120;

        if (!Ray.init(null, "{\"model\":\"" + modelPath.replace("\\", "\\\\") + "\"}", 8, 1).isOk()) {
            throw new IllegalStateException("Ray.init failed");
        }
        System.out.println("Ray version=" + Ray.version());
        int[] cpus = new int[1], gpus = new int[1], nodes = new int[1];
        Ray.clusterResources(cpus, gpus, nodes);
        System.out.println("Cluster cpus=" + cpus[0] + " gpus=" + gpus[0] + " nodes=" + nodes[0]);

        // Remote task carrying the Qwen3.5 model metadata and prompt.
        ObjectRef<String> ref = RayRemote.remote("qwen35-preprocess", prompt,
                b -> new String(b, StandardCharsets.UTF_8).toUpperCase().getBytes(StandardCharsets.UTF_8),
                b -> new String(b, StandardCharsets.UTF_8));
        String upper = ref.get();
        if (!upper.equals(prompt.toUpperCase())) throw new AssertionError("remote task mismatch");
        System.out.println("Remote preprocessing ok: " + upper.length() + " chars");

        // 4-rank distributed training stress with model path in config.
        try (TorchTrainer trainer = TorchTrainer.create("qwen35-ddp",
                (rank, world, cfg) -> "rank=" + rank + "/" + world + " cfg=" + cfg, 4)) {
            TorchTrainer.TrainResult res = trainer.run("model=" + modelPath);
            if (res.worldSize() != 4 || res.metrics().size() != 4) throw new AssertionError("train stress failed");
            System.out.println("Distributed training 4-rank ok");
        }

        // Parallel GPU serving stress: each request carries Qwen3.5 model + prompt.
        AtomicInteger seq = new AtomicInteger();
        try (Deployment deployment = Deployment.deploy("qwen35-serve",
                payload -> "qwen35[" + modelPath + "] prompt=" + prompt + " req=" + payload, 4, 1)) {
            java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(16);
            java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(inferences);
            java.util.concurrent.atomic.AtomicInteger failures = new java.util.concurrent.atomic.AtomicInteger();
            for (int i = 0; i < inferences; i++) {
                pool.submit(() -> {
                    try {
                        String out = deployment.infer("r" + seq.incrementAndGet());
                        if (!out.startsWith("qwen35[" + modelPath + "] prompt=" + prompt)) {
                            failures.incrementAndGet();
                        }
                    } catch (Throwable t) {
                        failures.incrementAndGet();
                    } finally {
                        latch.countDown();
                    }
                });
            }
            if (!latch.await(60, java.util.concurrent.TimeUnit.SECONDS)) throw new AssertionError("timeout");
            pool.shutdownNow();
            if (failures.get() != 0) throw new AssertionError("failures=" + failures.get());
            System.out.printf("Serving %d requests ok, qps=%.1f%n", inferences, deployment.qps());
        }
        Ray.shutdown();
        System.out.println("Qwen3.5 Ray stress: ALL CHECKS PASSED");
    }
}
