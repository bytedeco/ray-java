package org.bytedeco.ray.core;

import org.bytedeco.ray.global.ray;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;

public final class Ray {
    static { Loader.load(org.bytedeco.ray.presets.ray.class); }

    private Ray() {}

    public static String version() { return ray.ray_version().getString(); }

    public static RayStatus init() { return init(null, null, Math.max(1, Runtime.getRuntime().availableProcessors()), 0); }
    public static RayStatus init(String address) { return init(address, null, Math.max(1, Runtime.getRuntime().availableProcessors()), 0); }

    public static RayStatus init(String address, String runtimeEnvJson, int numCpus, int numGpus) {
        RayString error = new RayString();
        BytePointer addressPtr = address == null ? null : new BytePointer(address, java.nio.charset.StandardCharsets.UTF_8);
        BytePointer envPtr = runtimeEnvJson == null ? null : new BytePointer(runtimeEnvJson, java.nio.charset.StandardCharsets.UTF_8);
        try {
            return RayStatus.from(ray.ray_init(addressPtr, envPtr, numCpus, numGpus, error), error.data());
        } finally {
            closeQuietly(addressPtr);
            closeQuietly(envPtr);
            closeQuietly(error);
        }
    }

    public static boolean isInitialized() { return ray.ray_is_initialized() != 0; }

    public static RayStatus shutdown() {
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_shutdown(error), error.data()); }
        finally { closeQuietly(error); }
    }

    public static RayStatus clusterResources(int[] numCpus, int[] numGpus, int[] numNodes) {
        RayString error = new RayString();
        try {
            org.bytedeco.javacpp.IntPointer cpus = new org.bytedeco.javacpp.IntPointer(numCpus);
            org.bytedeco.javacpp.IntPointer gpus = new org.bytedeco.javacpp.IntPointer(numGpus);
            org.bytedeco.javacpp.IntPointer nodes = new org.bytedeco.javacpp.IntPointer(numNodes);
            int code = ray.ray_cluster_resources(cpus, gpus, nodes, error);
            if (numCpus != null && numCpus.length > 0) numCpus[0] = cpus.get(0);
            if (numGpus != null && numGpus.length > 0) numGpus[0] = gpus.get(0);
            if (numNodes != null && numNodes.length > 0) numNodes[0] = nodes.get(0);
            return RayStatus.from(code, error.data());
        } finally { closeQuietly(error); }
    }

    public static int nodeCount() { return ray.ray_node_count(); }

    public static void closeQuietly(Pointer pointer) {
        if (pointer == null || pointer.isNull()) return;
        try { pointer.close(); } catch (Throwable ignored) { }
    }
}
