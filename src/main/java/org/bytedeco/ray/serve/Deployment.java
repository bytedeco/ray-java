package org.bytedeco.ray.serve;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.RayDeployment;
import org.bytedeco.ray.global.RayInferFn;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.ray;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.LongPointer;

import java.nio.charset.StandardCharsets;

/** Java mirror of {@code ray.serve.deployment}. */
public final class Deployment implements AutoCloseable {
    public interface InferenceFn {
        String infer(String payload);
    }

    private final RayDeployment handle;
    private final RayInferFn callback;
    private final String name;
    private final int replicas;

    private Deployment(RayDeployment handle, RayInferFn callback, String name, int replicas) {
        this.handle = handle;
        this.callback = callback;
        this.name = name;
        this.replicas = replicas;
    }

    public static Deployment deploy(String name, InferenceFn fn) {
        return deploy(name, fn, 1, 1);
    }

    public static Deployment deploy(String name, InferenceFn fn, int numReplicas, int numCpusPerReplica) {
        if (name == null || fn == null || numReplicas < 1) {
            throw new IllegalArgumentException("name and fn must be non-null, numReplicas >= 1");
        }
        RayInferFn callback = new RayInferFn() {
            @Override
            public int call(BytePointer payload, long length, BytePointer output, long outputCapacity, LongPointer outputLength) {
                try {
                    byte[] bytes = new byte[(int) Math.max(0, length)];
                    if (bytes.length > 0) payload.get(bytes);
                    String result = fn.infer(new String(bytes, StandardCharsets.UTF_8));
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
        RayDeployment deployment = new RayDeployment();
        BytePointer namePtr = new BytePointer(name, StandardCharsets.UTF_8);
        try {
            int code = ray.ray_serve_deploy(namePtr, numReplicas, numCpusPerReplica, callback, deployment, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new Deployment(deployment, callback, name, numReplicas);
        } finally {
            Ray.closeQuietly(namePtr);
            Ray.closeQuietly(error);
        }
    }

    public String infer(String payload) {
        RayString error = new RayString();
        byte[] payloadBytes = (payload == null ? "" : payload).getBytes(StandardCharsets.UTF_8);
        BytePointer payloadPtr = new BytePointer(Math.max(1, payloadBytes.length));
        if (payloadBytes.length > 0) payloadPtr.put(payloadBytes);
        BytePointer out = new BytePointer(1024 * 1024);
        LongPointer length = new LongPointer(1);
        try {
            int code = ray.ray_serve_inference(handle, payloadPtr, payloadBytes.length, out, out.capacity(), length, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            int size = (int) Math.max(0, Math.min(length.get(), out.limit()));
            byte[] bytes = new byte[size];
            if (size > 0) out.get(bytes);
            return new String(bytes, StandardCharsets.UTF_8);
        } finally {
            Ray.closeQuietly(payloadPtr);
            Ray.closeQuietly(out);
            Ray.closeQuietly(length);
            Ray.closeQuietly(error);
        }
    }

    public double qps() {
        RayString error = new RayString();
        DoublePointer qps = new DoublePointer(1);
        try {
            int code = ray.ray_serve_qps(handle, qps, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return qps.get();
        } finally {
            Ray.closeQuietly(qps);
            Ray.closeQuietly(error);
        }
    }

    public String name() { return name; }
    public int replicas() { return replicas; }
    public RayDeployment handle() { return handle; }

    public RayStatus release() {
        if (handle == null || handle.isNull()) return RayStatus.ok();
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_serve_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    @Override public void close() { release(); }
}
