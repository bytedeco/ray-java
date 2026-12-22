package org.bytedeco.ray.schedule;

import org.bytedeco.ray.core.Ray;
import org.bytedeco.ray.core.RayStatus;
import org.bytedeco.ray.global.RayPlacementGroup;
import org.bytedeco.ray.global.RayString;
import org.bytedeco.ray.global.ray;
import org.bytedeco.javacpp.BytePointer;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

/** Java mirror of {@code ray.util.placement_group}. */
public final class PlacementGroup implements AutoCloseable {
    public enum Strategy {
        DEFAULT(ray.RaySchedulingStrategy_DEFAULT),
        PACK(ray.RaySchedulingStrategy_PACK),
        SPREAD(ray.RaySchedulingStrategy_SPREAD),
        STRICT_PACK(ray.RaySchedulingStrategy_STRICT_PACK),
        STRICT_SPREAD(ray.RaySchedulingStrategy_STRICT_SPREAD);

        private final int nativeValue;

        Strategy(int nativeValue) { this.nativeValue = nativeValue; }

        public int nativeValue() { return nativeValue; }
    }

    private final RayPlacementGroup handle;
    private final String name;
    private final String bundlesJson;
    private final Strategy strategy;

    private PlacementGroup(RayPlacementGroup handle, String name, String bundlesJson, Strategy strategy) {
        this.handle = handle;
        this.name = name;
        this.bundlesJson = bundlesJson;
        this.strategy = strategy;
    }

    public static PlacementGroup create(String name, List<Map<String, Number>> bundles) {
        return create(name, bundles, Strategy.PACK);
    }

    public static PlacementGroup create(String name, List<Map<String, Number>> bundles, Strategy strategy) {
        return create(name, toJson(bundles), strategy);
    }

    public static PlacementGroup create(String name, String bundlesJson, Strategy strategy) {
        if (name == null || bundlesJson == null || strategy == null) {
            throw new IllegalArgumentException("name, bundlesJson and strategy must be non-null");
        }
        RayString error = new RayString();
        BytePointer namePtr = new BytePointer(name, StandardCharsets.UTF_8);
        BytePointer bundlesPtr = new BytePointer(bundlesJson, StandardCharsets.UTF_8);
        RayPlacementGroup group = new RayPlacementGroup();
        try {
            int code = ray.ray_placement_group_create(namePtr, bundlesPtr, strategy.nativeValue(), group, error);
            if (code != ray.RayStatusCode_OK) {
                throw new IllegalStateException(RayStatus.from(code, error.data()).toString());
            }
            return new PlacementGroup(group, name, bundlesJson, strategy);
        } finally {
            Ray.closeQuietly(error);
            Ray.closeQuietly(namePtr);
            Ray.closeQuietly(bundlesPtr);
        }
    }

    public boolean isReady(long timeoutMs) {
        return handle != null && !handle.isNull() && ray.ray_placement_group_ready(handle, timeoutMs) != 0;
    }

    public boolean isReady() { return isReady(0); }

    public String name() { return name; }
    public String bundlesJson() { return bundlesJson; }
    public Strategy strategy() { return strategy; }
    public RayPlacementGroup handle() { return handle; }

    public RayStatus release() {
        if (handle == null || handle.isNull()) return RayStatus.ok();
        RayString error = new RayString();
        try { return RayStatus.from(ray.ray_placement_group_release(handle, error), error.data()); }
        finally { Ray.closeQuietly(error); }
    }

    @Override public void close() { release(); }

    private static String toJson(List<Map<String, Number>> bundles) {
        if (bundles == null || bundles.isEmpty()) return "[]";
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < bundles.size(); i++) {
            if (i > 0) json.append(',');
            json.append('{');
            Map<String, Number> bundle = bundles.get(i);
            boolean first = true;
            if (bundle != null) {
                for (Map.Entry<String, Number> entry : bundle.entrySet()) {
                    if (!first) json.append(',');
                    first = false;
                    json.append('"').append(entry.getKey()).append("\":").append(entry.getValue());
                }
            }
            json.append('}');
        }
        return json.append(']').toString();
    }
}
