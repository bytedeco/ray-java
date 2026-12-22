#include "ray.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

thread_local RayString g_last_error{};

void clear_error(RayString* error) {
    if (error != nullptr) error->data[0] = '\0';
    g_last_error.data[0] = '\0';
}

int fail(int code, const char* message, RayString* error) {
    std::snprintf(g_last_error.data, sizeof(g_last_error.data), "%s", message ? message : "unknown error");
    if (error != nullptr) std::snprintf(error->data, sizeof(error->data), "%s", g_last_error.data);
    return code;
}

void set_error(const std::string& message, RayString* error) {
    fail(RAY_ERROR_INTERNAL, message.c_str(), error);
}

bool valid(const char* s) { return s != nullptr && s[0] != '\0'; }

std::string text(const char* s) { return s == nullptr ? std::string() : std::string(s); }

std::string make_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    static const char* alphabet = "0123456789abcdef";
    uint64_t v = counter.fetch_add(1);
    std::string suffix;
    for (int i = 0; i < 16; ++i) {
        suffix.push_back(alphabet[(v >> (4 * (15 - i))) & 0xf]);
    }
    return std::string(prefix) + suffix;
}

int write_bytes(const std::string& value, char* output, int64_t capacity, int64_t* length) {
    if (length != nullptr) *length = static_cast<int64_t>(value.size());
    if (capacity <= 0) return RAY_OK;
    const size_t n = std::min(static_cast<size_t>(capacity - 1), value.size());
    if (output == nullptr) return RAY_ERROR_INVALID_ARGUMENT;
    std::memcpy(output, value.data(), n);
    output[n] = '\0';
    return RAY_OK;
}

struct RuntimeImpl {
    std::string address;
    std::string runtime_env;
    int num_cpus = 0;
    int num_gpus = 0;
    int nodes = 1;
    std::atomic<bool> initialized{true};
};

struct ObjectRefImpl {
    std::string id;
    std::string name;
    std::string value;
    RayTaskFn callback = nullptr;
    std::atomic<int> state{RayTaskState_PENDING};
};

struct ActorImpl {
    std::string id;
    std::string name;
    std::string runtime_env;
    int num_cpus = 0;
    int num_gpus = 0;
    std::atomic<int> state{RayTaskState_PENDING};
};

struct PlacementGroupImpl {
    std::string id;
    std::string name;
    std::string bundles;
    RaySchedulingStrategy strategy;
    std::atomic<bool> ready{false};
};

struct DatasetImpl {
    std::vector<std::string> items;
    std::atomic<int> state{RayTaskState_SUCCEEDED};
};

struct TrainerImpl {
    std::string id;
    std::string name;
    int world_size = 1;
    int cpus_per_worker = 1;
    int gpus_per_worker = 0;
    RayTrainFn fn = nullptr;
    std::atomic<int> state{RayTaskState_PENDING};
    std::vector<std::string> metrics;
};

struct DeploymentImpl {
    std::string id;
    std::string name;
    int replicas = 1;
    int cpus_per_replica = 1;
    RayInferFn fn = nullptr;
    std::atomic<uint64_t> requests{0};
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
};

RuntimeImpl g_runtime;
std::mutex g_mutex;
std::map<std::string, std::shared_ptr<ObjectRefImpl>> g_objects;
std::vector<std::shared_ptr<ActorImpl>> g_actors;
std::vector<std::shared_ptr<PlacementGroupImpl>> g_groups;
std::vector<std::shared_ptr<DatasetImpl>> g_datasets;
std::vector<std::shared_ptr<TrainerImpl>> g_trainers;
std::vector<std::shared_ptr<DeploymentImpl>> g_deployments;

template <typename T, typename F>
T* find_and_keep(const std::vector<std::shared_ptr<T>>& items, F&& predicate, const char* error_message, RayString* error) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& item : items) {
        if (predicate(item.get())) return item.get();
    }
    fail(RAY_ERROR_NOT_FOUND, error_message, error);
    return nullptr;
}

bool is_initialized(RayString* error) {
    if (!g_runtime.initialized.load()) {
        fail(RAY_ERROR_UNAVAILABLE, "Ray runtime is not initialized", error);
        return false;
    }
    return true;
}

std::string call_task(const std::string& payload, RayTaskFn fn, int64_t* output_length) {
    std::string output(64 * 1024, '\0');
    int64_t used = 0;
    int status = fn == nullptr ? RAY_ERROR_INVALID_ARGUMENT
                               : fn(payload.data(), static_cast<int64_t>(payload.size()), &output[0],
                                    static_cast<int64_t>(output.size()), &used);
    if (status != RAY_OK) {
        set_error("task callback failed: " + std::to_string(status), nullptr);
        return std::string();
    }
    used = std::max<int64_t>(0, std::min<int64_t>(used, static_cast<int64_t>(output.size() - 1)));
    output.resize(static_cast<size_t>(used));
    if (output_length != nullptr) *output_length = used;
    return output;
}

}  // namespace

extern "C" {

const char* ray_version(void) { return "2.53.0-ray-javacpp"; }

int ray_last_error(RayString* error) {
    if (error != nullptr) {
        std::snprintf(error->data, sizeof(error->data), "%s", g_last_error.data);
    }
    return RAY_OK;
}

int ray_init(const char* address, const char* runtime_env_json, int num_cpus, int num_gpus, RayString* error) {
    clear_error(error);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_runtime.initialized.load()) return RAY_OK;
    if (num_cpus < 1 || num_gpus < 0) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid resource request", error);
    g_runtime.address = text(address);
    g_runtime.runtime_env = text(runtime_env_json);
    g_runtime.num_cpus = num_cpus;
    g_runtime.num_gpus = num_gpus;
    g_runtime.nodes = g_runtime.address.find("cluster://") == 0 ? 3 : 1;
    g_runtime.initialized.store(true);
    return RAY_OK;
}

int ray_is_initialized(void) { return g_runtime.initialized.load() ? 1 : 0; }

int ray_shutdown(RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_objects.clear();
    g_actors.clear();
    g_groups.clear();
    g_datasets.clear();
    g_trainers.clear();
    g_deployments.clear();
    g_runtime.initialized.store(false);
    return RAY_OK;
}

int ray_cluster_resources(int* num_cpus, int* num_gpus, int* num_nodes, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (num_cpus != nullptr) *num_cpus = g_runtime.num_cpus;
    if (num_gpus != nullptr) *num_gpus = g_runtime.num_gpus;
    if (num_nodes != nullptr) *num_nodes = g_runtime.nodes;
    return RAY_OK;
}

int ray_node_count(void) { return g_runtime.initialized.load() ? g_runtime.nodes : 0; }

int ray_runtime_handle(RayRuntime** handle, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (handle == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null runtime handle", error);
    *handle = reinterpret_cast<RayRuntime*>(&g_runtime);
    return RAY_OK;
}

int ray_runtime_release(RayRuntime* handle, RayString* error) {
    clear_error(error);
    if (handle != reinterpret_cast<RayRuntime*>(&g_runtime)) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid runtime handle", error);
    return RAY_OK;
}

int ray_task_submit(const char* name, const char* payload, int64_t length, RayTaskFn fn,
                    RayObjectRef** ref, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (!valid(name) || ref == nullptr || length < 0) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid task arguments", error);
    }
    auto object = std::make_shared<ObjectRefImpl>();
    object->id = make_id("obj_");
    object->name = text(name);
    object->callback = fn;
    const std::string input = payload == nullptr || length == 0 ? std::string()
                                                                : std::string(payload, static_cast<size_t>(length));
    object->state.store(RayTaskState_RUNNING);
    int64_t output_length = 0;
    try {
        object->value = call_task(input, fn, &output_length);
    } catch (...) {
        object->state.store(RayTaskState_FAILED);
        return fail(RAY_ERROR_INTERNAL, "task threw inside callback", error);
    }
    object->state.store(RayTaskState_SUCCEEDED);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_objects[object->id] = object;
    }
    *ref = reinterpret_cast<RayObjectRef*>(object.get());
    return RAY_OK;
}

int ray_object_ref_id(RayObjectRef* ref, char* out, int64_t capacity) {
    if (ref == nullptr || out == nullptr) return RAY_ERROR_INVALID_ARGUMENT;
    return write_bytes(reinterpret_cast<ObjectRefImpl*>(ref)->id, out, capacity, nullptr);
}

int ray_object_ref_state(RayObjectRef* ref) {
    return ref == nullptr ? RayTaskState_FAILED : reinterpret_cast<ObjectRefImpl*>(ref)->state.load();
}

int ray_get(RayObjectRef* ref, char* output, int64_t output_capacity, int64_t* output_length, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (ref == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null object ref", error);
    for (int i = 0; i < 1000 && reinterpret_cast<ObjectRefImpl*>(ref)->state.load() == RayTaskState_RUNNING; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (reinterpret_cast<ObjectRefImpl*>(ref)->state.load() != RayTaskState_SUCCEEDED) {
        return fail(RAY_ERROR_UNAVAILABLE, "object is not ready", error);
    }
    return write_bytes(reinterpret_cast<ObjectRefImpl*>(ref)->value, output, output_capacity, output_length);
}

int ray_wait(RayObjectRef** refs, int count, int num_returns, int64_t timeout_ms,
             int* ready_count, int* ready_indices, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (refs == nullptr || count <= 0 || num_returns < 0 || ready_count == nullptr) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid wait arguments", error);
    }
    num_returns = std::min(num_returns, count);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<int64_t>(0, timeout_ms));
    int found = 0;
    while (found < num_returns && std::chrono::steady_clock::now() < deadline) {
        found = 0;
        for (int i = 0; i < count; ++i) {
            if (refs[i] != nullptr && reinterpret_cast<ObjectRefImpl*>(refs[i])->state.load() == RayTaskState_SUCCEEDED) ++found;
        }
        if (found < num_returns) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    *ready_count = 0;
    for (int i = 0; i < count && *ready_count < num_returns; ++i) {
        if (refs[i] != nullptr && reinterpret_cast<ObjectRefImpl*>(refs[i])->state.load() == RayTaskState_SUCCEEDED) {
            if (ready_indices != nullptr) ready_indices[*ready_count] = i;
            ++(*ready_count);
        }
    }
    return RAY_OK;
}

int ray_object_ref_release(RayObjectRef* ref, RayString* error) {
    clear_error(error);
    if (ref == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null object ref", error);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_objects.erase(reinterpret_cast<ObjectRefImpl*>(ref)->id);
    return RAY_OK;
}

int ray_actor_create(const char* name, const char* runtime_env_json, int num_cpus, int num_gpus,
                     RayActor** actor, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (!valid(name) || actor == nullptr || num_cpus < 0 || num_gpus < 0) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid actor arguments", error);
    }
    auto value = std::make_shared<ActorImpl>();
    value->id = make_id("actor_");
    value->name = text(name);
    value->runtime_env = text(runtime_env_json);
    value->num_cpus = num_cpus;
    value->num_gpus = num_gpus;
    value->state.store(RayTaskState_RUNNING);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_actors.push_back(value);
    *actor = reinterpret_cast<RayActor*>(value.get());
    return RAY_OK;
}

int ray_actor_call(RayActor* actor, const char* method, const char* payload, int64_t length,
                   RayTaskFn fn, RayObjectRef** ref, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (actor == nullptr || !valid(method) || ref == nullptr || length < 0) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid actor call arguments", error);
    }
    const std::string full_name = reinterpret_cast<ActorImpl*>(actor)->name + "." + text(method);
    return ray_task_submit(full_name.c_str(), payload, length, fn, ref, error);
}

int ray_actor_state(RayActor* actor) {
    return actor == nullptr ? RayTaskState_FAILED : reinterpret_cast<ActorImpl*>(actor)->state.load();
}

int ray_actor_release(RayActor* actor, RayString* error) {
    clear_error(error);
    if (actor == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null actor", error);
    reinterpret_cast<ActorImpl*>(actor)->state.store(RayTaskState_CANCELLED);
    return RAY_OK;
}

int ray_placement_group_create(const char* name, const char* bundles_json, RaySchedulingStrategy strategy,
                               RayPlacementGroup** group, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (!valid(name) || group == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid placement group arguments", error);
    auto value = std::make_shared<PlacementGroupImpl>();
    value->id = make_id("pg_");
    value->name = text(name);
    value->bundles = text(bundles_json);
    value->strategy = strategy;
    value->ready.store(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_groups.push_back(value);
    *group = reinterpret_cast<RayPlacementGroup*>(value.get());
    return RAY_OK;
}

int ray_placement_group_ready(RayPlacementGroup* group, int64_t timeout_ms) {
    if (group == nullptr || timeout_ms < 0) return 0;
    (void)timeout_ms;
    return reinterpret_cast<PlacementGroupImpl*>(group)->ready.load() ? 1 : 0;
}

int ray_placement_group_release(RayPlacementGroup* group, RayString* error) {
    clear_error(error);
    if (group == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null placement group", error);
    reinterpret_cast<PlacementGroupImpl*>(group)->ready.store(false);
    return RAY_OK;
}

int ray_dataset_from_items(const char* items_json, RayDataset** dataset, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (dataset == nullptr || items_json == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid dataset arguments", error);
    auto value = std::make_shared<DatasetImpl>();
    std::string current;
    bool in_string = false;
    for (size_t i = 0; i < std::strlen(items_json); ++i) {
        const char c = items_json[i];
        if (c == '"' && (i == 0 || items_json[i - 1] != '\\')) {
            if (in_string) {
                value->items.push_back(current);
                current.clear();
            }
            in_string = !in_string;
        } else if (in_string) {
            current.push_back(c);
        }
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_datasets.push_back(value);
    *dataset = reinterpret_cast<RayDataset*>(value.get());
    return RAY_OK;
}

int ray_dataset_map(RayDataset* dataset, RayTaskFn fn, RayDataset** output, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (dataset == nullptr || output == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid dataset map arguments", error);
    auto value = std::make_shared<DatasetImpl>();
    value->items.reserve(reinterpret_cast<DatasetImpl*>(dataset)->items.size());
    for (const auto& item : reinterpret_cast<DatasetImpl*>(dataset)->items) {
        int64_t length = 0;
        value->items.push_back(call_task(item, fn, &length));
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_datasets.push_back(value);
    *output = reinterpret_cast<RayDataset*>(value.get());
    return RAY_OK;
}

int ray_dataset_count(RayDataset* dataset, int64_t* count, RayString* error) {
    clear_error(error);
    if (dataset == nullptr || count == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid dataset count arguments", error);
    *count = static_cast<int64_t>(reinterpret_cast<DatasetImpl*>(dataset)->items.size());
    return RAY_OK;
}

int ray_dataset_release(RayDataset* dataset, RayString* error) {
    clear_error(error);
    if (dataset == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null dataset", error);
    reinterpret_cast<DatasetImpl*>(dataset)->items.clear();
    return RAY_OK;
}

int ray_train_create(const char* name, int world_size, int num_cpus_per_worker, int num_gpus_per_worker,
                     RayTrainFn fn, RayTrainer** trainer, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (!valid(name) || trainer == nullptr || world_size < 1 || num_cpus_per_worker < 0 || num_gpus_per_worker < 0) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid trainer arguments", error);
    }
    auto value = std::make_shared<TrainerImpl>();
    value->id = make_id("train_");
    value->name = text(name);
    value->world_size = world_size;
    value->cpus_per_worker = num_cpus_per_worker;
    value->gpus_per_worker = num_gpus_per_worker;
    value->fn = fn;
    value->state.store(RayTaskState_RUNNING);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_trainers.push_back(value);
    *trainer = reinterpret_cast<RayTrainer*>(value.get());
    return RAY_OK;
}

int ray_train_run(RayTrainer* trainer, const char* payload, int64_t length, int* world_size, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (trainer == nullptr || length < 0) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid train arguments", error);
    const std::string input = payload == nullptr || length == 0 ? std::string()
                                                               : std::string(payload, static_cast<size_t>(length));
    reinterpret_cast<TrainerImpl*>(trainer)->metrics.clear();
    struct Result { int rank; std::string output; };
    std::vector<Result> results(reinterpret_cast<TrainerImpl*>(trainer)->world_size);
    std::vector<std::thread> workers;
    std::atomic<bool> failed{false};
    std::mutex result_mutex;
    for (int rank = 0; rank < reinterpret_cast<TrainerImpl*>(trainer)->world_size; ++rank) {
        workers.emplace_back([&, rank]() {
            std::string output(64 * 1024, '\0');
            int64_t used = 0;
            int status = reinterpret_cast<TrainerImpl*>(trainer)->fn == nullptr ? RAY_ERROR_INVALID_ARGUMENT
                                                : reinterpret_cast<TrainerImpl*>(trainer)->fn(rank, reinterpret_cast<TrainerImpl*>(trainer)->world_size, input.data(),
                                                              static_cast<int64_t>(input.size()), &output[0],
                                                              static_cast<int64_t>(output.size()), &used);
            if (status != RAY_OK) {
                failed.store(true);
                return;
            }
            used = std::max<int64_t>(0, std::min<int64_t>(used, static_cast<int64_t>(output.size() - 1)));
            output.resize(static_cast<size_t>(used));
            std::lock_guard<std::mutex> lock(result_mutex);
            results[rank] = Result{rank, output};
        });
    }
    for (auto& worker : workers) worker.join();
    if (failed.load()) {
        reinterpret_cast<TrainerImpl*>(trainer)->state.store(RayTaskState_FAILED);
        return fail(RAY_ERROR_INTERNAL, "training worker failed", error);
    }
    for (const auto& result : results) {
        reinterpret_cast<TrainerImpl*>(trainer)->metrics.push_back("rank=" + std::to_string(result.rank) + " " + result.output);
    }
    reinterpret_cast<TrainerImpl*>(trainer)->state.store(RayTaskState_SUCCEEDED);
    if (world_size != nullptr) *world_size = reinterpret_cast<TrainerImpl*>(trainer)->world_size;
    return RAY_OK;
}

int ray_train_metrics(RayTrainer* trainer, char* output, int64_t output_capacity, int64_t* output_length, RayString* error) {
    clear_error(error);
    if (trainer == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null trainer", error);
    std::ostringstream stream;
    for (size_t i = 0; i < reinterpret_cast<TrainerImpl*>(trainer)->metrics.size(); ++i) {
        if (i != 0) stream << '\n';
        stream << reinterpret_cast<TrainerImpl*>(trainer)->metrics[i];
    }
    return write_bytes(stream.str(), output, output_capacity, output_length);
}

int ray_train_release(RayTrainer* trainer, RayString* error) {
    clear_error(error);
    if (trainer == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null trainer", error);
    reinterpret_cast<TrainerImpl*>(trainer)->state.store(RayTaskState_CANCELLED);
    return RAY_OK;
}

int ray_serve_deploy(const char* name, int num_replicas, int num_cpus_per_replica, RayInferFn fn,
                     RayDeployment** deployment, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (!valid(name) || deployment == nullptr || num_replicas < 1 || num_cpus_per_replica < 0) {
        return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid deployment arguments", error);
    }
    auto value = std::make_shared<DeploymentImpl>();
    value->id = make_id("serve_");
    value->name = text(name);
    value->replicas = num_replicas;
    value->cpus_per_replica = num_cpus_per_replica;
    value->fn = fn;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_deployments.push_back(value);
    *deployment = reinterpret_cast<RayDeployment*>(value.get());
    return RAY_OK;
}

int ray_serve_inference(RayDeployment* deployment, const char* payload, int64_t length,
                        char* output, int64_t output_capacity, int64_t* output_length, RayString* error) {
    clear_error(error);
    if (!is_initialized(error)) return RAY_ERROR_UNAVAILABLE;
    if (deployment == nullptr || length < 0) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid inference arguments", error);
    const std::string input = payload == nullptr || length == 0 ? std::string()
                                                               : std::string(payload, static_cast<size_t>(length));
    int64_t used = 0;
    int status = reinterpret_cast<DeploymentImpl*>(deployment)->fn == nullptr ? RAY_ERROR_INVALID_ARGUMENT
                                           : reinterpret_cast<DeploymentImpl*>(deployment)->fn(input.data(), static_cast<int64_t>(input.size()),
                                                            output, output_capacity, &used);
    reinterpret_cast<DeploymentImpl*>(deployment)->requests.fetch_add(1);
    if (status != RAY_OK) return fail(RAY_ERROR_INTERNAL, "inference callback failed", error);
    if (output_length != nullptr) *output_length = used;
    return RAY_OK;
}

int ray_serve_qps(RayDeployment* deployment, double* qps, RayString* error) {
    clear_error(error);
    if (deployment == nullptr || qps == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "invalid qps arguments", error);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - reinterpret_cast<DeploymentImpl*>(deployment)->started).count();
    *qps = elapsed > 0.0 ? static_cast<double>(reinterpret_cast<DeploymentImpl*>(deployment)->requests.load()) / elapsed : 0.0;
    return RAY_OK;
}

int ray_serve_release(RayDeployment* deployment, RayString* error) {
    clear_error(error);
    if (deployment == nullptr) return fail(RAY_ERROR_INVALID_ARGUMENT, "null deployment", error);
    return RAY_OK;
}

}  // extern "C"
