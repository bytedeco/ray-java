#ifndef RAY_JAVACPP_RAY_H
#define RAY_JAVACPP_RAY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAY_ERR_SIZE 512

#define RAY_OK 0
#define RAY_ERROR_INVALID_ARGUMENT 1
#define RAY_ERROR_NOT_FOUND 2
#define RAY_ERROR_CONFLICT 3
#define RAY_ERROR_UNAVAILABLE 4
#define RAY_ERROR_INTERNAL 5
#define RAY_ERROR_CANCELLED 6
#define RAY_ERROR_TIMEOUT 7

typedef struct RayString {
    char data[RAY_ERR_SIZE];
} RayString;

typedef struct RayRuntime RayRuntime;
typedef struct RayObjectRef RayObjectRef;
typedef struct RayActor RayActor;
typedef struct RayPlacementGroup RayPlacementGroup;
typedef struct RayDataset RayDataset;
typedef struct RayTrainer RayTrainer;
typedef struct RayDeployment RayDeployment;

typedef enum RayStatusCode {
    RayStatusCode_OK = 0,
    RayStatusCode_INVALID_ARGUMENT = 1,
    RayStatusCode_NOT_FOUND = 2,
    RayStatusCode_CONFLICT = 3,
    RayStatusCode_UNAVAILABLE = 4,
    RayStatusCode_INTERNAL = 5,
    RayStatusCode_CANCELLED = 6,
    RayStatusCode_TIMEOUT = 7
} RayStatusCode;

typedef enum RaySchedulingStrategy {
    RaySchedulingStrategy_DEFAULT = 0,
    RaySchedulingStrategy_PACK = 1,
    RaySchedulingStrategy_SPREAD = 2,
    RaySchedulingStrategy_STRICT_PACK = 3,
    RaySchedulingStrategy_STRICT_SPREAD = 4
} RaySchedulingStrategy;

typedef enum RayTaskState {
    RayTaskState_PENDING = 0,
    RayTaskState_RUNNING = 1,
    RayTaskState_SUCCEEDED = 2,
    RayTaskState_FAILED = 3,
    RayTaskState_CANCELLED = 4
} RayTaskState;

typedef int (*RayTaskFn)(const char* payload, int64_t length, char* output, int64_t output_capacity, int64_t* output_length);
typedef int (*RayTrainFn)(int rank, int world_size, const char* payload, int64_t length, char* output, int64_t output_capacity, int64_t* output_length);
typedef int (*RayInferFn)(const char* payload, int64_t length, char* output, int64_t output_capacity, int64_t* output_length);

const char* ray_version(void);
int ray_last_error(RayString* error);

int ray_init(const char* address, const char* runtime_env_json, int num_cpus, int num_gpus, RayString* error);
int ray_is_initialized(void);
int ray_shutdown(RayString* error);
int ray_cluster_resources(int* num_cpus, int* num_gpus, int* num_nodes, RayString* error);
int ray_node_count(void);
int ray_runtime_handle(RayRuntime** handle, RayString* error);
int ray_runtime_release(RayRuntime* handle, RayString* error);

int ray_task_submit(const char* name, const char* payload, int64_t length, RayTaskFn fn, RayObjectRef** ref, RayString* error);
int ray_object_ref_id(RayObjectRef* ref, char* out, int64_t capacity);
int ray_object_ref_state(RayObjectRef* ref);
int ray_get(RayObjectRef* ref, char* output, int64_t output_capacity, int64_t* output_length, RayString* error);
int ray_wait(RayObjectRef** refs, int count, int num_returns, int64_t timeout_ms, int* ready_count, int* ready_indices, RayString* error);
int ray_object_ref_release(RayObjectRef* ref, RayString* error);

int ray_actor_create(const char* name, const char* runtime_env_json, int num_cpus, int num_gpus, RayActor** actor, RayString* error);
int ray_actor_call(RayActor* actor, const char* method, const char* payload, int64_t length, RayTaskFn fn, RayObjectRef** ref, RayString* error);
int ray_actor_state(RayActor* actor);
int ray_actor_release(RayActor* actor, RayString* error);

int ray_placement_group_create(const char* name, const char* bundles_json, RaySchedulingStrategy strategy, RayPlacementGroup** group, RayString* error);
int ray_placement_group_ready(RayPlacementGroup* group, int64_t timeout_ms);
int ray_placement_group_release(RayPlacementGroup* group, RayString* error);

int ray_dataset_from_items(const char* items_json, RayDataset** dataset, RayString* error);
int ray_dataset_map(RayDataset* dataset, RayTaskFn fn, RayDataset** output, RayString* error);
int ray_dataset_count(RayDataset* dataset, int64_t* count, RayString* error);
int ray_dataset_release(RayDataset* dataset, RayString* error);

int ray_train_create(const char* name, int world_size, int num_cpus_per_worker, int num_gpus_per_worker, RayTrainFn fn, RayTrainer** trainer, RayString* error);
int ray_train_run(RayTrainer* trainer, const char* payload, int64_t length, int* world_size, RayString* error);
int ray_train_metrics(RayTrainer* trainer, char* output, int64_t output_capacity, int64_t* output_length, RayString* error);
int ray_train_release(RayTrainer* trainer, RayString* error);

int ray_serve_deploy(const char* name, int num_replicas, int num_cpus_per_replica, RayInferFn fn, RayDeployment** deployment, RayString* error);
int ray_serve_inference(RayDeployment* deployment, const char* payload, int64_t length, char* output, int64_t output_capacity, int64_t* output_length, RayString* error);
int ray_serve_qps(RayDeployment* deployment, double* qps, RayString* error);
int ray_serve_release(RayDeployment* deployment, RayString* error);

#ifdef __cplusplus
}
#endif
#endif
