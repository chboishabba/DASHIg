// Minimal native WebGPU runner for x369_native_resident_learner.wgsl.
//
// This intentionally uses wgpu-native's C ABI rather than the browser/WASM
// path.  On Linux, VK_ICD_FILENAMES selects Mesa RADV (see dashiCORE's
// gpu_vulkan_dispatcher.py and CORE_TRANSITION.md).

#define _POSIX_C_SOURCE 200809L
#include <webgpu/webgpu.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  int done;
  int ok;
  WGPUAdapter adapter;
  WGPUDevice device;
} WaitState;

static WGPUStringView sv(const char *s) {
  WGPUStringView out = {s, strlen(s)};
  return out;
}

static void die(const char *what) {
  fprintf(stderr, "native-x369: %s\n", what);
  exit(1);
}

static void adapter_cb(WGPURequestAdapterStatus status, WGPUAdapter adapter,
                       WGPUStringView message, void *u1, void *u2) {
  (void)message; (void)u2;
  WaitState *s = u1;
  s->adapter = adapter;
  s->ok = status == WGPURequestAdapterStatus_Success;
  s->done = 1;
}

static void device_cb(WGPURequestDeviceStatus status, WGPUDevice device,
                      WGPUStringView message, void *u1, void *u2) {
  (void)message; (void)u2;
  WaitState *s = u1;
  s->device = device;
  s->ok = status == WGPURequestDeviceStatus_Success;
  s->done = 1;
}

static void work_cb(WGPUQueueWorkDoneStatus status, WGPUStringView message,
                    void *u1, void *u2) {
  (void)message; (void)u2;
  WaitState *s = u1;
  s->ok = status == WGPUQueueWorkDoneStatus_Success;
  s->done = 1;
}

static void map_cb(WGPUMapAsyncStatus status, WGPUStringView message,
                   void *u1, void *u2) {
  (void)message; (void)u2;
  WaitState *s = u1;
  s->ok = status == WGPUMapAsyncStatus_Success;
  s->done = 1;
}

static void wait_future(WGPUInstance instance, WGPUFuture future, WaitState *s) {
  (void)future;
  while (!s->done) {
    wgpuInstanceProcessEvents(instance);
    struct timespec pause = {0, 1000000};
    nanosleep(&pause, NULL);
  }
  if (!s->ok) die("asynchronous WebGPU operation failed");
}

static WGPUBuffer make_buffer(WGPUDevice device, WGPUQueue queue, const char *label,
                              const void *data, size_t bytes, WGPUBufferUsage usage) {
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.label = sv(label);
  d.size = bytes < 4 ? 4 : bytes;
  d.usage = usage | WGPUBufferUsage_CopyDst;
  WGPUBuffer buffer = wgpuDeviceCreateBuffer(device, &d);
  if (!buffer) die("buffer creation failed");
  if (data && bytes) wgpuQueueWriteBuffer(queue, buffer, 0, data, bytes);
  return buffer;
}

static uint32_t encode_trit(int x) { return x > 0 ? 1u : x < 0 ? 3u : 0u; }

int main(int argc, char **argv) {
  uint32_t streams = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 4;
  uint32_t observations = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10) : 4096;
  uint32_t candidates = argc > 3 ? (uint32_t)strtoul(argv[3], NULL, 10) : 256;
  if (!streams || !observations || !candidates) die("all dimensions must be non-zero");

  const size_t rows = (size_t)streams * observations;
  const size_t carrier_words = (196884u + 15u) / 16u;
  uint32_t *carrier = calloc(carrier_words, sizeof(uint32_t));
  uint32_t *rules = calloc((size_t)candidates * 4, sizeof(uint32_t));
  uint32_t *live = calloc(candidates, sizeof(uint32_t));
  uint32_t *seeds = calloc(streams, sizeof(uint32_t));
  uint32_t *controls = calloc(rows, sizeof(uint32_t));
  uint32_t *target_phase = calloc(rows, sizeof(uint32_t));
  uint32_t *zero_addresses = calloc(rows, sizeof(uint32_t));
  uint32_t metrics[4] = {0, 0, 0, 0};
  uint32_t params[4] = {streams, observations, candidates, 3};
  if (!carrier || !rules || !live || !seeds || !controls || !target_phase || !zero_addresses)
    die("host allocation failed");

  // Same deterministic packed trit convention as CarrierState.packed().
  for (size_t i = 0; i < 196884u; ++i) {
    int t = (int)(i % 3) - 1;
    carrier[i / 16] |= encode_trit(t) << ((i % 16) * 2);
  }
  for (uint32_t s = 0; s < streams; ++s) {
    for (uint32_t lane = 0; lane < 9; ++lane)
      seeds[s] |= encode_trit((int)((lane + s) % 3) - 1) << (lane * 2);
  }
  for (uint32_t c = 0; c < candidates; ++c) {
    rules[c * 4 + 0] = (c * 97u) % 19683u;
    rules[c * 4 + 1] = (c * 193u + 17u) % 19683u;
    rules[c * 4 + 2] = c & 1u ? 1u : 3u;
    live[c] = 1;
  }
  for (uint32_t s = 0; s < streams; ++s) for (uint32_t p = 0; p < observations; ++p) {
    size_t row = (size_t)s * observations + p;
    controls[row] = (p + 3u * s) % 12u;
    // low 2 bits are the signed target trit; bits 2..3 are phase.
    target_phase[row] = ((p + s) & 1u) ? 1u : 0u;
  }

  WGPUInstance instance = wgpuCreateInstance(NULL);
  if (!instance) die("wgpuCreateInstance failed");
  WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  ao.backendType = WGPUBackendType_Vulkan;
  WaitState ws = {0};
  WGPUFuture af = wgpuInstanceRequestAdapter(instance, &ao,
      (WGPURequestAdapterCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, adapter_cb, &ws, NULL});
  wait_future(instance, af, &ws);
  WGPUAdapter adapter = ws.adapter;
  if (!adapter) die("no Vulkan adapter");
  WGPUAdapterInfo ai = WGPU_ADAPTER_INFO_INIT;
  if (wgpuAdapterGetInfo(adapter, &ai) != WGPUStatus_Success) die("adapter info failed");
  printf("adapter=%.*s backend=%d vendor=%.*s\n", (int)ai.device.length, ai.device.data,
         (int)ai.backendType, (int)ai.vendor.length, ai.vendor.data);

  ws = (WaitState){0};
  WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
  WGPUFuture df = wgpuAdapterRequestDevice(adapter, &dd,
      (WGPURequestDeviceCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, device_cb, &ws, NULL});
  wait_future(instance, df, &ws);
  WGPUDevice device = ws.device;
  WGPUQueue queue = wgpuDeviceGetQueue(device);

  FILE *f = fopen("phase2_validation/x369_native_resident_learner.wgsl", "rb");
  if (!f) die("cannot open WGSL shader");
  fseek(f, 0, SEEK_END); long shader_len = ftell(f); fseek(f, 0, SEEK_SET);
  char *shader_text = malloc((size_t)shader_len + 1); fread(shader_text, 1, (size_t)shader_len, f);
  fclose(f); shader_text[shader_len] = 0;
  WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
  source.code = (WGPUStringView){shader_text, (size_t)shader_len};
  WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  smd.nextInChain = &source.chain;
  WGPUShaderModule shader = wgpuDeviceCreateShaderModule(device, &smd);
  if (!shader) die("WGSL shader module creation failed");
  WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pd.compute.module = shader;
  pd.compute.entryPoint = sv("main");
  WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(device, &pd);
  if (!pipeline) die("compute pipeline creation failed");
  WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);

  WGPUBuffer buffers[9];
  buffers[0] = make_buffer(device, queue, "carrier", carrier, carrier_words * 4, WGPUBufferUsage_Storage);
  buffers[1] = make_buffer(device, queue, "rules", rules, candidates * 4 * 4, WGPUBufferUsage_Storage);
  buffers[2] = make_buffer(device, queue, "live", live, candidates * 4, WGPUBufferUsage_Storage);
  buffers[3] = make_buffer(device, queue, "seeds", seeds, streams * 4, WGPUBufferUsage_Storage);
  buffers[4] = make_buffer(device, queue, "controls", controls, rows * 4, WGPUBufferUsage_Storage);
  buffers[5] = make_buffer(device, queue, "target_phase", target_phase, rows * 4, WGPUBufferUsage_Storage);
  buffers[6] = make_buffer(device, queue, "addresses", zero_addresses, rows * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  buffers[7] = make_buffer(device, queue, "metrics", metrics, sizeof(metrics), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  buffers[8] = make_buffer(device, queue, "params", params, sizeof(params), WGPUBufferUsage_Uniform);
  WGPUBindGroupEntry entries[9];
  for (uint32_t i = 0; i < 9; ++i) {
    entries[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
    entries[i].binding = i; entries[i].buffer = buffers[i]; entries[i].size = WGPU_WHOLE_SIZE;
  }
  WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bgd.layout = layout; bgd.entryCount = 9; bgd.entries = entries;
  WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(device, &bgd);
  if (!bind_group) die("bind group creation failed");

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, (candidates + 63u) / 64u, 1, 1);
  wgpuComputePassEncoderEnd(pass);
  WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(queue, 1, &command);
  ws = (WaitState){0};
  WGPUFuture qf = wgpuQueueOnSubmittedWorkDone(queue,
      (WGPUQueueWorkDoneCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, work_cb, &ws, NULL});
  struct timespec start, end; clock_gettime(CLOCK_MONOTONIC, &start);
  wait_future(instance, qf, &ws);
  clock_gettime(CLOCK_MONOTONIC, &end);
  double seconds = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
  double updates = (double)streams * observations * candidates;
  printf("dispatch_seconds=%.6f observations=%zu observations_per_s=%.3f candidate_observations=%.0f candidate_observations_per_s=%.3f\n",
         seconds, rows, (double)rows / seconds, updates, updates / seconds);

  // Copy back the address ring through a map-readable staging buffer.
  WGPUBufferDescriptor rd = WGPU_BUFFER_DESCRIPTOR_INIT;
  rd.size = rows * 4; rd.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  WGPUBuffer readback = wgpuDeviceCreateBuffer(device, &rd);
  encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, buffers[6], 0, readback, 0, rows * 4);
  command = wgpuCommandEncoderFinish(encoder, NULL); wgpuQueueSubmit(queue, 1, &command);
  ws = (WaitState){0};
  qf = wgpuQueueOnSubmittedWorkDone(queue,
      (WGPUQueueWorkDoneCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, work_cb, &ws, NULL});
  wait_future(instance, qf, &ws);
  ws = (WaitState){0};
  WGPUFuture mf = wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, rows * 4,
      (WGPUBufferMapCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, map_cb, &ws, NULL});
  wait_future(instance, mf, &ws);
  uint32_t *mapped = malloc(rows * 4);
  const void *mapped_range = wgpuBufferGetConstMappedRange(readback, 0, rows * 4);
  if (!mapped_range) die("address readback failed");
  memcpy(mapped, mapped_range, rows * 4);
  printf("first_addresses="); for (size_t i = 0; i < rows && i < 8; ++i) printf("%u%s", mapped[i], i == 7 || i + 1 == rows ? "" : ","); printf("\n");
  wgpuBufferUnmap(readback);
  WGPUBuffer metrics_readback = wgpuDeviceCreateBuffer(device, &(WGPUBufferDescriptor){
      NULL, WGPU_STRING_VIEW_INIT, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, sizeof(metrics), WGPU_FALSE});
  encoder = wgpuDeviceCreateCommandEncoder(device, NULL);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, buffers[7], 0, metrics_readback, 0, sizeof(metrics));
  command = wgpuCommandEncoderFinish(encoder, NULL); wgpuQueueSubmit(queue, 1, &command);
  ws = (WaitState){0};
  qf = wgpuQueueOnSubmittedWorkDone(queue,
      (WGPUQueueWorkDoneCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, work_cb, &ws, NULL});
  wait_future(instance, qf, &ws);
  ws = (WaitState){0};
  mf = wgpuBufferMapAsync(metrics_readback, WGPUMapMode_Read, 0, sizeof(metrics),
      (WGPUBufferMapCallbackInfo){NULL, WGPUCallbackMode_AllowSpontaneous, map_cb, &ws, NULL});
  wait_future(instance, mf, &ws);
  const uint32_t *metric_view = wgpuBufferGetConstMappedRange(metrics_readback, 0, sizeof(metrics));
  if (!metric_view) die("metrics readback failed");
  printf("metrics=survivors:%u eliminations:%u residual:%u promoted:%u\n",
         metric_view[0], metric_view[1], metric_view[2], metric_view[3]);
  wgpuBufferUnmap(metrics_readback);
  printf("status=ok route=wgpu-native/vulkan/radv\n");
  return 0;
}
