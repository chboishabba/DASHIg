#define _POSIX_C_SOURCE 200809L
#include <webgpu/webgpu.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int done, ok; WGPUAdapter adapter; WGPUDevice device; } Wait;
static WGPUStringView sv(const char *s) { return (WGPUStringView){s, strlen(s)}; }
static void die(const char *s) { fprintf(stderr, "fused-token-credit: %s\n", s); exit(1); }
static void acb(WGPURequestAdapterStatus st, WGPUAdapter a, WGPUStringView m, void *u, void *v) { (void)m;(void)v; Wait *w=u;w->adapter=a;w->ok=st==WGPURequestAdapterStatus_Success;w->done=1; }
static void dcb(WGPURequestDeviceStatus st, WGPUDevice d, WGPUStringView m, void *u, void *v) { (void)m;(void)v; Wait *w=u;w->device=d;w->ok=st==WGPURequestDeviceStatus_Success;w->done=1; }
static void qcb(WGPUQueueWorkDoneStatus st, WGPUStringView m, void *u, void *v) { (void)m;(void)v;Wait *w=u;w->ok=st==WGPUQueueWorkDoneStatus_Success;w->done=1; }
static void mcb(WGPUMapAsyncStatus st, WGPUStringView m, void *u, void *v) { (void)m;(void)v;Wait *w=u;w->ok=st==WGPUMapAsyncStatus_Success;w->done=1; }
static void wait(WGPUInstance i, WGPUFuture f, Wait *w) { (void)f; while(!w->done) { wgpuInstanceProcessEvents(i); struct timespec t={0,1000000}; nanosleep(&t,NULL); } if(!w->ok)die("async operation failed"); }
static WGPUBuffer buf(WGPUDevice d,WGPUQueue q,const void *p,size_t n,WGPUBufferUsage u) { WGPUBufferDescriptor x=WGPU_BUFFER_DESCRIPTOR_INIT;x.size=n<4?4:n;x.usage=u|WGPUBufferUsage_CopyDst;WGPUBuffer b=wgpuDeviceCreateBuffer(d,&x);if(!b)die("buffer creation failed");if(p)wgpuQueueWriteBuffer(q,b,0,p,n);return b; }

int main(int argc,char **argv) {
  uint32_t windows=argc>1?(uint32_t)strtoul(argv[1],0,10):(1u<<20), digits=argc>2?(uint32_t)strtoul(argv[2],0,10):6, rows=argc>3?(uint32_t)strtoul(argv[3],0,10):423;
  if(!windows||!digits||!rows||digits>11||rows>10000)die("invalid dimensions");
  size_t token_words=(size_t)windows*3, sites=(size_t)digits*rows, bins=(size_t)digits*36;
  uint32_t *tokens=malloc(token_words*4), *hist=calloc(bins,4), *cum=calloc(sites,4), *loss=calloc(sites,4), params[4]={windows,digits,rows,0};
  if(!tokens||!hist||!cum||!loss)die("host allocation failed");
  for(uint32_t w=0;w<windows;w++){tokens[3*w]=w%423u;tokens[3*w+1]=(w*17u+3u)%423u;tokens[3*w+2]=(w*31u+7u)%423u;}
  WGPUInstance inst=wgpuCreateInstance(NULL);if(!inst)die("instance creation failed");
  WGPURequestAdapterOptions ao=WGPU_REQUEST_ADAPTER_OPTIONS_INIT;ao.backendType=WGPUBackendType_Vulkan;Wait w={0};
  WGPUFuture f=wgpuInstanceRequestAdapter(inst,&ao,(WGPURequestAdapterCallbackInfo){NULL,WGPUCallbackMode_AllowSpontaneous,acb,&w,NULL});wait(inst,f,&w);if(!w.adapter)die("no Vulkan adapter");
  WGPUAdapter adapter=w.adapter;WGPUAdapterInfo ai=WGPU_ADAPTER_INFO_INIT;wgpuAdapterGetInfo(adapter,&ai);printf("adapter=%.*s backend=%d vendor=%.*s\n",(int)ai.device.length,ai.device.data,(int)ai.backendType,(int)ai.vendor.length,ai.vendor.data);
  w=(Wait){0};WGPUDeviceDescriptor dd=WGPU_DEVICE_DESCRIPTOR_INIT;f=wgpuAdapterRequestDevice(adapter,&dd,(WGPURequestDeviceCallbackInfo){NULL,WGPUCallbackMode_AllowSpontaneous,dcb,&w,NULL});wait(inst,f,&w);if(!w.device)die("device creation failed");WGPUDevice device=w.device;WGPUQueue q=wgpuDeviceGetQueue(device);
  FILE *fp=fopen("phase2_validation/x369_fused_token_credit.wgsl","rb");if(!fp)die("cannot open shader");fseek(fp,0,SEEK_END);long n=ftell(fp);fseek(fp,0,SEEK_SET);char *src=malloc((size_t)n+1);fread(src,1,(size_t)n,fp);fclose(fp);src[n]=0;
  WGPUShaderSourceWGSL ss=WGPU_SHADER_SOURCE_WGSL_INIT;ss.code=(WGPUStringView){src,(size_t)n};WGPUShaderModuleDescriptor smd=WGPU_SHADER_MODULE_DESCRIPTOR_INIT;smd.nextInChain=&ss.chain;WGPUShaderModule sm=wgpuDeviceCreateShaderModule(device,&smd);if(!sm)die("shader module failed");
  WGPUComputePipelineDescriptor pd=WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;pd.compute.module=sm;pd.compute.entryPoint=sv("main");WGPUComputePipeline pipe=wgpuDeviceCreateComputePipeline(device,&pd);if(!pipe)die("pipeline failed");WGPUBindGroupLayout layout=wgpuComputePipelineGetBindGroupLayout(pipe,0);
  WGPUBuffer bs[5];bs[0]=buf(device,q,tokens,token_words*4,WGPUBufferUsage_Storage);bs[1]=buf(device,q,hist,bins*4,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);bs[2]=buf(device,q,cum,sites*4,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);bs[3]=buf(device,q,loss,sites*4,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc);bs[4]=buf(device,q,params,16,WGPUBufferUsage_Uniform);
  WGPUBindGroupEntry es[5];for(int i=0;i<5;i++){es[i]=(WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;es[i].binding=i;es[i].buffer=bs[i];es[i].size=WGPU_WHOLE_SIZE;}WGPUBindGroupDescriptor bd=WGPU_BIND_GROUP_DESCRIPTOR_INIT;bd.layout=layout;bd.entryCount=5;bd.entries=es;WGPUBindGroup bg=wgpuDeviceCreateBindGroup(device,&bd);if(!bg)die("bind group failed");
  WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(device,NULL);WGPUComputePassEncoder pass=wgpuCommandEncoderBeginComputePass(enc,NULL);wgpuComputePassEncoderSetPipeline(pass,pipe);wgpuComputePassEncoderSetBindGroup(pass,0,bg,0,NULL);struct timespec start,end;clock_gettime(CLOCK_MONOTONIC,&start);wgpuComputePassEncoderDispatchWorkgroups(pass,1,1,1);wgpuComputePassEncoderEnd(pass);WGPUCommandBuffer cmd=wgpuCommandEncoderFinish(enc,NULL);wgpuQueueSubmit(q,1,&cmd);w=(Wait){0};f=wgpuQueueOnSubmittedWorkDone(q,(WGPUQueueWorkDoneCallbackInfo){NULL,WGPUCallbackMode_AllowSpontaneous,qcb,&w,NULL});wait(inst,f,&w);clock_gettime(CLOCK_MONOTONIC,&end);
  double sec=(end.tv_sec-start.tv_sec)+(end.tv_nsec-start.tv_nsec)/1e9;double transitions=(double)windows*2.0;printf("dispatch_seconds=%.6f windows=%u transitions=%.0f windows_per_s=%.3f transitions_per_s=%.3f\n",sec,windows,transitions,windows/sec,transitions/sec);
  WGPUBuffer rb=buf(device,q,NULL,bins*4,WGPUBufferUsage_MapRead);enc=wgpuDeviceCreateCommandEncoder(device,NULL);wgpuCommandEncoderCopyBufferToBuffer(enc,bs[1],0,rb,0,bins*4);cmd=wgpuCommandEncoderFinish(enc,NULL);wgpuQueueSubmit(q,1,&cmd);w=(Wait){0};f=wgpuQueueOnSubmittedWorkDone(q,(WGPUQueueWorkDoneCallbackInfo){NULL,WGPUCallbackMode_AllowSpontaneous,qcb,&w,NULL});wait(inst,f,&w);w=(Wait){0};f=wgpuBufferMapAsync(rb,WGPUMapMode_Read,0,bins*4,(WGPUBufferMapCallbackInfo){NULL,WGPUCallbackMode_AllowSpontaneous,mcb,&w,NULL});wait(inst,f,&w);const uint32_t *h=wgpuBufferGetConstMappedRange(rb,0,bins*4);if(!h)die("histogram readback failed");uint64_t total=0;for(size_t i=0;i<bins;i++)total+=h[i];printf("histogram_bins=%zu histogram_total=%llu status=ok route=wgpu-native/vulkan/radv\n",bins,(unsigned long long)total);wgpuBufferUnmap(rb);return 0;
}
