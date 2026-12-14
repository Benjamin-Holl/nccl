// SPDX-License-Identifier: Apache-2.0
#include "inspector_cudawrap.h"
#include "profiler.h"
#include <cassert>
#include <thread>

// Only communicator setup needs a CUDA device.
cudaError_t cudaGetDevice(int* device) { *device = 0; return cudaSuccess; }
PFN_cuDeviceGet pfn_cuDeviceGet = [](CUdevice* d, int id) { *d = id; return CUDA_SUCCESS; };
PFN_cuDeviceGetUuid pfn_cuDeviceGetUuid = [](CUuuid* id, CUdevice) { *id = {}; return CUDA_SUCCESS; };
inspectorResult_t inspectorCudaWrapInit() { return inspectorSuccess; }
void inspectorCudaWrapCleanup() {}

extern ncclProfiler_t ncclProfiler_v5;
static void logger(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

static void complete(void* context, ncclProfilerEventDescr_t& op) {
  void *parent = nullptr, *channel = nullptr;
  ncclProfiler_v5.startEvent(context, &parent, &op);
  assert(parent);
  ncclProfilerEventDescr_t kernel{};
  kernel.type = ncclProfileKernelCh;
  kernel.parentObj = parent;
  kernel.kernelCh.pTimer = 1000;
  ncclProfiler_v5.startEvent(context, &channel, &kernel);
  assert(channel);
  ncclProfilerEventStateArgs_t args{};
  args.kernelCh.pTimer = 5000;
  ncclProfiler_v5.recordEventState(channel, ncclProfilerKernelChStop, &args);
  ncclProfiler_v5.stopEvent(channel);
  ncclProfiler_v5.stopEvent(parent);
}

int main() {
  // Reopen the same process log after the last communicator is finalized.
  for (int id : {1, 2}) {
    void* contexts[2] = {};
    for (int rank : {0, 1}) {
      int mask = 0;
      ncclProfiler_v5.init(&contexts[rank], id, &mask, "test", 1, 2, rank, logger);
      assert(contexts[rank]);
      ncclProfilerEventDescr_t coll{}, send{};
      coll.type = ncclProfileColl;
      coll.coll.func = "AllReduce";
      coll.coll.algo = "Ring";
      coll.coll.proto = "Simple";
      send.type = ncclProfileP2p;
      send.p2p.func = "Send";
      send.p2p.peer = 1 - rank;
      coll.coll.datatype = send.p2p.datatype = "ncclFloat32";
      coll.coll.count = send.p2p.count = 2048;
      coll.coll.nChannels = send.p2p.nChannels = 1;
      for (int sn = 0; sn < 8; ++sn) {
        coll.coll.seqNumber = sn;
        complete(contexts[rank], coll);
        complete(contexts[rank], send);
      }
    }
    // NCCL never finalizes a rejected (null) context.
    void* duplicate = nullptr;
    int mask = 0;
    ncclProfiler_v5.init(&duplicate, id, &mask, "duplicate", 1, 2, 0, logger);
    assert(!duplicate);
    std::thread first(ncclProfiler_v5.finalize, contexts[0]);
    ncclProfiler_v5.finalize(contexts[1]);
    first.join();
  }
}
