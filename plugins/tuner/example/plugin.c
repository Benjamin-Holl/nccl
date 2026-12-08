/*
 * Strict configuration-based NCCL tuner (v6, with v5 compatibility).
 *
 * Drop-in replacement for NVIDIA/nccl/plugins/tuner/example/plugin.c.
 * Uses that directory's existing tuner.h and Makefile.
 *
 * CSV: collective,minBytes,maxBytes,algorithm,protocol,channels,nNodes,nRanks[,numPipeOps[,regBuff]]
 * For example: allgather,0,18446744073709551615,ring,ll,4,-1,-1
 *
 * Unmatched collectives fall back to unmodified NCCL cost/channel selection.
 * Strict failures call _Exit(86), rather than returning an NCCL error (which
 * might otherwise trigger an NCCL fallback). This deliberately aborts the
 * entire NCCL worker process without running atexit handlers.
 *
 * Limitations of NCCL's tuner API:
 * - getCollInfo sees candidate costs, not the final selection.
 * - Full-range rules are checked in getChunkSize; completed operations are
 *   checked independently by verify_nccl_tuning.py.
 * - A cost-table entry marked IGNORE can mean the requested option is not in
 *   the candidate list at all; changing its float value cannot create it.
 * - Non-general tuning paths (symmetric kernels / CE methods) may not be
 *   overridden by getCollInfo's general-algorithm cost table.
 * For complete validation of every NCCL choice, also check NCCL core's final
 * tuning decisions, or instrument NCCL core itself.
 */

#include "tuner.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define __hidden __attribute__((visibility("hidden")))
#define MAX_LINE 1024
#define MAX_FIELDS 10
#define STRICT_EXIT_CODE 86
#define OTHER_COST 1.0e9f
#define DESIRED_COST 0.0f

typedef struct {
  ncclFunc_t coll;
  size_t minBytes;
  size_t maxBytes;
  int algo;
  int proto;
  int channels;    /* -1 to use NCCL's default */
  int nodes;       /* -1 matches any */
  int ranks;       /* -1 matches any */
  int pipeOps;     /* -1 matches any */
  int regBuff;     /* -1 matches any */
  unsigned line;
} TuningConfig;

typedef struct {
  TuningConfig* configs;
  size_t count;
  size_t capacity;
  size_t nNodes;
  size_t nRanks;
  uint64_t commId;
  uint64_t getCollInfoSequence;  /* Per-communicator callback sequence. */
  ncclDebugLogger_t logFunction;
  /* Bitsets indexed by ncclFunc_t; atomics prevent concurrent callback races. */
  unsigned int seenCostCalls;
  unsigned int seenEligibleCostCalls;
  unsigned int loggedDeferred;
  unsigned int loggedDefault;
  unsigned int loggedForced;
} TunerContext;

static const char* collName(ncclFunc_t coll) {
  switch (coll) {
    case ncclFuncBroadcast: return "broadcast";
    case ncclFuncReduce: return "reduce";
    case ncclFuncAllGather: return "allgather";
    case ncclFuncReduceScatter: return "reducescatter";
    case ncclFuncAllReduce: return "allreduce";
    default: return "unknown";
  }
}

static const char* algoName(int algo) {
  switch (algo) {
    case NCCL_ALGO_TREE: return "tree";
    case NCCL_ALGO_RING: return "ring";
    case NCCL_ALGO_COLLNET_DIRECT: return "collnet_direct";
    case NCCL_ALGO_COLLNET_CHAIN: return "collnet_chain";
    case NCCL_ALGO_NVLS: return "nvls";
    case NCCL_ALGO_NVLS_TREE: return "nvls_tree";
    case NCCL_ALGO_PAT: return "pat";
    default: return "unknown";
  }
}

static const char* protoName(int proto) {
  switch (proto) {
    case NCCL_PROTO_LL: return "ll";
    case NCCL_PROTO_LL128: return "ll128";
    case NCCL_PROTO_SIMPLE: return "simple";
    default: return "unknown";
  }
}

static int parseCollective(const char* s) {
  for (int i = ncclFuncBroadcast; i <= ncclFuncAllReduce; ++i)
    if (strcmp(s, collName((ncclFunc_t)i)) == 0) return i;
  return -1;
}
static int parseAlgo(const char* s) {
  for (int i = 0; i < NCCL_NUM_ALGORITHMS; ++i)
    if (strcmp(s, algoName(i)) == 0) return i;
  return -1;
}
static int parseProto(const char* s) {
  for (int i = 0; i < NCCL_NUM_PROTOCOLS; ++i)
    if (strcmp(s, protoName(i)) == 0) return i;
  return -1;
}

/* Logging and failure should remain visible even when NCCL writes its log to a file. */
static void logInfo(TunerContext* ctx, const char* format, ...) {
  char msg[1024];
  va_list args;
  va_start(args, format);
  vsnprintf(msg, sizeof(msg), format, args);
  va_end(args);
  if (ctx && ctx->logFunction)
    ctx->logFunction(NCCL_LOG_INFO, NCCL_TUNING, __FILE__, __LINE__, "%s", msg);
}

/* Match NCCL Inspector's inspectorGetTime(): Unix epoch microseconds.
   CLOCK_MONOTONIC would NOT be directly comparable with Inspector event_trace_ts. */
static uint64_t inspectorCompatibleTimestampUs(void) {
  struct timeval tv;
  if (gettimeofday(&tv, NULL) != 0) return 0;
  return (uint64_t)tv.tv_sec * UINT64_C(1000000) + (uint64_t)tv.tv_usec;
}

/* One record for every getCollInfo callback (not just the first of each type).
   The timestamp is sampled at callback entry, before choosing a configuration.
   FORCED describes modified candidate costs, not NCCL's final choice. */
static void logCollInfoCall(TunerContext* ctx, uint64_t timestampUs,
                            uint64_t sequence, const char* decision,
                            ncclFunc_t coll, size_t bytes, int pipeOps, int regBuff,
                            const TuningConfig* requested, int channelsAfter) {
  logInfo(ctx, "TUNER/Strict: GET_COLL_INFO timestamp_us=%" PRIu64
          " seq=%" PRIu64 " commId=%" PRIu64
          " decision=%s coll=%s bytes=%zu pipeOps=%d regBuff=%d"
          " requestedAlgo=%s requestedProto=%s requestedChannels=%d channelsAfter=%d",
          timestampUs, sequence, ctx->commId, decision, collName(coll), bytes,
          pipeOps, regBuff, requested ? algoName(requested->algo) : "none",
          requested ? protoName(requested->proto) : "none",
          requested ? requested->channels : -1, channelsAfter);
}

static void __attribute__((noreturn)) strictFail(TunerContext* ctx, const char* format, ...) {
  char msg[2048];
  va_list args;
  va_start(args, format);
  vsnprintf(msg, sizeof(msg), format, args);
  va_end(args);
  fprintf(stderr, "NCCL_TUNER_STRICT_FAILURE: %s\n", msg);
  fflush(stderr);
  if (ctx && ctx->logFunction)
    ctx->logFunction(NCCL_LOG_WARN, NCCL_TUNING, __FILE__, __LINE__,
                     "NCCL_TUNER_STRICT_FAILURE: %s", msg);
  /* Returning non-success from the tuner is not reliably fail-closed. */
  _Exit(STRICT_EXIT_CODE);
}

static char* trim(char* s) {
  while (isspace((unsigned char)*s)) ++s;
  size_t n = strlen(s);
  while (n && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
  return s;
}

static unsigned long long parseUnsigned(TunerContext* ctx, const char* s, unsigned line) {
  errno = 0;
  char* end = NULL;
  unsigned long long value = strtoull(s, &end, 10);
  if (!s[0] || s[0] == '-' || errno == ERANGE || !end || *end)
    strictFail(ctx, "invalid unsigned integer '%s' at config line %u", s, line);
  return value;
}

static int parseInteger(TunerContext* ctx, const char* s, unsigned line) {
  errno = 0;
  char* end = NULL;
  long value = strtol(s, &end, 10);
  if (!s[0] || errno == ERANGE || !end || *end || value < INT_MIN || value > INT_MAX)
    strictFail(ctx, "invalid integer '%s' at config line %u", s, line);
  return (int)value;
}

/* Preserve empty fields, so a malformed CSV cannot silently shift columns. */
static int splitCsv(char* s, char* fields[MAX_FIELDS]) {
  int n = 0;
  while (1) {
    if (n == MAX_FIELDS) return -1;
    char* comma = strchr(s, ',');
    if (comma) *comma = '\0';
    fields[n++] = trim(s);
    if (!comma) break;
    s = comma + 1;
  }
  return n;
}

static void loadConfig(TunerContext* ctx, const char* filename) {
  FILE* fp = fopen(filename, "r");
  if (!fp) strictFail(ctx, "cannot open config '%s': %s", filename, strerror(errno));

  char line[MAX_LINE];
  unsigned lineNo = 0;
  while (fgets(line, sizeof(line), fp)) {
    ++lineNo;
    if (!strchr(line, '\n') && !feof(fp))
      strictFail(ctx, "config '%s' line %u exceeds %d characters", filename, lineNo, MAX_LINE - 1);
    char* s = trim(line);
    if (!s[0] || s[0] == '#') continue;
    /* Allow trailing # comments. */
    char* hash = strchr(s, '#');
    if (hash) *hash = '\0';
    s = trim(s);
    if (!s[0]) continue;

    char* cols[MAX_FIELDS];
    int ncols = splitCsv(s, cols);
    if (ncols < 8 || ncols > 10)
      strictFail(ctx, "invalid CSV column count at line %u: expected 8-10, got %d", lineNo, ncols);
    for (int i = 0; i < ncols; ++i)
      if (!cols[i][0]) strictFail(ctx, "empty CSV field %d on config line %u", i + 1, lineNo);

    TuningConfig c;
    memset(&c, 0, sizeof(c));
    int coll = parseCollective(cols[0]);
    c.algo = parseAlgo(cols[3]);
    c.proto = parseProto(cols[4]);
    if (coll < 0 || c.algo < 0 || c.proto < 0)
      strictFail(ctx, "unknown collective/algorithm/protocol on config line %u", lineNo);
    c.coll = (ncclFunc_t)coll;
    unsigned long long min = parseUnsigned(ctx, cols[1], lineNo);
    unsigned long long max = parseUnsigned(ctx, cols[2], lineNo);
    if (min > SIZE_MAX || max > SIZE_MAX || min > max)
      strictFail(ctx, "invalid byte range on config line %u", lineNo);
    c.minBytes = (size_t)min;
    c.maxBytes = (size_t)max;
    c.channels = parseInteger(ctx, cols[5], lineNo);
    c.nodes = parseInteger(ctx, cols[6], lineNo);
    c.ranks = parseInteger(ctx, cols[7], lineNo);
    c.pipeOps = ncols > 8 ? parseInteger(ctx, cols[8], lineNo) : -1;
    c.regBuff = ncols > 9 ? parseInteger(ctx, cols[9], lineNo) : -1;
    c.line = lineNo;
    if ((c.channels != -1 && c.channels <= 0) || c.nodes < -1 || c.ranks < -1 ||
        c.pipeOps < -1 || c.regBuff < -1 || c.regBuff > 1)
      strictFail(ctx, "invalid channels/topology/pipeOps/regBuff on config line %u", lineNo);
    if (ctx->count == ctx->capacity) {
      size_t capacity = ctx->capacity ? ctx->capacity * 2 : 16;
      if (capacity < ctx->capacity || capacity > SIZE_MAX / sizeof(TuningConfig))
        strictFail(ctx, "config too large");
      TuningConfig* p = (TuningConfig*)realloc(ctx->configs, capacity * sizeof(*p));
      if (!p) strictFail(ctx, "cannot allocate configuration array");
      ctx->configs = p;
      ctx->capacity = capacity;
    }
    ctx->configs[ctx->count++] = c;
    logInfo(ctx, "TUNER/Strict: Loaded config: %s [%zu-%zu] %s/%s channels=%d nodes=%d ranks=%d pipeOps=%d regBuff=%d",
            collName(c.coll), c.minBytes, c.maxBytes, algoName(c.algo), protoName(c.proto),
            c.channels, c.nodes, c.ranks, c.pipeOps, c.regBuff);
  }
  if (ferror(fp)) strictFail(ctx, "error reading config '%s'", filename);
  fclose(fp);
  if (!ctx->count) strictFail(ctx, "no configurations found in '%s'", filename);
  logInfo(ctx, "TUNER/Strict: Loaded %zu configurations from %s", ctx->count, filename);
}

static const TuningConfig* matchConfig(TunerContext* ctx, ncclFunc_t coll,
                                        size_t bytes, int pipeOps, int regBuff) {
  const TuningConfig* found = NULL;
  for (size_t i = 0; i < ctx->count; ++i) {
    const TuningConfig* c = &ctx->configs[i];
    if (c->coll != coll || bytes < c->minBytes || bytes > c->maxBytes ||
        (c->nodes != -1 && (size_t)c->nodes != ctx->nNodes) ||
        (c->ranks != -1 && (size_t)c->ranks != ctx->nRanks) ||
        (pipeOps >= 0 && c->pipeOps != -1 && c->pipeOps != pipeOps) ||
        (regBuff >= 0 && c->regBuff != -1 && c->regBuff != regBuff))
      continue;
    if (found && (found->algo != c->algo || found->proto != c->proto ||
                  found->channels != c->channels))
      strictFail(ctx, "ambiguous matching configurations: lines %u and %u for %s %zu bytes",
                 found->line, c->line, collName(coll), bytes);
    found = c;
  }
  return found;
}

static unsigned bitFor(ncclFunc_t coll) {
  int i = (int)coll;
  return i >= 0 && i < 5 ? (1u << i) : 0u;
}

__hidden ncclResult_t pluginInit(void** context, uint64_t commId, size_t nRanks,
                                size_t nNodes, ncclDebugLogger_t logger,
                                ncclNvlDomainInfo_v5_t* nvlInfo,
                                ncclTunerConstants_v5_t* constants) {
  (void)nvlInfo;
  (void)constants;
  if (!context) return ncclInternalError;
  TunerContext* ctx = (TunerContext*)calloc(1, sizeof(TunerContext));
  if (!ctx) strictFail(NULL, "unable to allocate tuner context");
  ctx->nNodes = nNodes;
  ctx->nRanks = nRanks;
  ctx->commId = commId;
  ctx->logFunction = logger;
  const char* name = getenv("NCCL_TUNER_CONFIG_FILE");
  if (!name || !*name) name = "nccl_tuner.conf";
  logInfo(ctx, "TUNER/Strict: Initializing %zu nodes %zu ranks; config=%s", nNodes, nRanks, name);
  loadConfig(ctx, name);
  *context = ctx;
  return ncclSuccess;
}

__hidden ncclResult_t pluginGetCollInfo(void* context, ncclFunc_t collType,
                                       size_t nBytes, int numPipeOps,
                                       float** collCostTable, int numAlgo,
                                       int numProto, int regBuff,
                                       int* nChannels) {
  /* Sample immediately at callback entry, before any tuning work or logging. */
  const uint64_t timestampUs = inspectorCompatibleTimestampUs();
  TunerContext* ctx = (TunerContext*)context;
  if (!ctx || !collCostTable || !nChannels) strictFail(ctx, "invalid getCollInfo callback arguments");
  const uint64_t sequence = __atomic_add_fetch(&ctx->getCollInfoSequence, 1, __ATOMIC_RELAXED);
  /* No tuning of Send/Recv; the callback normally handles collectives only. */
  if (!bitFor(collType)) {
    logCollInfoCall(ctx, timestampUs, sequence, "UNSUPPORTED", collType,
                    nBytes, numPipeOps, regBuff, NULL, *nChannels);
    return ncclSuccess;
  }
  const TuningConfig* config = matchConfig(ctx, collType, nBytes, numPipeOps, regBuff);
  if (!config) {
    /* Not a targeted operation. Leave NCCL's candidate costs and channel count
       completely unchanged; exclude it from finalization's strict accounting. */
    logCollInfoCall(ctx, timestampUs, sequence, "DEFAULT", collType,
                    nBytes, numPipeOps, regBuff, NULL, *nChannels);
    if (!(__atomic_fetch_or(&ctx->loggedDefault, bitFor(collType), __ATOMIC_RELAXED) & bitFor(collType)))
      logInfo(ctx, "TUNER/Strict: DEFAULT %s bytes=%zu nodes=%zu ranks=%zu pipeOps=%d regBuff=%d (first occurrence of collective)",
              collName(collType), nBytes, ctx->nNodes, ctx->nRanks, numPipeOps, regBuff);
    return ncclSuccess;
  }
  /* Strict accounting applies only to requests with an explicit match. */
  __atomic_fetch_or(&ctx->seenCostCalls, bitFor(collType), __ATOMIC_RELAXED);

  if (config->algo >= numAlgo || config->proto >= numProto ||
      config->algo < 0 || config->proto < 0 || numProto != NCCL_NUM_PROTOCOLS)
    strictFail(ctx, "requested %s/%s is outside NCCL cost table (%d algorithms, %d protocols)",
               algoName(config->algo), protoName(config->proto), numAlgo, numProto);

  float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;
  float oldCost = table[config->algo][config->proto];
  if (oldCost == NCCL_ALGO_PROTO_IGNORE) {
    /* Important: NCCL 2.31 may invoke tuning on a symmetric-only mask first,
       then invoke a separate general-kernel tuning pass with the same bytes.
       Failing here would incorrectly reject configurations that ARE available
       in the subsequent general tuning pass. Leave this table untouched and
       verify eventual selection with getChunkSize and Inspector output. */
    logCollInfoCall(ctx, timestampUs, sequence, "DEFER", collType,
                    nBytes, numPipeOps, regBuff, config, *nChannels);
    if (!(__atomic_fetch_or(&ctx->loggedDeferred, bitFor(collType), __ATOMIC_RELAXED) & bitFor(collType)))
      logInfo(ctx, "TUNER/Strict: DEFER %s bytes=%zu %s/%s not in this candidate subset (IGNORE); awaiting other tuning passes",
              collName(collType), nBytes, algoName(config->algo), protoName(config->proto));
    return ncclSuccess;
  }
  __atomic_fetch_or(&ctx->seenEligibleCostCalls, bitFor(collType), __ATOMIC_RELAXED);

  /* Only modify eligible candidates. Never resurrect an ignored pair. */
  for (int algo = 0; algo < numAlgo; ++algo)
    for (int proto = 0; proto < numProto; ++proto)
      if (table[algo][proto] != NCCL_ALGO_PROTO_IGNORE)
        table[algo][proto] = OTHER_COST;
  table[config->algo][config->proto] = DESIRED_COST;
  if (config->channels != -1) *nChannels = config->channels;

  logCollInfoCall(ctx, timestampUs, sequence, "COST_FORCED", collType,
                  nBytes, numPipeOps, regBuff, config, *nChannels);
  if (!(__atomic_fetch_or(&ctx->loggedForced, bitFor(collType), __ATOMIC_RELAXED) & bitFor(collType)))
    logInfo(ctx, "TUNER/Strict: COST_FORCED %s bytes=%zu algo=%s proto=%s channels=%d oldCost=%g (first occurrence)",
            collName(collType), nBytes, algoName(config->algo), protoName(config->proto),
            config->channels, (double)oldCost);
  return ncclSuccess;
}

/* A chunk callback may describe a per-channel slice, not the original
 * collective, and does not expose numPipeOps or regBuff. Only enforce a
 * topology-specific pair here if it is unambiguous for ALL message sizes
 * and callback conditions. Leave chunkSize untouched. Other rules are
 * validated externally against completed collective records. */
static const TuningConfig* uniformConfig(TunerContext* ctx, ncclFunc_t coll) {
  const TuningConfig* full = NULL;
  for (size_t i = 0; i < ctx->count; ++i) {
    const TuningConfig* c = &ctx->configs[i];
    if (c->coll != coll ||
        (c->nodes != -1 && (size_t)c->nodes != ctx->nNodes) ||
        (c->ranks != -1 && (size_t)c->ranks != ctx->nRanks)) continue;
    if (c->minBytes == 0 && c->maxBytes == SIZE_MAX &&
        c->pipeOps == -1 && c->regBuff == -1) full = c;
  }
  if (!full) return NULL;
  for (size_t i = 0; i < ctx->count; ++i) {
    const TuningConfig* c = &ctx->configs[i];
    if (c->coll != coll ||
        (c->nodes != -1 && (size_t)c->nodes != ctx->nNodes) ||
        (c->ranks != -1 && (size_t)c->ranks != ctx->nRanks)) continue;
    if (c->algo != full->algo || c->proto != full->proto) return NULL;
  }
  return full;
}

__hidden ncclResult_t pluginGetChunkSize(void* context, ncclFunc_t collType,
                                        size_t nBytes, int algo, int proto,
                                        int nChannels, size_t* chunkSize) {
  TunerContext* ctx = (TunerContext*)context;
  if (!ctx || !chunkSize) strictFail(ctx, "invalid getChunkSize arguments");
  const TuningConfig* config = uniformConfig(ctx, collType);
  if (config && (algo != config->algo || proto != config->proto)) {
    strictFail(ctx, "getChunkSize mismatch commId=%" PRIu64
               " coll=%s sliceBytes=%zu requested=%s/%s actual=%s/%s",
               ctx->commId, collName(collType), nBytes,
               algoName(config->algo), protoName(config->proto),
               algoName(algo), protoName(proto));
  }
  /* nChannels may be 1 for a slice of a multi-channel collective. */
  (void)nChannels;
  return ncclSuccess;
}

__hidden ncclResult_t pluginFinalize(void* context) {
  TunerContext* ctx = (TunerContext*)context;
  if (!ctx) return ncclSuccess;
  unsigned seen = __atomic_load_n(&ctx->seenCostCalls, __ATOMIC_RELAXED);
  unsigned available = __atomic_load_n(&ctx->seenEligibleCostCalls, __ATOMIC_RELAXED);
  if ((seen & ~available) != 0)
    strictFail(ctx, "some requested collectives never had the configured algorithm/protocol in any observed candidate table (seen=0x%x eligible=0x%x)", seen, available);
  logInfo(ctx, "TUNER/Strict: finalized; seen=0x%x eligible=0x%x (selection verification is external)", seen, available);
  free(ctx->configs);
  free(ctx);
  return ncclSuccess;
}

/* V5 has no chunk callback; external validation is required for both. */
const ncclTuner_v6_t ncclTunerPlugin_v6 = {
  .name = "StrictExample",
  .init = pluginInit,
  .getCollInfo = pluginGetCollInfo,
  .getChunkSize = pluginGetChunkSize,
  .finalize = pluginFinalize
};

const ncclTuner_v5_t ncclTunerPlugin_v5 = {
  .name = "StrictExample",
  .init = pluginInit,
  .getCollInfo = pluginGetCollInfo,
  .finalize = pluginFinalize
};
