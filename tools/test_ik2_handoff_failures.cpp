// Types and fake CUDA for test_ik2_handoff_failures.py. No production algorithms here.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

static int new_calls, new_fail, heap_live, cuda_calls, cuda_fail;
void* operator new(size_t n) {
    if (++new_calls == new_fail) throw std::bad_alloc();
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    ++heap_live;
    return p;
}
void operator delete(void* p) noexcept { if (p) { --heap_live; std::free(p); } }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)

struct Allocation { void* p; size_t n; bool host; };
static Allocation allocations[256];
static int live(bool host) {
    int n = 0;
    for (auto a : allocations) if (a.p && a.host == host) ++n;
    return n;
}
static bool fault() { return ++cuda_calls == cuda_fail; }
static int allocate(void** p, size_t n, bool host) {
    *p = nullptr;
    if (fault()) return 1;
    for (auto& a : allocations) if (!a.p) {
        a = {std::malloc(n ? n : 1), n, host};
        CHECK(a.p);
        *p = a.p;
        return 0;
    }
    std::abort();
}
static int release(void* p, bool host) {
    if (!p) return 0;
    for (auto& a : allocations) if (a.p == p) {
        CHECK(a.host == host);
        std::free(a.p); a.p = nullptr; return 0;
    }
    CHECK(false); // double free or wrong allocator
    return 1;
}
constexpr int cudaSuccess = 0, cudaHostAllocPortable = 1;
constexpr int cudaMemcpyDeviceToHost = 1, cudaMemcpyHostToDevice = 2;
using cudaStream_t = int;
using cudaError_t = int;
static const char* cudaGetErrorString(cudaError_t) { return "fake CUDA failure"; }
static int cudaHostAlloc(void** p, size_t n, int) { return allocate(p, n, true); }
static int cudaMalloc(void** p, size_t n) { return allocate(p, n, false); }
static int cudaFree(void* p) { return release(p, false); }
static int cudaFreeHost(void* p) { return release(p, true); }
static int cudaStreamSynchronize(int) { return fault() ? 1 : 0; }
static int cudaGraphExecDestroy(void*) { return 0; }
static int cudaGetLastError() { return 0; }
static int cudaMemcpy(void* dst, const void* src, size_t n, int) {
    if (fault()) return 1;
    CHECK(dst && src); std::memcpy(dst, src, n); return 0;
}
static int cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, int) {
    return cudaMemcpy(dst, src, n, kind);
}
static int cudaMemsetAsync(void* p, int value, size_t n, cudaStream_t) {
    if (fault()) return 1;
    CHECK(p); std::memset(p, value, n); return 0;
}
static void cu(int error, const char*) { if (error) throw std::runtime_error("fake CUDA failure"); }
#define CU(x) cu((x), #x)

auto constexpr kBlock = 8;
struct Drafter {
    int s = 0;
    std::vector<void*> mem;
    std::vector<size_t> mem_n;
    size_t vram = 0;
    int *h_out = nullptr, *par_h = nullptr;
    void* graph[2] = {reinterpret_cast<void*>(1), reinterpret_cast<void*>(2)};
    void* graph_anchor = nullptr;
    int graph_rows = 1, graph_vocab = 1;
    const int8_t* head_q8 = nullptr;
    const uint16_t* head_q8d = nullptr;
};
// PRODUCTION_STAGED
// PRODUCTION_DESTROY
// PRODUCTION_STAGE_OUT

static Drafter* make_drafter() {
    auto* d = new Drafter;
    for (size_t n : {size_t(7), size_t(13)}) {
        void* p = nullptr; CHECK(!cudaMalloc(&p, n));
        std::memset(p, int(n), n);
        d->mem.push_back(p); d->mem_n.push_back(n); d->vram += n;
    }
    CHECK(!cudaHostAlloc((void**) &d->h_out, 16, 0));
    CHECK(!cudaHostAlloc((void**) &d->par_h, 32, 0));
    return d;
}

static std::pair<int, int> stage_case(bool reuse, int fail_new, int fail_cuda) {
    int baseline = heap_live;
    auto* d = make_drafter();
    auto original = d->mem;
    Staged* s = reuse ? new Staged : nullptr;
    if (s) {
        // Force pinned-buffer growth as well as metadata growth on a reused shell.
        CHECK(!cudaHostAlloc((void**) &s->bytes, 3, 0)); s->bytes_n = 3;
    }
    new_calls = cuda_calls = 0; new_fail = fail_new; cuda_fail = fail_cuda;
    bool threw = false;
    try { s = stage_out(d, s); } catch (const std::exception&) { threw = true; }
    int nc = new_calls, cc = cuda_calls;
    new_fail = cuda_fail = 0;
    CHECK(threw == (fail_new != 0 || fail_cuda != 0));
    if (threw) {
        CHECK(d->mem == original && d->vram == 20);
        CHECK(d->h_out && d->par_h && d->graph[0] == reinterpret_cast<void*>(1));
        CHECK(live(false) == 2);
        if (s) CHECK(s->d == nullptr); // failed staging must never acquire caller's live drafter
        CHECK(live(true) == 2 + (s && s->bytes ? 1 : 0));
        destroy(d);
        if (s) destroy(s);
    } else {
        CHECK(s && s->d == d && d->mem.empty() && d->vram == 0);
        CHECK(!d->h_out && !d->par_h && !d->graph[0]);
        CHECK(live(false) == 0 && live(true) == 1);
        CHECK(s->sizes == std::vector<size_t>({7, 13}));
        for (size_t i = 0; i < 20; ++i) CHECK(s->bytes[i] == (i < 7 ? 7 : 13));
        destroy(s);
    }
    original.clear(); original.shrink_to_fit();
    CHECK(live(false) == 0 && live(true) == 0 && heap_live == baseline);
    return {nc, cc};
}

namespace ik2 { namespace draft {
constexpr int kBlock = ::kBlock;
using ::destroy;
static void set_head_q8(Drafter*, const int8_t*, const uint16_t*) {}
} }
namespace k {
struct OffStage { size_t sb = 0; int n = 0; uint8_t* data = nullptr; int* tag = nullptr; uint32_t* used = nullptr; int* hand = nullptr; };
}
constexpr int C = 3, KD = 2, chunk = 4, kOffWin = 2;
static int g_taps_ld, g_final_tap = 1;
static cudaStream_t g_s;
static float* g_taps;
static uint16_t* g_draft_head16;
static std::vector<uint16_t> g_head16_staged;
static bool g_off = true, g_off_draft, g_spec_dead;
static Staged* g_drafter_staged;
static struct { std::vector<k::OffStage> wstage; std::vector<int> pool; } g_offs;
static struct { int n_layer = 3; } c;
struct MockM {
    struct Verify { float* rec_old[4] = {}; float* rec_x[4] = {}; };
    struct Layer { size_t slot_bytes; };
    std::vector<Verify> V;
    std::vector<Layer> L;
    struct { const int8_t* q8 = nullptr; const uint16_t* q8d = nullptr; } out_w;
    MockM() { V.resize(2); L = {{5}, {9}, {5}}; }
} M;
static bool restore_buffers(Drafter*& drafter) {
    // PRODUCTION_RESTORE
    return true;
}

static int restore_case(int fail) {
    Drafter* d = make_drafter();
    g_drafter_staged = new Staged;
    CHECK(!cudaHostAlloc((void**) &g_drafter_staged->bytes, 20, 0));
    g_head16_staged = {11, 22, 33, 44};
    M.V.resize(2); M.L = {{5}, {9}, {5}}; g_offs.pool = {1};
    g_spec_dead = false;
    cuda_calls = 0; cuda_fail = fail;
    bool ok = restore_buffers(d);
    int calls = cuda_calls;
    cuda_fail = 0;
    CHECK(ok == (fail == 0));
    if (!ok) {
        CHECK(!d && !g_drafter_staged && g_spec_dead);
        CHECK(!g_taps && !g_draft_head16 && !g_off_draft && g_offs.wstage.empty());
        CHECK(g_head16_staged.empty());
        for (auto& v : M.V) for (int i = 0; i < 4; ++i) CHECK(!v.rec_old[i] && !v.rec_x[i]);
        CHECK(!live(false) && !live(true)); // target-only fallback, no drafter-owned allocations
    } else {
        CHECK(d && g_drafter_staged && !g_drafter_staged->d);
        CHECK(g_draft_head16 && g_draft_head16[2] == 33 && g_head16_staged.empty());
        CHECK(g_off_draft && g_offs.wstage.size() == 2);
        cudaFree(g_draft_head16); cudaFree(g_taps);
        for (auto& v : M.V) for (int i = 0; i < 4; ++i) { cudaFree(v.rec_old[i]); cudaFree(v.rec_x[i]); }
        for (auto st : g_offs.wstage) { cudaFree(st.data); cudaFree(st.tag); cudaFree(st.used); cudaFree(st.hand); }
        destroy(d); destroy(g_drafter_staged);
        g_drafter_staged = nullptr; g_offs.wstage.clear();
    }
    CHECK(!live(false) && !live(true));
    return calls;
}
int main(int argc, char** argv) {
    CHECK(argc == 2);
    if (!std::strcmp(argv[1], "restore")) {
        // (the no-fault run reports how many CUDA calls the transaction makes: fail each in turn)
        const int calls = restore_case(0);
        CHECK(calls > 0);
        for (int fail = 1; fail <= calls; ++fail) restore_case(fail);
    } else if (!std::strcmp(argv[1], "success")) {
        stage_case(false, 0, 0); stage_case(true, 0, 0);
    } else {
        bool reuse = !std::strcmp(argv[1], "reuse");
        auto counts = stage_case(reuse, 0, 0);
        for (int i = 1; i <= counts.first; ++i) stage_case(reuse, i, 0);
        for (int i = 1; i <= counts.second; ++i) stage_case(reuse, 0, i);
    }
}
