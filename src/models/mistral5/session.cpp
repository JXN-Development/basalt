// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

int Session::prefill_beside_rows() const {
    return prompt_beside_limit(m_.prompt_beside_ok(), m_.experts()->off_card());
}

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim,
                              2 * (int64_t) g.n_embd});   // the MTP block's concatenated input too
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
// `batch`: a batch window's (every row on the window kernels, the attention a segment of at most kRows rows at a time);
// otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp).
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false, bool reuse = false) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    // Prompt chunks finish the routed branch before the mixer and the shared MLP. Window branches can overlap.
    const bool chunk = R > kRows && !batch;
    w.prompt = chunk;
    // Count disjoint buffers for the tier's placement budget. Reuse their space only when laying out a prompt:
    // shrinking the budget itself would change which experts decode on the CPU after the prompt.
    const bool share = chunk && reuse;
    const int64_t hidden = R * E;
    const size_t proj = (size_t) R * proj_width(g) * sizeof(float);
    const size_t planes = chunk ? ExpertBufs::hidden_bytes(g, R) : 0;
    // A block uses either DeltaProduct or sparse attention.
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    const int64_t out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    // The expert outputs, sparse attention outputs and final rows are live at different times.
    // Only the convolution needs the whole projection at once.
    const int64_t conv = (int64_t) R * g.gdp.conv_cols(), pairs = P * g.n_latent;
    const int64_t prefix = std::max(att + (int64_t) 2 * R * g.head_dim, 2 * hidden);
    const int64_t front = std::max((int64_t) ((planes + 255) / 256 * 64), prefix);
    const int64_t tail = std::max({att, pairs, hidden});
    const bool split = share && front % 64 == 0 && front + tail <= (int64_t) (proj / sizeof(float));
    // The router and MLP finish reading their inputs before their products write the hidden planes.
    // Keep xr beyond QKV and the MTP concat, before the final rows. The two indexer buffers then share xa.
    const bool pack = split && prefix % 64 == 0 && prefix + hidden <= front && out % 64 == 0 && 2 * out <= hidden;
    // Once the experts have been combined their rows can hold the update. Keep it past both
    // the sparse attention output and the final rows, which can be live with the update.
    const int64_t offset = std::max(att, hidden), history = g.gdp.history_floats(R);
    const int64_t records = (int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n());
    const bool overlay = split && offset % 64 == 0 && offset + hidden <= tail && (hidden - records) % 64 == 0 &&
                         std::max({history, out, hidden / 2}) + records <= hidden;
    w.xa = f(hidden), w.xr = pack ? nullptr : f(hidden);
    if (!share) w.xf = f(hidden);
    w.upd = overlay ? nullptr : f(hidden), w.routed = f(hidden);
    auto temp = [&](int64_t n, float* reuse_row) { return share && n <= hidden ? reuse_row : f(n); };
    if (!share) w.hn = f(hidden);
    w.proj = (float*) a(std::max(proj, planes));
    if (pack && w.proj) w.xr = w.proj + prefix;
    if (share) w.xf = w.xr;
    // The last read of xa is the decay projection. The convolution history dies before the scan writes go.
    if (split) w.conv = temp(history, w.xa);
    else w.conv = f(share ? std::max(history, tail) : std::max(conv, chunk ? att : 0));
    float* scratch = split && w.proj ? w.proj + front : w.conv;
    if (share) w.hn = scratch;
    if (overlay && scratch) w.upd = scratch + offset;
    // Keep the decay records past the BF16 input in the first half of xa, the history and the scan output.
    // The MXFP8 input in the second half is dead by the time the decay product writes its records.
    w.ab = overlay && w.xa ? w.xa + (hidden - records) : temp(records, w.upd);
    w.go = temp(out, w.xa);
    w.xln = share ? w.xr : f(hidden);
    w.iq = chunk ? w.go : f(idx), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = chunk ? (pack && w.xa ? w.xa + out : temp(out, w.xr)) : f(idx);
    w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = chunk ? scratch : f(att);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t RW = batch ? R : std::min(R, kRows);   // a window's rows
    w.ffh = f(RW * wide);
    w.xq = a(q8_bytes(RW, wide));
    w.xp = batch && R > kRows ? a(bk::native_mxfp8_packed_bytes((int) ((wide + 127) / 128 * 128), R)) : nullptr;
    // The router and latent projection finish before the expert rows arrive. If those rows
    // cover the update, combine into the spent router input instead.
    const int64_t logits = (int64_t) R * g.n_expert, latent = (int64_t) R * g.n_latent;
    const bool fit = share && logits + latent <= hidden && logits % 64 == 0;
    w.rlog = fit ? w.upd : f(logits), w.rw = f(P);
    w.lat = fit ? (w.upd ? w.upd + logits : nullptr) : f(latent);
    w.latn = overlay && fit ? w.xr : share ? w.lat : f(latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.exq = a(q8_bytes(R, g.n_latent));
    w.ex_ptr = (unsigned long long*) a((size_t) P * 8);
    w.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
    w.ex_ng = (int32_t*) a(4);
    w.ex_dst = (int32_t*) a((size_t) P * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4);
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        w.ex_scr = a(bk::native_expert_scratch_bytes(L, RW * g.n_used));   // a window's
    }
    w.ex_rows = share ? scratch : f(pairs);
    // a window's passes are its rows; a prompt slice's as many rows as 64 MiB of scores hold (up to 1,024)
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, chunk ? (int64_t) 1 << 24 : 0);
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    w.scores = temp(w.score_cap, w.upd);
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = a(attn_scratch_bytes(batch ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context));   // windows only: a chunk's rows take sdsa_attend_rows
    w.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(batch ? R : w.pass, g.top_k, context), 256));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

// A session's per-position cells, side by side in one range of its KV pool (core::PooledKv::add_cells): each sparse
// attention layer's key/value row and indexer key, then the MTP block's.
std::vector<uint64_t> cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

// A session's own state, one fixed region of its KV pool (core::PooledKv::add_fixed), backed with its first position: the
// DeltaProduct states and records, its window's logits and final states, its picks, its drafter's own rows.
struct Own {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

template <class A>
void lay_own(Own& o, const Geometry& g, int rows, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * rows * cc), o.rec_conv = f((int64_t) ng * rows * cc), o.rec_ab = f((int64_t) ng * rows * ab);
    o.logits = f((int64_t) rows * g.n_vocab);
    o.h_last = f((rows + 1) * E);   // the previous state followed by the window, contiguous for MTP history
    o.pick = (int32_t*) a(4 * 2 * rows);
}

// A bump allocator over a region (null: counting only), 256-byte aligned pieces.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// The MTP chain's scratch (one row), shared by the sessions.
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E), d.logits = f(g.n_vocab);
    d.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
    d.screen = a(bk::mx_screen_scratch_bytes(g.n_vocab));
}
// ... and each session's own: its chain's positions and tokens, its picks' log probabilities.
template <class A>
void lay_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}
// The bytes of a session's fixed region.
uint64_t fixed_bytes(const Geometry& g, bool mtp, int rows) {
    Bump b;
    Own o;
    lay_own(o, g, rows, b);
    if (mtp) {
        Drafts d;
        lay_draft_own(d, b);
    }
    return b.at;
}

size_t lp_floats(const Geometry& g, int rows) {
    return bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride;
}

}  // namespace

uint64_t prompt_work_bytes(const Geometry& g, int R, int64_t context, bool share) {
    Work w;
    uint64_t sum = 0;
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
        return nullptr;
    }, false, share);
    return sum;
}

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers& bufs) {
    bool ok = true;
    lay_work(w, g, R, context, [&](size_t b) { return bufs.take(b, ok); }, false, true);
    // PromptPath::alloc_all distinguishes a recoverable allocation failure from other CUDA errors.
    return ok;
}

uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    for (const uint64_t b : cell_sizes(g, kv, mtp)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t slot_bytes(const Geometry& g, bool mtp, int rows) {
    return fixed_bytes(g, mtp, rows) + kSlotGraphs;   // and its windows' graphs
}

// The batched drafter's rows (BatchScratch::dr), `rows` at most.
template <class A>
void lay_batch_drafts(BatchScratch& b, const Geometry& g, int rows, A&& a) {
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    b.dr.io = (int32_t*) a((size_t) (2 * kMaxDrafts + 1) * rows * 4);
    b.dr.hin = f(rows * E), b.dr.cat = f(rows * 2 * E), b.dr.x = f(rows * E), b.dr.res = f(rows * E);
    b.dr.lp = f((int64_t) kMaxDrafts * rows * bk::kLogprobStride);
    b.dr.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(rows, g.n_vocab));
}

// The batch's row tables: each sparse attention layer's (and the MTP block's) cache of every row.
template <class A>
void lay_row_kv(BatchScratch& b, const Geometry& g, A&& a) {
    b.row_kv = (const uint8_t**) a((size_t) (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*));
    b.row_idx = (const uint8_t**) a((size_t) (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*));
    b.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    b.sseg = (SdsaSeg*) a((size_t) bk::kWindowSegsMax * sizeof(SdsaSeg));
    b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
    b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
}

uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);   // a session window's
    Drafts d;
    lay_drafts(d, g, context, count);
    count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        lay_batch_drafts(b, g, rows, count);
        lay_row_kv(b, g, count);
    }
    return sum + PromptPath::bytes(g, context) + (rows > 0 ? 256ull << 20 : 0);   // and the batch windows' graphs
}

uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        if (mtp) {
            BatchScratch b;
            lay_batch_drafts(b, g, rows, count);
        }
        BatchScratch b;
        lay_row_kv(b, g, count);
    }
    return sum;
}

BatchScratch::~BatchScratch() {
    for (cudaEvent_t& e : stage_ev)
        if (e) cudaEventDestroy(e);
    shared.graphs.clear();
    for (void* p : bufs) cudaFree(p);
    if (io_h) cudaFreeHost(io_h);
    if (dr.io_h) cudaFreeHost(dr.io_h);
    if (row_kv_h) cudaFreeHost(row_kv_h);
    if (row_idx_h) cudaFreeHost(row_idx_h);
    if (gseg_h) cudaFreeHost(gseg_h);
    if (sseg_h) cudaFreeHost(sseg_h);
    if (picks_h) cudaFreeHost(picks_h);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp, std::string& err) {
    b.shared.set_slots(slots);
    bool ok = true;
    const auto a = [&](size_t n) { return core::device_take(b.bufs, n, ok); };
    lay_work(b.solo, g, verify_rows, context, a, true);
    if (mtp) lay_drafts(b.draft, g, context, a);
    b.lp = (float*) a(lp_floats(g, verify_rows) * 4);
    if (ok && rows > 0) {
        lay_work(b.w, g, rows, context, a, true);
        b.logits = (float*) a((size_t) rows * g.n_vocab * 4);
        if (mtp) lay_batch_drafts(b, g, rows, a);
        lay_row_kv(b, g, a);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
    }
    if (rows <= 0) return true;
    for (cudaEvent_t& e : b.stage_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (cudaHostAlloc((void**) &b.io_h, (size_t) kStage * 2 * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.io_h = nullptr;
        err = "cannot pin the batch window's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &b.gseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg), cudaHostAllocDefault) != cudaSuccess) {
        b.gseg_h = nullptr;
        err = "cannot pin the batch's segment tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.sseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(SdsaSeg), cudaHostAllocDefault) != cudaSuccess) {
        b.sseg_h = nullptr;
        err = "cannot pin the batch's sparse attention segment tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.row_kv_h, (size_t) kStage * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*), cudaHostAllocDefault) !=
        cudaSuccess) {
        b.row_kv_h = nullptr;
        err = "cannot pin the batch's row tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.row_idx_h, (size_t) kStage * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*),
                      cudaHostAllocDefault) != cudaSuccess) {
        b.row_idx_h = nullptr;
        err = "cannot pin the batch's indexer row tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.picks_h, (size_t) kBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        b.picks_h = nullptr;
        err = "cannot pin the batch's picks";
        return false;
    }
    if (mtp && cudaHostAlloc((void**) &b.dr.io_h, (size_t) (2 * kMaxDrafts + 1) * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.dr.io_h = nullptr;
        err = "cannot pin the batched drafter's staging";
        return false;
    }
    return true;
}

// The sessions' one stream, the prompt path and the batch window's scratch.
bool Mistral5Model::shared_init(std::string& err) {
    int prio_least = 0, prio_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    // On one card let the mixer's short kernels run between waves of the routed products.
    // A peer tier keeps the side stream at high priority for its handoffs.
    const bool peer = experts_->peer();
    if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, peer ? 0 : prio_greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, peer ? prio_greatest : 0) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create an event";
        return false;
    }
    prompt_ = std::make_unique<PromptPath>(*this);
    if (!prompt_->init(err)) return false;
    batch_ = std::make_unique<BatchScratch>();
    return batch_init(*batch_, geo(), batch_rows_, verify_rows_, ctx_, slots_, mtp_, err);
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    pk_.trim(0, m_.kv_pool());
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

bool Session::init(std::string& err) {
    stream_ = m_.stream();   // every session's: a slot's work never runs beside another's on the shared buffers
    side_ = m_.side(), fork_ev_ = m_.fork_ev(), join_ev_ = m_.join_ev();
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    w_ = m_.batch().solo;
    // the cells: every cache's of a position side by side in one range of the pool, backed as the conversation grows
    const bool mtp = m_.mtp() != nullptr;
    std::vector<void*> at;
    cs_ = pk_.add_cells(cell_sizes(g_, m_.kv_fmt(), mtp), m_.context(), at, err);
    if (cs_ == 0) return false;
    cells_ = (uint8_t*) *std::min_element(at.begin(), at.end());
    caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
    for (size_t i = 0; i < caches_.size(); ++i)
        caches_[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs_};
    if (mtp) mtp_cache_ = SdsaCache{(uint8_t*) at[2 * caches_.size()], (uint8_t*) at[2 * caches_.size() + 1], KvFmt::Bf16, cs_};
    // the state: one fixed region, backed with the first position (its pages zeroed; settle(0) clears the states)
    uint8_t* fixed = (uint8_t*) pk_.add_fixed(fixed_bytes(g_, mtp, w_.R), err);
    if (!fixed) return false;
    Bump b{fixed, 0};
    Own o;
    lay_own(o, g_, w_.R, b);
    if (mtp) {
        const Drafts& d = m_.batch().draft;
        ds_.w = d.w, ds_.hin = d.hin, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.logits = d.logits, ds_.lp_scr = d.lp_scr, ds_.screen = d.screen;
        lay_draft_own(ds_, b);
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, lp_ = m_.batch().lp, h_last_ = o.h_last, tap_ = h_last_ + g_.n_embd, pick_ = o.pick;
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 2 * w_.R * 4 + 32 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * w_.R;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return alloc(bytes, k);
    });
    prompt_ = &m_.prompt();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The last window's first `kept` rows into the kept DeltaProduct states, and the MTP block's caches of the positions
// whose next token is now known.
bool Session::commit_kept(int kept, std::string& err) {
    if (kept < 0 || kept > win_rows_) {
        err = "position " + std::to_string((long long) (win_pos_ + kept)) + " is not reachable from the last window";
        return false;
    }
    if (kept == 0) {   // the window was not kept: discard it and keep the state it started from
        win_rows_ = 0;
        return true;
    }
    const int n = kept;
    const bool full = n == win_rows_;
    try {
        m_.experts()->settle_rows(win_row0_, n);
        const GdpShape& gs = g_.gdp;
        const int64_t cc = gs.conv_cols();
        const int stride = win_rows_ > kRows ? kSoloRows : kRows;
        if (full) {
            cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
        } else if (stride > kRows) {
            const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
            for (int l = 0; l < g_.gdp_layers(); ++l) {
                const size_t first = (size_t) l * stride;
                gdp_commit(rec_conv_ + first * cc, rec_ab_ + first * gs.heads * (1 + gs.n), gs_ + l * sf, 1, n, gs, stream_);
            }
        } else {
            gdp_commit(rec_conv_, rec_ab_, gs_, g_.gdp_layers(), n, gs, stream_);
        }
        gdp_conv_commit(rec_in_, cc, (int64_t) stride * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
        if (m_.mtp()) {
            // A settle on the beside prompt stream owns the prompt path's work, never the decode windows' shared solo work.
            Work& w = stream_ == m_.prompt().beside_stream() ? m_.prompt().work() : w_;
            const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
            if (from < to) {
                const size_t first = (size_t) (from + 1 - win_pos_);
                const float* h = h_last_ + first * g_.n_embd;
                if (!mtp_history(w, from, (int) (to - from), win_tok_.data() + first, h, err)) return false;
            }
            cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice,
                            stream_);
            mtp_next_ = to;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    win_pos_ += n;
    win_rows_ = 0;
    return true;
}

bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {   // a new conversation
        win_rows_ = 0;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
        cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 0 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    return commit_kept((int) kept, err);
}

// The batch sessions' kept rows: MTP history in one pass on the shared scratch, one segmented scan per DeltaProduct
// layer for the partial keeps, one convolution commit launch. Each session's own records and states stay its own.
bool Session::commit_kept_batch(Session* const* ss, const int* kept, int n, std::string& err) {
    struct Info {
        Session* s = nullptr;
        int kept = 0, hist_rows = 0, row0 = 0;
        int64_t from = 0, to = 0;
        bool full = false;
    };
    std::vector<Info> inf((size_t) n);
    int total = 0, n_partial = 0, n_keep = 0;
    for (int i = 0; i < n; ++i) {
        Info& f = inf[(size_t) i];
        f.s = ss[i];
        f.kept = kept[i];
        if (f.kept <= 0) continue;
        f.full = f.kept == f.s->win_rows_;
        if (!f.full) ++n_partial;
        ++n_keep;
        if (m_.mtp()) {
            f.from = std::max(f.s->mtp_next_, f.s->win_pos_ - 1);
            f.to = f.s->win_pos_ + f.kept - 1;
            if (f.from < f.to) {
                f.hist_rows = (int) (f.to - f.from);
                if (total + f.hist_rows > m_.batch_rows()) {
                    err = "the kept rows do not fit the batch scratch";
                    return false;
                }
                f.row0 = total;
                total += f.hist_rows;
            }
        }
    }
    if (n_keep > basalt::kernels::kWindowSegsMax) {
        err = "more kept windows than a batch table holds";
        return false;
    }
    for (int i = 0; i < n; ++i)
        if (inf[(size_t) i].kept > 0) m_.experts()->settle_rows(inf[(size_t) i].s->win_row0_, inf[(size_t) i].kept);
    if (n_keep == 0) {
        for (int i = 0; i < n; ++i) ss[i]->win_rows_ = 0;
        return true;
    }
    BatchScratch& b = m_.batch();
    const auto fail_cuda = [&](std::string& e, const char* what) {
        const cudaError_t ce = cudaGetLastError();
        e = std::string(what) + ": " + cudaGetErrorString(ce);
        segs_.clear();
        return false;
    };
    segs_.clear();
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    const int E = g_.n_embd;
    if (total > 0) {
        int32_t* io = b.io_h + (size_t) slot * 2 * b.w.R;
        for (const Info& f : inf) {
            if (f.hist_rows == 0) continue;
            for (int r = 0; r < f.hist_rows; ++r) {
                const int64_t at = f.from + r;
                const int64_t ti = at + 1 - f.s->win_pos_;
                if (ti < 0 || ti >= (int64_t) f.s->win_tok_.size()) {
                    err = "the kept rows are not in the last window";
                    segs_.clear();
                    return false;
                }
                io[(size_t) f.row0 + r] = f.s->win_tok_[(size_t) ti];
                io[(size_t) b.w.R + f.row0 + r] = (int32_t) at;
            }
            segs_.push_back({f.s, f.row0, f.hist_rows, f.from, 0});
        }
        if (cudaMemcpy2DAsync(b.w.io, (size_t) b.w.R * 4, io, (size_t) b.w.R * 4, (size_t) total * 4, 2,
                              cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail_cuda(err, "staging the MTP history rows");
        stage_row_kv(slot, true, total);
    }
    GdpSeg* gs = b.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
    int gidx = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (const Info& f : inf) {
            if (f.kept <= 0 || f.full != (pass == 1)) continue;
            gs[gidx++] = GdpSeg{f.s->gconv_, f.s->rec_in_, f.s->rec_conv_, f.s->rec_ab_, f.s->gs_, f.s->gs_, 0, f.kept};
        }
    if (cudaMemcpyAsync(b.gseg, gs, (size_t) n_keep * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return fail_cuda(err, "staging the settle's segments");
    cudaEventRecord(b.stage_ev[slot], stream_);
    for (const Info& f : inf) {
        if (f.hist_rows == 0) continue;
        Session* s = f.s;
        float* dst = b.w.xa + (size_t) f.row0 * E;
        if (f.from == s->win_pos_ - 1) {
            if (cudaMemcpyAsync(dst, s->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail_cuda(err, "staging the MTP history state");
            if (f.hist_rows > 1 &&
                cudaMemcpyAsync(dst + E, s->tap_, (size_t) (f.hist_rows - 1) * E * 4, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail_cuda(err, "staging the MTP history state");
        } else if (cudaMemcpyAsync(dst, s->tap_ + (size_t) (f.from - s->win_pos_) * E, (size_t) f.hist_rows * E * 4,
                                   cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            return fail_cuda(err, "staging the MTP history state");
        }
    }
    try {
        if (total > 0 && !mtp_history_rows(b.w, total, kMtpState, err)) {
            segs_.clear();
            return false;
        }
        if (n_partial > 0) {
            const GdpShape& gsh = g_.gdp;
            const int64_t cc = gsh.conv_cols(), abw = (int64_t) gsh.heads * (1 + gsh.n);
            const size_t sf = (size_t) gsh.heads * kGdpV * kGdpK;
            for (const BlockWeights& blk : m_.blocks())
                if (blk.b.kind == Kind::Gdp) {
                    const GdpOff off{0, (int64_t) blk.state * kRows * cc, (int64_t) blk.state * kRows * abw,
                                     (int64_t) blk.state * sf};
                    gdp_scan_segs(abw, gsh, nullptr, b.gseg, n_partial, off, stream_);
                }
        }
        const GdpShape& gsh = g_.gdp;
        gdp_conv_commit_segs(b.gseg, n_keep, g_.gdp_layers(), (int64_t) kRows * gsh.conv_cols(), gsh, stream_);
        if (m_.mtp()) {
            for (const Info& f : inf) {
                if (f.kept <= 0) continue;
                if (cudaMemcpyAsync(f.s->h_last_, f.s->tap_ + (size_t) (f.kept - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice,
                                    stream_) != cudaSuccess)
                    return fail_cuda(err, "updating the MTP state");
                f.s->mtp_next_ = f.to;
            }
        }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            err = cudaGetErrorString(ce);
            segs_.clear();
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        segs_.clear();
        return false;
    }
    segs_.clear();
    for (int i = 0; i < n; ++i) {
        Session* s = ss[i];
        if (kept[i] > 0) {
            if (inf[(size_t) i].full) {
                std::swap(s->gs_, s->gs_win_);
                s->gs_swapped_ = !s->gs_swapped_;
            }
            s->win_pos_ += kept[i];
        }
        s->win_rows_ = 0;
    }
    return true;
}

model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (n <= 0) return {};
    std::vector<Session*> ss((size_t) n);
    for (int i = 0; i < n; ++i) {
        Session* s = dynamic_cast<Session*>(sessions[i]);
        if (!s || &s->m_ != &m_) return {model::Status::Error, "mistral5: the rows of a session of another model"};
        if (kept[i] < 0 || (s->win_rows_ == 0 ? kept[i] != 0 : kept[i] > s->win_rows_))
            return {model::Status::Error, "mistral5: a window does not hold the rows it keeps"};
        ss[(size_t) i] = s;
    }
    std::string err;
    if (n == 1 || m_.batch_rows() <= 0) {
        for (int i = 0; i < n; ++i)
            if (!ss[(size_t) i]->commit_kept(kept[i], err)) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    if (!commit_kept_batch(ss.data(), kept, n, err)) return {model::Status::Error, "mistral5: " + err};
    return {};
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::mistral5
