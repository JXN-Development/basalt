// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/beside.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>
#include <optional>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err,
                           bool read_only, bool beside) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if ((windows || tail) && beside) {
        err = "mistral5: a prompt piece beside decode windows ran as decode windows";
        return false;
    }
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err, read_only)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    int S = std::max(1, std::min(prompt_->pass_cap(), (rows + R - 1) / R));
    if (S > 1 && rows - (S - 1) * R <= kRows) --S;   // a window-sized tail uses the window kernels
    rows = std::min(rows, S * R);
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), at(s), stream_);
            if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n_of(s) * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else {
                embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            }
        }
        prompt_->start(stream_);
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, beside);
        bool stopped = false;
        constexpr int kPaceLayers = 4;
        const int nblocks = (int) m_.blocks().size();
        for (int bi = 0; S > 1 && bi < nblocks; ++bi) {
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            if (beside && bi % kPaceLayers == 0) {
                const int slice = bi / kPaceLayers;
                const int64_t cost = ((int64_t) rows * std::min(kPaceLayers, nblocks - bi) + nblocks - 1) / nblocks;
                if (slice >= 2 && model::beside_credit().load(std::memory_order_relaxed) < cost) prompt_->pace_wait(slice % 2);
                model::beside_take(cost);
            }
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi);
            }
            if (beside && (bi % kPaceLayers == kPaceLayers - 1 || bi + 1 == nblocks))
                prompt_->pace_mark((bi / kPaceLayers) % 2, stream_);
        }
        prompt_->hold(false);
        if (stopped) {
            cudaStreamSynchronize(stream_);
            prompt_->use(0);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp()) continue;
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1)   // the row before: its state is h_last_
                if (!mtp_history(w, p0 - 1, 1, next.data(), h_last_, err)) return false;
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode. A read beside the windows owns the path until its
// worker finishes; the windows leave it alone meanwhile.
bool Session::prompt_end(std::string& err) {
    if (m_.prompt_beside_in_use() || prompt_->read_only()) return true;
    return prompt_->end(stream_, err);
}

bool Session::release_prompt(std::string& err) {
    if (m_.prompt_beside_in_use()) return true;
    return prompt_->end(stream_, err);
}

bool Session::prefill_beside_ok(int rows) const { return m_.prompt_beside_ok() && m_.prompt().beside_fits(rows); }

bool Session::prefill_beside_begin(int rows) {
    if (!m_.prompt_beside_ok()) return false;
    if (m_.prompt().exclusive_open()) {
        std::string err;
        if (!m_.prompt().end(m_.stream(), err)) return false;
    }
    // the admission session's prior work on the shared model stream lands before the worker starts beside it
    if (cudaStreamSynchronize(m_.stream()) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!m_.prompt().begin_beside()) return false;
    const core::OnDevice on(m_.device());
    std::string err;
    if (!m_.prompt().prepare_read_only(m_.prompt().beside_stream(), rows, err)) {
        m_.prompt().end_beside();
        return false;
    }
    return true;
}

void Session::prefill_beside_end() {
    if (m_.prompt_beside_in_use()) m_.prompt().end_beside();
}

void Session::end_prompt() {
    if (m_.prompt_beside_in_use() || !prompt_) return;
    std::string err;
    if (!prompt_->end(stream_, err)) basalt::log::warn("basalt mistral5", "the prompt path: %s", err.c_str());
}

void Session::flush_draft_ctx() {
    if (!dctx_pending_) return;
    m_.draft_ctx(hist_.data(), (int64_t) hist_.size(), -1, stream_);
    dctx_pending_ = false;
}

int Session::chunk_from() const { return prompt_chunk_from(m_.experts()->off_card()); }

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one). A piece read beside the windows runs on the
// prompt path's stream and leaves the expert tier and the draft head untouched.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    const bool beside = r.beside;
    if (beside && !m_.prompt_beside_ok())
        return {model::Status::Refused, "mistral5: a prompt read beside decode windows needs every expert on the main card"};
    struct BesideGuard {
        PromptPath* p = nullptr;
        ~BesideGuard() { if (p) p->end_beside(); }
    } beside_guard;
    if (beside) {
        if (!m_.prompt().beside_in_use()) {
            if (!prefill_beside_begin(r.n_tokens))
                return {model::Status::Refused, "mistral5: a prompt read is already beside the decode windows"};
            beside_guard.p = &m_.prompt();
        }
        if (!m_.prompt().beside_fits(r.n_tokens))
            return {model::Status::Refused, "mistral5: no room for the prompt path's buffers beside the decode windows"};
    }
    struct StreamGuard {
        Session& s;
        cudaStream_t main;
        bool active = false;
        ~StreamGuard() {
            if (!active) return;
            cudaStreamSynchronize(s.stream_);
            s.stream_ = main;
        }
    } stream_guard{*this, stream_};
    if (beside) {
        stream_ = m_.prompt().beside_stream();
        stream_guard.active = true;
    }
    const bool read_only = beside;
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    if (!beside) {
        flush_draft_ctx();
        m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    }
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        const int chunks = (bulk + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err, read_only, beside))
            return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, std::string("mistral5: the prompt failed: ") + cudaGetErrorString(ce)};
    }
    if (done == r.n_tokens) {
        stale_ = false;
        if (beside) dctx_pending_ = true;
    }
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !release_prompt(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends (copies) or
    // grown ext slots it shrinks (homes) for the encode and restores after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const bool borrow = tier && free_b < tier->free_floor() + room;
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (tier->partial_lend()) {
            if (!tier->lend(room))
                return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                                  " MiB)"};
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        if (status != cudaSuccess || free_b < tier->free_floor() + room) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB, " + std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    flush_draft_ctx();
    const int E = g_.n_embd;
    bool windows = false;
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
