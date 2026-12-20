// tests/models/mistral5/batch_draft_test.cpp - the MTP drafter's per-row chain depth in a shared pass: slots with mixed
// pending {1, 2, 3} draft in one batch, each row running only the chain steps its own pending asks for, while the rows
// stay sorted by pending so the active prefix is contiguous. Its picks are the solo drafter's picks for the same slots,
// bit for bit; its picks and confidences are the full-most batch's bits for the same row, and the leaders' next windows
// keep the same logits bits. Needs a Mistral 5 pack with its drafter (argument or BASALT_MISTRAL5_PACK) and a GPU; exits
// 77 without either.
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

constexpr int kSlots = 4, kDrafts = 3, kWindow = 2;

struct DraftOut {
    int32_t ids[kSlots][kDrafts] = {};
    float conf[kSlots][kDrafts] = {};
    int n[kSlots] = {};
};

void end_group(const std::vector<model::ModelSession*>& s, DraftOut& out) {
    for (int i = 0; i < kSlots; ++i) {
        int n = 0;
        need(s[(size_t) i]->draft_end(out.ids[i], out.conf[i], kDrafts, n, {}), "draft_end");
        out.n[i] = n;
    }
}

void draft_batch_group(const std::vector<model::ModelSession*>& s, const std::vector<int32_t>& anchors,
                       const std::vector<int64_t>& pos, const std::vector<int>& want, DraftOut& out) {
    need(s[0]->draft_batch(s.data(), anchors.data(), pos.data(), want.data(), kSlots), "draft_batch");
    end_group(s, out);
}

void draft_solo_group(const std::vector<model::ModelSession*>& s, const std::vector<int32_t>& anchors,
                      const std::vector<int64_t>& pos, const std::vector<int>& want, DraftOut& out) {
    for (int i = 0; i < kSlots; ++i) {
        need(s[(size_t) i]->draft_begin(anchors[(size_t) i], pos[(size_t) i], want[(size_t) i]), "draft_begin");
    }
    end_group(s, out);
}

// The solo chain scores the draft head through its 2-bit screen, while a batch row scores the full head; picks are shared
// bit for bit, and confidences are checked bitwise against the batch's own full-most pass in check_full_bits.
void check_solo_picks(const DraftOut& batch, const DraftOut& solo, const std::vector<int>& want, const std::string& tag) {
    for (int i = 0; i < kSlots; ++i) {
        const size_t bytes = (size_t) want[(size_t) i] * sizeof(int32_t);
        const bool ok = batch.n[i] == want[(size_t) i] && solo.n[i] == want[(size_t) i] &&
                        std::memcmp(batch.ids[i], solo.ids[i], bytes) == 0;
        check(ok, tag + " slot " + std::to_string(i) + ": picks bitwise match solo draft_begin/draft_end");
    }
}

void check_full_bits(const DraftOut& mixed, const DraftOut& full, const std::vector<int>& want,
                     const std::string& tag) {
    for (int i = 0; i < kSlots; ++i) {
        const int n = want[(size_t) i];
        const bool ids = std::memcmp(mixed.ids[i], full.ids[i], (size_t) n * sizeof(int32_t)) == 0;
        const bool conf = std::memcmp(mixed.conf[i], full.conf[i], (size_t) n * sizeof(float)) == 0;
        check(mixed.n[i] == n && full.n[i] == kDrafts && ids && conf,
              tag + " slot " + std::to_string(i) + ": picks and confidences bitwise match the full-most batch");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MISTRAL5_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Mistral 5 pack (argument or BASALT_MISTRAL5_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::mistral5::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2 * kSlots;
    req.draft = true;
    req.spec = 16;
    model::Started started;
    need(a->start(req, started), "start");
    check((int) started.sessions.size() == 2 * kSlots, "eight slots start");
    std::vector<model::ModelSession*> all;
    for (auto& p : started.sessions) all.push_back(p.get());
    if (all[0]->max_window() - 1 < kDrafts) {
        std::printf("skip: the pack's drafter offers %d drafts (the mixed test needs %d)\n", all[0]->max_window() - 1,
                    kDrafts);
        return 77;
    }
    std::vector<model::ModelSession*> a_s(all.begin(), all.begin() + kSlots);
    std::vector<model::ModelSession*> b_s(all.begin() + kSlots, all.end());
    const std::vector<std::vector<int32_t>> prompts = {
        {100, 101, 102, 103, 104}, {110, 111, 112, 113, 114, 115}, {120, 121, 122}, {130, 131, 132, 133, 134, 135, 136}};
    std::vector<int32_t> next((size_t) (2 * kSlots), 0);
    std::vector<int64_t> pos((size_t) (2 * kSlots), 0);
    for (int i = 0; i < 2 * kSlots; ++i) {
        const std::vector<int32_t>& p = prompts[(size_t) (i % kSlots)];
        need(all[(size_t) i]->prepare(), "prepare");
        need(all[(size_t) i]->kv_back(512), "kv_back");
        model::DecodeRequest r;
        r.tokens = p.data(), r.n_tokens = (int) p.size(), r.pos = 0, r.next_token = &next[(size_t) i];
        need(all[(size_t) i]->decode_window(r), "prompt");
        pos[(size_t) i] = (int64_t) p.size();
    }
    bool same_prompt = true;
    for (int i = 0; i < kSlots; ++i) same_prompt = same_prompt && next[(size_t) i] == next[(size_t) (kSlots + i)];
    check(same_prompt, "the twin prompts pick the same token");
    std::array<int32_t, kWindow> win[kSlots];
    model::DecodeRequest w[kSlots];
    for (int i = 0; i < kSlots; ++i) {
        win[i] = {next[(size_t) i], (int32_t) (200 + i)};
        w[i].tokens = win[i].data(), w[i].n_tokens = kWindow, w[i].pos = pos[(size_t) i], w[i].next_token = &next[(size_t) i];
    }
    need(a_s[0]->decode_batch(a_s.data(), w, kSlots), "decode_batch window");
    for (int i = 0; i < kSlots; ++i) {
        model::DecodeRequest twin = w[i];
        twin.next_token = &next[(size_t) (kSlots + i)];
        need(b_s[(size_t) i]->decode_window(twin), "twin window");
    }
    bool same_window = true;
    for (int i = 0; i < kSlots; ++i) same_window = same_window && next[(size_t) i] == next[(size_t) (kSlots + i)];
    check(same_window, "the batch window's picks are the solo windows'");
    for (int i = 0; i < 2 * kSlots; ++i) pos[(size_t) i] += kWindow;
    const std::vector<int32_t> anchors_a(next.begin(), next.begin() + kSlots);
    const std::vector<int32_t> anchors_b(next.begin() + kSlots, next.end());
    std::vector<int64_t> pos_a(pos.begin(), pos.begin() + kSlots);
    const std::vector<int64_t> pos_b(pos.begin() + kSlots, pos.end());

    // Round 1: mixed pending {3, 1, 2, 3} against the same slots alone and against the full-most batch. A solo warm-up
    // settles the subset draft head's context rows, so every compared pass scores the same rows.
    const std::vector<int> p1 = {3, 1, 2, 3};
    DraftOut warm1, mixed1, solo1, full1;
    draft_solo_group(a_s, anchors_a, pos_a, p1, warm1);
    draft_batch_group(a_s, anchors_a, pos_a, p1, mixed1);
    draft_solo_group(a_s, anchors_a, pos_a, p1, solo1);
    check_solo_picks(mixed1, solo1, p1, "round 1 mixed");
    draft_batch_group(a_s, anchors_a, pos_a, {kDrafts, kDrafts, kDrafts, kDrafts}, full1);
    check_full_bits(mixed1, full1, p1, "round 1 mixed");
    DraftOut full_b;
    draft_batch_group(b_s, anchors_b, pos_b, {kDrafts, kDrafts, kDrafts, kDrafts}, full_b);
    check_full_bits(mixed1, full_b, p1, "round 1 mixed against twin full-most");

    // The next window on each slot reads the same accepted tokens: the mixed pass and the full-most pass leave the
    // session's main state and caches with the same bits.
    std::array<int32_t, kWindow> vtok[kSlots];
    for (int i = 0; i < kSlots; ++i) vtok[i] = {anchors_a[(size_t) i], mixed1.ids[i][0]};
    const int64_t nv = started.model->desc().n_vocab;
    std::vector<float> logits_a[kSlots], logits_b[kSlots];
    std::vector<int32_t> vnext_a((size_t) kSlots, 0), vnext_b((size_t) kSlots, 0);
    for (int i = 0; i < kSlots; ++i) {
        logits_a[i].resize((size_t) nv);
        logits_b[i].resize((size_t) nv);
        model::DecodeRequest ra, rb;
        ra.tokens = vtok[i].data(), ra.n_tokens = kWindow, ra.pos = pos_a[(size_t) i];
        ra.next_token = &vnext_a[(size_t) i], ra.logits = logits_a[i].data();
        rb.tokens = vtok[i].data(), rb.n_tokens = kWindow, rb.pos = pos_b[(size_t) i];
        rb.next_token = &vnext_b[(size_t) i], rb.logits = logits_b[i].data();
        need(a_s[(size_t) i]->decode_window(ra), "mixed next window");
        need(b_s[(size_t) i]->decode_window(rb), "full-most next window");
    }
    for (int i = 0; i < kSlots; ++i) {
        const bool ok = vnext_a[(size_t) i] == vnext_b[(size_t) i] &&
                        std::memcmp(logits_a[i].data(), logits_b[i].data(), logits_a[i].size() * sizeof(float)) == 0;
        check(ok, "slot " + std::to_string(i) + ": the mixed pass's next window logits and pick are the full-most pass's bits");
    }
    for (int i = 0; i < kSlots; ++i) pos_a[(size_t) i] += kWindow;

    // Round 2 from the advanced state, another mixed permutation, exercising the MTP caches the next window committed.
    const std::vector<int32_t> anchors2(vnext_a.begin(), vnext_a.end());
    const std::vector<int> p2 = {1, 3, 2, 1};
    DraftOut warm2, mixed2, solo2, full2;
    draft_solo_group(a_s, anchors2, pos_a, p2, warm2);
    draft_batch_group(a_s, anchors2, pos_a, p2, mixed2);
    draft_solo_group(a_s, anchors2, pos_a, p2, solo2);
    check_solo_picks(mixed2, solo2, p2, "round 2 mixed");
    draft_batch_group(a_s, anchors2, pos_a, {kDrafts, kDrafts, kDrafts, kDrafts}, full2);
    check_full_bits(mixed2, full2, p2, "round 2 mixed");

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
