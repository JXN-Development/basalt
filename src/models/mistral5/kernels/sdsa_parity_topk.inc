// src/models/mistral5/kernels/sdsa_parity_topk.inc - bit-exact parity and depth bench for SDSA top-k selection.
// Included inside sdsa_parity.cpp's anonymous namespace.

void test_idx_topk_parity(cudaStream_t st) {
    struct Case {
        const char* label;
        int rows;
        int top_k;
        int64_t max_keys;
        int64_t n_keys;
        int mode;   // 0=random, 1=all_zeros, 2=huge_boundary_tie, 3=neg_and_signed_zero
        int align_off;
        bool null_scratch;
    };
    const Case cases[] = {
        {"random_2049", 1, 2048, 4096, 2049, 0, 0, false},
        {"random_4096_r4", 4, 2048, 4096, 4096, 0, 0, false},
        {"random_unaligned1", 1, 2048, 4096, 4093, 0, 1, false},
        {"random_unaligned3", 1, 2048, 4096, 4091, 0, 3, false},
        {"random_8193_r4", 4, 2048, 8193, 8193, 0, 0, false},
        {"random_16384_r1", 1, 2048, 16384, 16384, 0, 0, false},
        {"random_16384_r4", 4, 2048, 16384, 16384, 0, 0, false},
        {"ties_16384_r4", 4, 2048, 16384, 16384, 2, 0, false},
        {"random_16384_null_scratch", 1, 2048, 16384, 16384, 0, 0, true},
        {"random_65536_r4_2stage", 4, 2048, 65536, 65536, 0, 0, false},
        {"random_65536_null_scratch", 1, 2048, 65536, 65536, 0, 0, true},
        {"random_partial_last_chunk", 1, 2048, 65536, 33268, 0, 0, false},
        {"random_131072_r1_2stage", 1, 2048, 131072, 131072, 0, 0, false},
        {"random_131072_r16", 16, 2048, 131072, 131072, 0, 0, false},
        {"boundary_tie_131072_r8", 8, 2048, 131072, 131072, 2, 0, false},
        {"random_32768_topk10000", 1, 10000, 32768, 32768, 0, 0, false},
        {"all_zeros_fallback_1stage", 1, 2048, 8192, 8192, 1, 0, false},
        {"all_zeros_fallback_2stage", 1, 2048, 65536, 65536, 1, 0, false},
        {"huge_boundary_tie_1stage", 1, 2048, 8192, 8192, 2, 0, false},
        {"huge_boundary_tie_2stage", 1, 2048, 65536, 65536, 2, 0, false},
        {"neg_and_signed_zero", 2, 2048, 8192, 6000, 3, 0, false},
        {"random_150000_r1", 1, 2048, 150000, 150000, 0, 0, false},
        {"random_300000_r4", 4, 2048, 300000, 300000, 0, 0, false},
        {"random_500000_r1", 1, 2048, 500000, 500000, 0, 0, false},
        {"random_500000_r4", 4, 2048, 500000, 500000, 0, 0, false},
        {"boundary_tie_500000_r1", 1, 2048, 500000, 500000, 2, 0, false},
        {"boundary_tie_300000_r4", 4, 2048, 300000, 300000, 2, 0, false},
        {"all_zeros_500000_r1", 1, 2048, 500000, 500000, 1, 0, false},
        {"signed_zero_500000_r1", 1, 2048, 500000, 499001, 3, 0, false},
        {"tail_one_key_65537_r1", 1, 2048, 65537, 65537, 0, 0, false},
        {"tail_one_key_ties_65537_r1", 1, 2048, 65537, 65537, 2, 0, false},
        {"tail_partial_82000_ties_r1", 1, 2048, 82000, 82000, 2, 0, false},
        {"random_200000_r2", 2, 2048, 200000, 200000, 0, 0, false},
        {"random_200000_topk3000_r1", 1, 3000, 200000, 200000, 0, 0, false},
        {"prompt_1m_r16", 16, 2048, 1 << 20, 1 << 20, 0, 0, false},
        {"two_random_r128_20000", 128, 2048, 20000, 20000, 0, 0, false}, {"two_random_r128_70000", 128, 2048, 70000, 70000, 0, 0, false},
        {"two_unaligned3_r128_30000", 128, 2048, 30000, 29997, 0, 3, false}, {"two_boundary_tie_r128_70000", 128, 2048, 70000, 70000, 2, 0, false},
        {"two_bin_5800_ties_r128", 128, 2048, 70000, 70000, 4, 0, false}, {"two_bin_6250_ties_fallback", 128, 2048, 70000, 70000, 5, 0, false},
        {"two_bin_5000_distinct_r128", 128, 2048, 70000, 70000, 6, 0, false}, {"two_bin_7000_distinct_fallbk", 128, 2048, 70000, 70000, 7, 0, false},
        {"two_bin_5000_above300_r128", 128, 2048, 70000, 70000, 8, 0, false}, {"two_all_zeros_r128", 128, 2048, 70000, 70000, 1, 0, false},
        {"two_neg_signed_zero_r128", 128, 2048, 30000, 30000, 3, 0, false}, {"two_topk3000_r128", 128, 3000, 70000, 70000, 0, 0, false},
        {"two_topk5000_fallback_r128", 128, 5000, 70000, 70000, 0, 0, false}, {"two_n_8500_r128", 128, 2048, 9000, 8500, 0, 0, false},
        {"two_whole_tiles_r128", 128, 2048, 12288, 12288, 9, 0, false}, {"two_tiles_and_four_r128", 128, 2048, 12292, 8196, 9, 0, false},
        {"two_exponential_r128_70000", 128, 2048, 70000, 70000, 9, 0, false}, {"two_exponential_unaligned3", 128, 2048, 30000, 29997, 9, 3, false},
        {"two_exponential_topk3000_r128", 128, 3000, 70000, 70000, 9, 0, false}, {"two_exponential_r128_150000", 128, 2048, 150000, 150000, 9, 0, false},
        {"chunk_random_r32_150000", 32, 2048, 150000, 150000, 0, 0, false}, {"chunk_exponential_r32_150000", 32, 2048, 150000, 150000, 9, 0, false},
        {"chunk_boundary_tie_r32_150000", 32, 2048, 150000, 150000, 2, 0, false}, {"chunk_all_zeros_r32_150000", 32, 2048, 150000, 150000, 1, 0, false},
        {"chunk_bin_5800_ties_r32", 32, 2048, 150000, 150000, 4, 0, false}, {"chunk_bin_6250_ties_r32", 32, 2048, 150000, 150000, 5, 0, false},
        {"chunk_exponential_partial_r32", 32, 2048, 150000, 90001, 9, 0, false}, {"chunk_exponential_unaligned3", 32, 2048, 150000, 149997, 9, 3, false},
        {"chunk_exponential_topk3000_r32", 32, 3000, 150000, 150000, 9, 0, false}, {"chunk_exponential_r16_400000", 16, 2048, 400000, 400000, 9, 0, false},
        {"chunk_boundary_tie_r16_400000", 16, 2048, 400000, 400000, 2, 0, false},
    };
    for (const Case& c : cases) {
        const int64_t ld = c.max_keys + 4;
        std::vector<float> h_sc((size_t) c.rows * ld + 4, 0.f);
        std::mt19937 rng(200 + c.mode * 17 + (unsigned) c.n_keys + (unsigned) c.top_k);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<int32_t> pos((size_t) c.rows, (int32_t) (c.n_keys - 1));
        for (int r = 0; r < c.rows; ++r) {
            float* row = h_sc.data() + (size_t) r * ld + c.align_off;
            if (c.mode == 0) {
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = dist(rng);
            } else if (c.mode == 1) {
                std::fill(row, row + c.n_keys, 0.f);
            } else if (c.mode == 2 || c.mode == 4 || c.mode == 5) {
                const int members = c.mode == 2 ? 4000 : (c.mode == 4 ? 5800 : 6300);
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = -1.f;
                for (int i = 0; i < 600; ++i) row[(i * 13) % c.n_keys] = 5.f;
                for (int i = 0; i < members; ++i) row[(i * 7 + 3) % c.n_keys] = std::max(row[(i * 7 + 3) % c.n_keys], 2.f);
            } else if (c.mode >= 6 && c.mode <= 8) {
                const int every = c.mode == 7 ? 10 : 14;
                for (int64_t i = 0; i < c.n_keys; ++i)
                    row[i] = rng() % every == 0 ? 2.0f + 0.4f * (float) (rng() & 0xFFFF) / 65536.f : -1.f;
                if (c.mode == 8) for (int i = 0; i < 300; ++i) row[rng() % c.n_keys] = 8.0f + (float) (rng() & 0xFFFF) / 65536.f;
            } else if (c.mode == 9) {
                std::exponential_distribution<float> expo(1.0f);
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = expo(rng);
            } else {
                for (int64_t i = 0; i < c.n_keys; ++i) {
                    const int m = (int) (rng() % 5);
                    row[i] = m == 0 ? -0.0f : m == 1 ? +0.0f : dist(rng);
                }
            }
        }
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(pos);
        int32_t* d_sel = zeros<int32_t>((size_t) c.rows * c.top_k);
        const size_t scr_b = std::max<size_t>(idx_topk_scratch_bytes(c.rows, c.top_k, c.max_keys), 256);
        void* d_scr = c.null_scratch ? nullptr : zeros<uint8_t>(scr_b);

        idx_topk(d_sc + c.align_off, ld, d_pos, c.rows, c.top_k, c.max_keys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk");
        const auto got = host(d_sel, (size_t) c.rows * c.top_k);

        bool ok = true;
        for (int r = 0; r < c.rows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * ld + c.align_off, c.n_keys, c.top_k);
            for (int i = 0; i < c.top_k; ++i) if (got[(size_t) r * c.top_k + i] != ref[(size_t) i]) { ok = false; break; }
        }
        char msg[128]; std::snprintf(msg, sizeof(msg), "idx_topk exact match (%s)", c.label); expect(ok, msg);
        std::printf("TOPKHASH %-26s %016llx\n", c.label, (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        cudaFree(d_sc); cudaFree(d_pos); cudaFree(d_sel); if (d_scr) cudaFree(d_scr);
    }
}

// Rows of different depths in one call (each row's chunks used differ), random and with only 40 distinct values (a tie
// at the boundary of the selection hundreds of keys deep), all against the CPU selection.
void test_idx_topk_mixed_depth(cudaStream_t st) {
    constexpr int kRows = 4, kTop = 2048;
    constexpr int64_t kMaxKeys = 500000;
    const int32_t pos_h[kRows] = {499999, 262143, 70000, 9000};
    for (int mode = 0; mode < 2; ++mode) {
        std::mt19937 rng(900 + mode);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<float> h_sc((size_t) kRows * kMaxKeys, 0.f);
        for (float& x : h_sc) x = mode == 0 ? dist(rng) : (float) (rng() % 40);
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(std::vector<int32_t>(pos_h, pos_h + kRows));
        int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
        void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows, kTop, kMaxKeys), 256));
        idx_topk(d_sc, kMaxKeys, d_pos, kRows, kTop, kMaxKeys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk mixed");
        const auto got = host(d_sel, (size_t) kRows * kTop);
        bool ok = true;
        for (int r = 0; r < kRows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * kMaxKeys, (int64_t) pos_h[r] + 1, kTop);
            for (int i = 0; i < kTop; ++i) ok = ok && got[(size_t) r * kTop + i] == ref[(size_t) i];
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_topk exact match (mixed depths, %s)", mode == 0 ? "random" : "40 values");
        expect(ok, msg);
        std::printf("TOPKHASH mixed_depths_%-14s %016llx\n", mode == 0 ? "random" : "ties",
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        for (void* q : {(void*) d_sc, (void*) d_pos, (void*) d_sel, d_scr}) cudaFree(q);
    }
}

void test_idx_topk_scratch_bounds(cudaStream_t st) {
    (void) st;
    constexpr int kTop = 2048;
    constexpr int64_t kContext = 1 << 20;
    int dev = 0, sms = 0;
    ck(cudaGetDevice(&dev), "get current device");
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "device SMs");
    if (sms < 1) sms = 1;
    std::vector<int64_t> mks;
    for (int k = 13; k <= 20; ++k) mks.push_back((int64_t) 1 << k);
    for (const int64_t mk : std::vector<int64_t>{8193, 100000, 131072, 253952, 262144, 300000, 524288, (int64_t) 1 << 20})
        mks.push_back(mk);
    const int rows_list[] = {1, 2, 16, 32, 64, 128, 256, 512, 1024};
    for (const int rows : rows_list) {
        const size_t alloc_ctx = idx_topk_scratch_bytes(rows, kTop, kContext);
        for (int chunks = 2; chunks < 64; ++chunks)
            expect(idx_topk_chunk_bytes_for_test(rows, kTop, chunks) <=
                       idx_topk_chunk_bytes_for_test(rows, kTop, chunks + 1),
                   "topk_chunk_bytes is monotonic in chunks");
        for (const int runtime_rows : rows_list) {
            if (runtime_rows > rows) continue;
            for (const int64_t mk : mks) {
                const int chunks = idx_topk_chunks_for_test(runtime_rows, kTop, mk, sms);
                if (chunks < 2) continue;
                const size_t cand_count = (size_t) runtime_rows * chunks * kTop * sizeof(uint64_t) +
                                          (size_t) runtime_rows * chunks * sizeof(int);
                const size_t listed = (cand_count + 255u) & ~(size_t) 255u;
                const size_t groups = (size_t) (chunks + 7) / 8;
                const size_t total = chunks <= 8 ? cand_count
                                                 : listed + (size_t) runtime_rows * groups * kTop * sizeof(uint64_t) +
                                                       (size_t) runtime_rows * groups * sizeof(int);
                char msg[192];
                std::snprintf(msg, sizeof(msg), "scratch bytes match kernel offsets (runtime_rows=%d chunks=%d)",
                              runtime_rows, chunks);
                expect(idx_topk_chunk_bytes_for_test(runtime_rows, kTop, chunks) == total, msg);
                std::snprintf(msg, sizeof(msg),
                              "context scratch covers runtime rows=%d mk=%lld chunks=%d (alloc rows=%d)",
                              runtime_rows, (long long) mk, chunks, rows);
                expect(alloc_ctx >= total, msg);
                std::snprintf(msg, sizeof(msg),
                              "own-context scratch covers runtime rows=%d mk=%lld chunks=%d",
                              runtime_rows, (long long) mk, chunks);
                expect(idx_topk_scratch_bytes(runtime_rows, kTop, mk) >= total, msg);
            }
        }
    }
}

void test_idx_topk_context_scratch(cudaStream_t st) {
    constexpr int kTop = 2048;
    constexpr int64_t kContext = 1 << 20;
    struct Shape {
        int rows;
        int64_t max_keys;
    };
    const Shape shapes[] = {{16, 262144}, {16, 524288}, {64, 131072}};
    for (const Shape& sh : shapes) {
        const int64_t ld = sh.max_keys + 4;
        std::vector<float> h_sc((size_t) sh.rows * ld);
        std::mt19937 rng(1200 + sh.rows + (unsigned) sh.max_keys);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        for (float& x : h_sc) x = dist(rng);
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(std::vector<int32_t>((size_t) sh.rows, (int32_t) (sh.max_keys - 1)));
        int32_t* d_sel = zeros<int32_t>((size_t) sh.rows * kTop);
        const size_t need = idx_topk_scratch_bytes(sh.rows, kTop, kContext);
        constexpr size_t kGuard = 4096;
        uint8_t* d_scr = nullptr;
        ck(cudaMalloc((void**) &d_scr, need + kGuard), "malloc context scratch");
        ck(cudaMemset(d_scr, 0, need + kGuard), "memset context scratch");
        idx_topk(d_sc, ld, d_pos, sh.rows, kTop, sh.max_keys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk context scratch");
        std::vector<uint8_t> guard(kGuard);
        ck(cudaMemcpy(guard.data(), d_scr + need, kGuard, cudaMemcpyDeviceToHost), "guard copy");
        bool clean = true;
        for (uint8_t b : guard) clean = clean && b == 0;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "context scratch guard clean (rows=%d max_keys=%lld)",
                      sh.rows, (long long) sh.max_keys);
        expect(clean, msg);
        const auto got = host(d_sel, (size_t) sh.rows * kTop);
        bool ok = true;
        for (int r = 0; r < sh.rows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * ld, sh.max_keys, kTop);
            for (int i = 0; i < kTop; ++i)
                if (got[(size_t) r * kTop + i] != ref[(size_t) i]) {
                    ok = false;
                    break;
                }
        }
        std::snprintf(msg, sizeof(msg), "context scratch exact match (rows=%d max_keys=%lld)",
                      sh.rows, (long long) sh.max_keys);
        expect(ok, msg);
        for (void* p : {(void*) d_sc, (void*) d_pos, (void*) d_sel, (void*) d_scr}) cudaFree(p);
    }
}

void test_idx_topk_chunking(cudaStream_t st) {
    constexpr int kTop = 2048;
    expect(idx_topk_scratch_bytes(4, kTop, 8192) == 0, "idx_topk_scratch_bytes: one chunk needs no scratch");
    expect(idx_topk_scratch_bytes(4, kTop, 16384) > 0, "idx_topk_scratch_bytes: 16k keys split into chunks");
    const size_t b1m = idx_topk_scratch_bytes(1024, kTop, 1 << 20);
    expect(b1m > 0 && b1m <= (64ull << 20), "idx_topk_scratch_bytes: 1M-context scratch is bounded");
    expect(idx_topk_chunks_for_test(188, kTop, 32768, 188) == 1, "top_chunks: rows == SMs stay single-stage");
    expect(idx_topk_chunks_for_test(512, kTop, 32768, 188) == 1, "top_chunks: wide prompt rows stay single-stage");
    expect(idx_topk_chunks_for_test(187, kTop, 32768, 188) == 4, "top_chunks: low rows keep REG8K split");
    expect(idx_topk_chunks_for_test(64, kTop, 131072, 188) == 16, "top_chunks: rows=64 128k keys keep 16 REG8K chunks");
    expect(idx_topk_chunks_for_test(4, kTop, 131072, 188) == 16, "top_chunks: low-row 128k keys keep REG8K split");
    expect(idx_topk_chunks_for_test(16, kTop, 1 << 20, 188) == 11, "top_chunks: 1M prompt rows=16 use old 11-chunk cap");
    expect(idx_topk_chunks_for_test(64, kTop, 1 << 20, 188) == 2, "top_chunks: wide 1M rows fall back to old cap");
    expect(idx_topk_chunks_for_test(4, kTop, 1 << 20, 188) == 47, "top_chunks: 1M low rows fall back to old cap");
    expect(idx_topk_chunks_for_test(128, kTop, 131072, 188) == 1, "top_chunks: scratch-budget fallback uses old cap");

    // Runtime calls may use fewer rows and keys than the allocation was sized for; guard bytes after the allocated scratch
    // must stay untouched.
    constexpr int kRows = 16;
    constexpr int64_t kMaxKeys = 131072;
    const size_t need = idx_topk_scratch_bytes(kRows, kTop, kMaxKeys);
    constexpr size_t kGuard = 4096;
    uint8_t* d_scr = nullptr;
    ck(cudaMalloc((void**) &d_scr, need + kGuard), "malloc topk scratch");
    ck(cudaMemset(d_scr, 0, need + kGuard), "memset topk scratch");
    float* d_sc = dev(rnd((size_t) kRows * kMaxKeys, -10.f, 10.f, 1101));
    int32_t* d_pos = zeros<int32_t>(kRows);
    int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
    for (int rows : {1, 4, 8, 16}) {
        for (int64_t mk : {16384, 65536, 131072}) {
            std::vector<int32_t> ph((size_t) rows, (int32_t) (mk - 1));
            ck(cudaMemcpy(d_pos, ph.data(), (size_t) rows * 4, cudaMemcpyHostToDevice), "pos copy");
            idx_topk(d_sc, kMaxKeys, d_pos, rows, kTop, mk, d_sel, d_scr, st);
            ck(cudaStreamSynchronize(st), "idx_topk chunk bounds");
            std::vector<uint8_t> guard(kGuard);
            ck(cudaMemcpy(guard.data(), d_scr + need, kGuard, cudaMemcpyDeviceToHost), "guard copy");
            bool clean = true;
            for (uint8_t b : guard) clean = clean && b == 0;
            char msg[128];
            std::snprintf(msg, sizeof(msg), "idx_topk scratch guard clean (rows=%d max_keys=%lld)", rows, (long long) mk);
            expect(clean, msg);
        }
    }
    for (void* p : {(void*) d_scr, (void*) d_sc, (void*) d_pos, (void*) d_sel}) cudaFree(p);

    // Exact max_keys and ld match a rounded-up bucket and the whole-row path, including ties and a compact layout.
    constexpr int kRows2 = 4;
    constexpr int64_t kLd = 16384, kExact = 16000;
    const int32_t pos2[kRows2] = {15999, 12000, 9000, 8000};
    std::vector<float> h2 = rnd((size_t) kRows2 * kLd, -10.f, 10.f, 1102);
    for (size_t i = 0; i < h2.size(); i += 7) h2[i] = 1.f;
    std::vector<float> hc((size_t) kRows2 * kExact);
    for (int r = 0; r < kRows2; ++r)
        std::copy(h2.begin() + (size_t) r * kLd, h2.begin() + (size_t) r * kLd + kExact, hc.begin() + (size_t) r * kExact);
    float *d_s2 = dev(h2), *d_s3 = dev(hc);
    int32_t* d_p2 = dev(std::vector<int32_t>(pos2, pos2 + kRows2));
    int32_t *s_exact = zeros<int32_t>(kRows2 * kTop), *s_bucket = zeros<int32_t>(kRows2 * kTop);
    int32_t *s_null = zeros<int32_t>(kRows2 * kTop), *s_compact = zeros<int32_t>(kRows2 * kTop);
    void* scr_e = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows2, kTop, kExact), 256));
    void* scr_b = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows2, kTop, kLd), 256));
    void* scr_c = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows2, kTop, kExact), 256));
    idx_topk(d_s2, kLd, d_p2, kRows2, kTop, kExact, s_exact, scr_e, st);
    idx_topk(d_s2, kLd, d_p2, kRows2, kTop, kLd, s_bucket, scr_b, st);
    idx_topk(d_s2, kLd, d_p2, kRows2, kTop, kLd, s_null, nullptr, st);
    idx_topk(d_s3, kExact, d_p2, kRows2, kTop, kExact, s_compact, scr_c, st);
    ck(cudaStreamSynchronize(st), "idx_topk exact bounds");
    const auto e = host(s_exact, kRows2 * kTop), b = host(s_bucket, kRows2 * kTop);
    const auto n = host(s_null, kRows2 * kTop), cp = host(s_compact, kRows2 * kTop);
    expect(e == b && e == n && e == cp, "idx_topk exact max_keys, bucket and compact ld select bitwise alike");
    bool ref_ok = true;
    for (int r = 0; r < kRows2; ++r) {
        const auto ref = cpu_topk_ref(h2.data() + (size_t) r * kLd, (int64_t) pos2[r] + 1, kTop);
        for (int i = 0; i < kTop; ++i) ref_ok = ref_ok && e[(size_t) r * kTop + i] == ref[(size_t) i];
    }
    expect(ref_ok, "idx_topk exact max_keys matches the CPU selection");
    for (void* p : {(void*) d_s2, (void*) d_s3, (void*) d_p2, (void*) s_exact, (void*) s_bucket, (void*) s_null,
                    (void*) s_compact, scr_e, scr_b, scr_c})
        cudaFree(p);
}

// The select over deep score rows (the chunk and merge launches together), scores as a score call leaves them.
void bench_idx_topk_depth(cudaStream_t st) {
    constexpr int kTop = 2048, kMaxRows = 4; constexpr int64_t kMaxDepth = 500000;
    float* d_sc = dev(rnd((size_t) kMaxRows * kMaxDepth, -10.f, 10.f, 801));
    int32_t* d_sel = zeros<int32_t>((size_t) kMaxRows * kTop);
    void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kMaxRows, kTop, kMaxDepth), 256));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
    for (int64_t depth : {150000, 300000, 500000}) for (int rows : {1, 4}) {
        int32_t* d_pos = dev(std::vector<int32_t>((size_t) rows, (int32_t) (depth - 1)));
        std::vector<float> t_us;
        for (int i = 0; i < 33; ++i) {
            ck(cudaEventRecord(ev0, st), "ev0"); idx_topk(d_sc, kMaxDepth, d_pos, rows, kTop, depth, d_sel, d_scr, st);
            ck(cudaEventRecord(ev1, st), "ev1"); ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            if (i >= 3) t_us.push_back(ms * 1000.f);
        }
        std::sort(t_us.begin(), t_us.end());
        std::printf("BENCH idx_topk depth=%-6lld rows=%d  %8.2f us median of 30\n", (long long) depth, rows, t_us[t_us.size() / 2]);
        cudaFree(d_pos);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (void* p : {(void*) d_sc, (void*) d_sel, d_scr}) cudaFree(p);
}
