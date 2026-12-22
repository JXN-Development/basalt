// tests/kernels/mmvq_mx_parity_ext.inc - extended MXFP8 MMVQ parity cases.
// Included inside mmvq_mx_parity.cu's anonymous namespace.

void ext_parity_cases() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "ext stream");
    auto rand_x = [](int n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(n);
        for (float& v : x) v = nd(rng);
        return x;
    };
    // 1. paired_mmvq + full32 (unpaired & paired) + strided across every paired K width {2048, 4096, 6144, 12288}.
    for (int K : {2048, 4096, 6144, 12288}) {
        const int M = 3072;
        const size_t qrow = (size_t) (K / 32) * 36;
        auto m = make_matrix(46, M, K, 41 + K / 1024);
        auto x = rand_x(K * 32, 42 + K / 1024);
        for (int c = 0; c < 32; ++c)
            for (int i = 0; i < K; ++i)
                if ((i + c) % 3 == 0) x[(size_t) c * K + i] = 0.0f;
        uint8_t* dw = dev(m.bytes), *dw_p = dev(m.bytes);
        uint8_t* dq = nullptr, *scr = nullptr;
        float* dx = dev(x), *dy0 = nullptr, *dy1 = nullptr;
        const size_t scr_b = std::max(m.bytes.size() + 4, (size_t) K * 36);
        ck(cudaMalloc(&dq, qrow * 32), "ext dq");
        ck(cudaMalloc(&scr, scr_b), "ext scr");
        ck(cudaMalloc(&dy0, (size_t) M * 32 * 4), "ext dy0");
        ck(cudaMalloc(&dy1, (size_t) M * 32 * 4), "ext dy1");
        native_quantize_q8_1(dx, dq, K, 32, s);
        bool packed = false;
        check(basalt::kernels::native_mxfp8_pairs(dw_p, K, scr, scr_b, packed) && packed,
              "native_mxfp8_pairs [3072 x K]: pack");
        bool pair_ok = true;
        for (int nc : {1, 4, 8, 16, 32}) {
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, nc, s);
            basalt::kernels::native_mxfp8_paired_mmvq(dw_p, dq, dy1, K, nc, s);
            ck(cudaStreamSynchronize(s), "pair sync");
            const auto a = host(dy0, (size_t) M * nc), b = host(dy1, (size_t) M * nc);
            pair_ok &= std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        }
        check(pair_ok, "native_mxfp8_paired_mmvq [3072 x K]: bitwise exact (1..32)");
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 32, s);
        const auto ref32 = host(dy0, (size_t) M * 32);
        if (K != 12288) {
            bool f32_u = basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s);
            ck(cudaStreamSynchronize(s), "full32 u");
            f32_u &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
            check(f32_u, "native_mxfp8_full32 [3072 x K]: unpaired bitwise exact");
        } else {
            check(!basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s),
                  "native_mxfp8_full32 [3072 x 12288]: unpaired cleanly declined");
        }
        bool f32_p = basalt::kernels::native_mxfp8_full32(dw_p, dq, dy1, K, M, true, scr, scr_b, s);
        ck(cudaStreamSynchronize(s), "full32 p");
        f32_p &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
        check(f32_p, "native_mxfp8_full32 [3072 x K]: paired bitwise exact");
        if (K == 4096) {
            auto bad = m.bytes;
            bad[4] = 0x7f;
            uint8_t* dbad = dev(bad);
            bool pbad = true;
            check(basalt::kernels::native_mxfp8_pairs(dbad, K, scr, scr_b, pbad) && !pbad &&
                      host(dbad, bad.size()) == bad,
                  "native_mxfp8_pairs: non-finite E4M3 rejected untouched");
            ck(cudaFree(dbad), "f");
        }
        const int ld = M + 64;
        float* ds = nullptr;
        ck(cudaMalloc(&ds, (size_t) ld * 4 * 4), "strided ds");
        ck(cudaMemset(ds, 0x55, (size_t) ld * 4 * 4), "strided fill");
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 4, s);
        basalt::kernels::native_mxfp8_mmvq_strided(dw, dq, ds, K, M, ld, 4, s);
        const auto a = host(dy0, (size_t) M * 4), b = host(ds, (size_t) ld * 4);
        bool sok = true;
        for (int c = 0; c < 4 && sok; ++c)
            sok = std::memcmp(a.data() + (size_t) c * M, b.data() + (size_t) c * ld, M * 4) == 0;
        check(sok, "native_mxfp8_mmvq_strided [3072 x K]: matches contiguous");
        ck(cudaFree(ds), "f"); ck(cudaFree(dy1), "f"); ck(cudaFree(dy0), "f");
        ck(cudaFree(scr), "f"); ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw_p), "f");
        ck(cudaFree(dw), "f");
    }
    // 2. fused relu2_q8_1 bitwise identical to native_mxfp8_mmvq + device relu2_q8_1 across [2048/4096/6144 x 3072].
    for (int M : {2048, 4096, 6144}) {
        const int K = 3072;
        const size_t qrow = (size_t) (K / 32) * 36, orow = (size_t) (M / 32) * 36;
        auto m = make_matrix(46, M, K, 43 + M / 1024);
        auto x = rand_x(K * 16, 44 + M / 1024);
        uint8_t* dw = dev(m.bytes), *dq = nullptr, *qo0 = nullptr, *qo1 = nullptr;
        float* dx = dev(x), *dy = nullptr;
        ck(cudaMalloc(&dq, qrow * 16), "r dq");
        ck(cudaMalloc(&dy, (size_t) M * 16 * 4), "r dy");
        ck(cudaMalloc(&qo0, orow * 16), "r qo0");
        ck(cudaMalloc(&qo1, orow * 16), "r qo1");
        native_quantize_q8_1(dx, dq, K, 16, s);
        bool ok = true;
        for (int nc : {1, 4, 8, 9, 16}) {
            const int64_t n = (int64_t) M * nc;
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy, K, M, nc, s);
            ref_relu2_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dy, qo0, n, 30.f);
            basalt::kernels::native_mxfp8_mmvq_relu2_q8_1(dw, dq, qo1, K, M, nc, 30.f, s);
            ck(cudaStreamSynchronize(s), "r sync");
            ok &= host(qo0, orow * nc) == host(qo1, orow * nc);
        }
        check(ok, "native_mxfp8_mmvq_relu2_q8_1 [M x 3072]: bitwise exact vs mmvq + relu2_q8_1 (1..16)");
        ck(cudaFree(qo1), "f"); ck(cudaFree(qo0), "f"); ck(cudaFree(dy), "f");
        ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw), "f");
    }
    ck(cudaStreamDestroy(s), "ext stream destroy");
}
