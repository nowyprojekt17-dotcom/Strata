// engine/src/inkling2/cuda/ink_rtx3090_dense_test.cu - rtx3090::k_ink_gemm_q8f_m1 against k_ink_gemm_q8f<1> for one token, and their timing.
// Build: nvcc -O2 -std=c++20 --expt-relaxed-constexpr -arch=sm_86 -I engine/src/inkling2/cuda -I engine/include ink_rtx3090_dense_test.cu -o ink_rtx3090_dense_test
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"
#include "ink_rtx3090_dense.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::ink;

int main() {
    std::mt19937 rng(7);
    int fails = 0;
    // (rows of each matrix, K): the decode shapes of the Inkling trunk
    const int shapes[][3] = {{1024, 0, 2304}, {3072, 0, 2304}, {2304, 0, 3072}, {512, 512, 2304}};
    for (auto& sh : shapes) {
        const int K = sh[2], nKB = K / 32;
        const int nmat = sh[1] ? 2 : 1;
        InkMultiProj mp{};
        mp.count = nmat;
        mp.cumN[0] = 0;
        std::vector<uint8_t*> dw;
        for (int i = 0; i < nmat; ++i) {
            const int N = sh[i];
            const size_t qbytes = (size_t)N * K, sbytes = (size_t)N * nKB * 2;
            std::vector<uint8_t> w(qbytes + sbytes);
            for (size_t j = 0; j < qbytes; ++j) w[j] = (uint8_t)(rng() & 255);
            std::uniform_real_distribution<float> sc(0.001f, 0.02f);
            for (size_t j = 0; j < (size_t)N * nKB; ++j) { const __half h = __float2half(sc(rng)); std::memcpy(&w[qbytes + 2 * j], &h, 2); }
            uint8_t* d = dalloc<uint8_t>(w.size());
            INK_CK(cudaMemcpy(d, w.data(), w.size(), cudaMemcpyHostToDevice));
            dw.push_back(d);
            mp.W[i] = d; mp.N[i] = N; mp.Y[i] = dalloc<float>(N); mp.cumN[i + 1] = mp.cumN[i] + N;
        }
        std::vector<float> x(K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x) v = nd(rng);
        float* d_x = dalloc<float>(K);
        INK_CK(cudaMemcpy(d_x, x.data(), K * 4, cudaMemcpyHostToDevice));
        int8_t* d_xq = dalloc<int8_t>((size_t)nKB * 32 * 8);
        float* d_xs = dalloc<float>((size_t)nKB * 8);
        k_ink_quant_x_q8f<<<(8 * nKB + 7) / 8, 256>>>(d_x, d_xq, d_xs, 1, K, 1);
        const int rt = mp.cumN[nmat] / 16;
        auto run_old = [&] { k_ink_gemm_q8f<1><<<(rt + 1) / 2, 64>>>(mp, d_xq, d_xs, 1, K, 1); };
        auto run_new = [&] { rtx3090::k_ink_gemm_q8f_m1<<<rt, 32 * rtx3090::kQ8fM1Warps>>>(mp, d_xq, d_xs, K); };
        std::vector<std::vector<float>> ya(nmat), yb(nmat);
        run_old(); INK_CK(cudaDeviceSynchronize());
        for (int i = 0; i < nmat; ++i) { ya[i].resize(mp.N[i]); INK_CK(cudaMemcpy(ya[i].data(), mp.Y[i], mp.N[i] * 4, cudaMemcpyDeviceToHost)); INK_CK(cudaMemset(mp.Y[i], 0, mp.N[i] * 4)); }
        run_new(); INK_CK(cudaDeviceSynchronize());
        double ss = 0, worst = 0; size_t n = 0;
        for (int i = 0; i < nmat; ++i) {
            yb[i].resize(mp.N[i]); INK_CK(cudaMemcpy(yb[i].data(), mp.Y[i], mp.N[i] * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < mp.N[i]; ++r) { ss += (double)ya[i][r] * ya[i][r]; worst = std::max(worst, std::fabs((double)ya[i][r] - yb[i][r])); ++n; }
        }
        const double rel = worst / (std::sqrt(ss / n) + 1e-30);
        const bool ok = rel < 1e-5;
        fails += ok ? 0 : 1;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto time = [&](auto&& f) { for (int i = 0; i < 5; ++i) f(); cudaEventRecord(e0); for (int i = 0; i < 200; ++i) f(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); return ms / 200; };
        const float to = time(run_old), tn = time(run_new);
        const double gb = (double)mp.cumN[nmat] * K * 34.0 / 32.0 / 1e9;
        std::printf("rows %4d+%-4d K %4d: max |new - old| %.2g of the RMS %s | old %.1f us (%.0f GB/s), new %.1f us (%.0f GB/s)\n", sh[0], sh[1], K, rel, ok ? "ok" : "FAIL",
                    to * 1e3, gb / to * 1e3, tn * 1e3, gb / tn * 1e3);
        for (auto d : dw) cudaFree(d);
        for (int i = 0; i < nmat; ++i) cudaFree(mp.Y[i]);
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
    }
    std::printf("%s\n", fails ? "FAIL" : "ALL AGREE");
    return fails ? 1 : 0;
}
