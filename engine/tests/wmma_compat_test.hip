// Checks kernels/ie_wmma_compat.h: D = A * B + C through the gfx12-layout wrappers, against the CPU.
// build: hipcc -O2 --offload-arch=gfx1151 tests/wmma_compat_test.hip -o build/wmma_compat_test -lamdhip64
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define IE_WMMA_FN static __device__ inline __attribute__((always_inline))
#include "../kernels/ie_wmma_compat.h"

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef __bf16 b8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));

// A row-major 16x16, B row-major 16x16 (B[k][n]), C/D row-major 16x16.
__global__ void k_f16(const _Float16* A, const _Float16* B, const float* C, float* D) {
    const int l = threadIdx.x, h = l >> 4, r = l & 15;
    h8 a, b; f8 c;
    for (int k = 0; k < 8; ++k) { a[k] = A[r * 16 + 8 * h + k]; b[k] = B[(8 * h + k) * 16 + r]; }
    for (int e = 0; e < 8; ++e) c[e] = C[(8 * h + e) * 16 + r];
    const f8 d = IE_WMMA_F16(a, b, c);
    for (int e = 0; e < 8; ++e) D[(8 * h + e) * 16 + r] = d[e];
}
#if defined(__GFX11__) || !defined(__amdgcn_processor__)
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
// The gfx11 layout straight from the ISA guide, no wrapper: every lane holds all 16 K of its row/column, C/D row 2e + h.
__global__ void k_f16_native(const _Float16* A, const _Float16* B, const float* C, float* D) {
    const int l = threadIdx.x, h = l >> 4, r = l & 15;
    h16 a, b; f8 c;
    for (int k = 0; k < 16; ++k) { a[k] = A[r * 16 + k]; b[k] = B[k * 16 + r]; }
    for (int e = 0; e < 8; ++e) c[e] = C[(2 * e + h) * 16 + r];
#if defined(__amdgcn_processor__)
    const f8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    const f8 d = c;
#endif
    for (int e = 0; e < 8; ++e) D[(2 * e + h) * 16 + r] = d[e];
}
#endif
__global__ void k_bf16(const __bf16* A, const __bf16* B, const float* C, float* D) {
    const int l = threadIdx.x, h = l >> 4, r = l & 15;
    b8 a, b; f8 c;
    for (int k = 0; k < 8; ++k) { a[k] = A[r * 16 + 8 * h + k]; b[k] = B[(8 * h + k) * 16 + r]; }
    for (int e = 0; e < 8; ++e) c[e] = C[(8 * h + e) * 16 + r];
    const f8 d = IE_WMMA_BF16(a, b, c);
    for (int e = 0; e < 8; ++e) D[(8 * h + e) * 16 + r] = d[e];
}
__global__ void k_iu8(const signed char* A, const signed char* B, const int* C, int* D) {
    const int l = threadIdx.x, h = l >> 4, r = l & 15;
    signed char ab[8], bb[8];
    for (int k = 0; k < 8; ++k) { ab[k] = A[r * 16 + 8 * h + k]; bb[k] = B[(8 * h + k) * 16 + r]; }
    i2 a = __builtin_bit_cast(i2, ab), b = __builtin_bit_cast(i2, bb);
    i8v c;
    for (int e = 0; e < 8; ++e) c[e] = C[(8 * h + e) * 16 + r];
    const i8v d = IE_WMMA_IU8(1, a, 1, b, c, 0);
    for (int e = 0; e < 8; ++e) D[(8 * h + e) * 16 + r] = d[e];
}

template <class T> static T* dev(const T* host, size_t n) { T* p; CHECK(hipMalloc(&p, n * sizeof(T))); CHECK(hipMemcpy(p, host, n * sizeof(T), hipMemcpyHostToDevice)); return p; }

int main() {
    srand(7);
    int fails = 0;
    {   // f16 and bf16: small integers so products and sums are exact in fp32
        _Float16 A[256], B[256]; __bf16 Ab[256], Bb[256]; float C[256], D[256], ref[256];
        for (int i = 0; i < 256; ++i) {
            const int a = rand() % 17 - 8, b = rand() % 17 - 8;
            A[i] = (_Float16)a; B[i] = (_Float16)b; Ab[i] = (__bf16)(float)a; Bb[i] = (__bf16)(float)b; C[i] = (float)(rand() % 101 - 50);
        }
        for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
            float s = C[m * 16 + n];
            for (int k = 0; k < 16; ++k) s += (float)A[m * 16 + k] * (float)B[k * 16 + n];
            ref[m * 16 + n] = s;
        }
        // gfx1151's f16/bf16 WMMA is a few ulp off exact even on integer inputs (the native kernel shows the same
        // values), so the wrapper must match the native gfx11 layout bit for bit and the CPU within 1e-5 relative.
        float *dD, Dn[256]; CHECK(hipMalloc(&dD, sizeof D));
        float worst = 0.f;
        auto rel = [&](const float* got) { int bad = 0; for (int i = 0; i < 256; ++i) { const float e = std::fabs(got[i] - ref[i]) / std::fmax(1.f, std::fabs(ref[i])); if (e > worst) worst = e; bad += e > 1e-5f; } return bad; };
        k_f16_native<<<1, 32>>>(dev(A, 256), dev(B, 256), dev(C, 256), dD);
        CHECK(hipMemcpy(Dn, dD, sizeof Dn, hipMemcpyDeviceToHost));
        k_f16<<<1, 32>>>(dev(A, 256), dev(B, 256), dev(C, 256), dD);
        CHECK(hipMemcpy(D, dD, sizeof D, hipMemcpyDeviceToHost));
        int diff = 0; for (int i = 0; i < 256; ++i) diff += __builtin_bit_cast(unsigned, D[i]) != __builtin_bit_cast(unsigned, Dn[i]);
        const int far16 = rel(D);
        std::printf("f16  wrapper: %d/256 differ from native gfx11, %d/256 beyond 1e-5 of the CPU\n", diff, far16);
        fails += diff + far16;
        k_bf16<<<1, 32>>>(dev(Ab, 256), dev(Bb, 256), dev(C, 256), dD);
        CHECK(hipMemcpy(D, dD, sizeof D, hipMemcpyDeviceToHost));
        const int farb = rel(D);
        std::printf("bf16 wrapper: %d/256 beyond 1e-5 of the CPU (worst relative error over f16+bf16 %.2g)\n", farb, worst);
        fails += farb;
    }
    {
        signed char A[256], B[256]; int C[256], D[256], ref[256];
        for (int i = 0; i < 256; ++i) { A[i] = (signed char)(rand() % 255 - 127); B[i] = (signed char)(rand() % 255 - 127); C[i] = rand() % 2001 - 1000; }
        for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
            int s = C[m * 16 + n];
            for (int k = 0; k < 16; ++k) s += A[m * 16 + k] * B[k * 16 + n];
            ref[m * 16 + n] = s;
        }
        int* dD; CHECK(hipMalloc(&dD, sizeof D));
        k_iu8<<<1, 32>>>(dev(A, 256), dev(B, 256), dev(C, 256), dD);
        CHECK(hipMemcpy(D, dD, sizeof D, hipMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < 256; ++i) bad += D[i] != ref[i];
        std::printf("iu8  wrapper: %d/256 wrong\n", bad);
        fails += bad;
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
