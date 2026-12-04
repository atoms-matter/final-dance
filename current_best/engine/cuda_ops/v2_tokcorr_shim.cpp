// Test-only: v2_tokcorr.cu compiled for the CPU with cpu_shim.h behind shim_run (same calling convention as cuLaunchKernel), as shim_api.cpp does.
#define GEOLOC_SHIM
#include <string>

#include "v2_tokcorr.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    typedef const int* ci;
    if (n == "rerank_robust_kernel")
        LAUNCH(rerank_robust_kernel, G, B, A<cf>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<ci>(a, 3), A<ci>(a, 4), A<float*>(a, 5), A<int>(a, 6), A<int>(a, 7),
               A<int>(a, 8), A<int>(a, 9), A<int>(a, 10), A<float>(a, 11));
    else if (n == "rerank_robust_kernel_f16")
        LAUNCH(rerank_robust_kernel_f16, G, B, A<cf>(a, 0), A<cf>(a, 1), A<const unsigned short*>(a, 2), A<ci>(a, 3), A<ci>(a, 4), A<float*>(a, 5),
               A<int>(a, 6), A<int>(a, 7), A<int>(a, 8), A<int>(a, 9), A<int>(a, 10), A<float>(a, 11));
    else
        return "unknown kernel";
    return nullptr;
}
