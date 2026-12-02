// Test-only: v2_cfogncc.cu compiled for the CPU with cpu_shim.h behind one C entry point with cuLaunchKernel's calling convention
// (see shim_api.cpp). cuda_ops/v2_cfogncc.py loads it with ctypes and drives it with the same launcher code as the GPU build.
#define GEOLOC_SHIM
#include <string>

#include "v2_cfogncc.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* v2n_shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    typedef const unsigned short* ch;
    typedef const int* ci;
    if (n == "v2n_gather_f32")
        LAUNCH(v2n_gather_f32, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<ci>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8));
    else if (n == "v2n_gather_f16")
        LAUNCH(v2n_gather_f16, G, B, A<unsigned short*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<ci>(a, 3), A<float>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7),
               A<int>(a, 8), A<int>(a, 9));
    else if (n == "v2n_prod")
        LAUNCH(v2n_prod, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6));
    else if (n == "v2n_prod_var")
        LAUNCH(v2n_prod_var, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5));
    else if (n == "v2n_prod_h")
        LAUNCH(v2n_prod_h, G, B, A<unsigned short*>(a, 0), A<ch>(a, 1), A<ch>(a, 2), A<float>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6));
    else if (n == "v2n_finish")
        LAUNCH(v2n_finish, G, B, A<float*>(a, 0), A<cf>(a, 1), A<long long>(a, 2), A<cf>(a, 3), A<long long>(a, 4), A<ci>(a, 5), A<float>(a, 6), A<float>(a, 7),
               A<float>(a, 8), A<int>(a, 9), A<int>(a, 10), A<int>(a, 11), A<int>(a, 12), A<int>(a, 13), A<int>(a, 14), A<int>(a, 15));
    else
        return "unknown kernel";
    return nullptr;
}
