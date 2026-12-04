// Test-only: v2_verifyz.cu compiled for the CPU with cpu_shim.h behind one C entry point with cuLaunchKernel's calling convention
// (kernel name, grid, block, array of pointers to the arguments). cuda_ops/v2_verifyz.py loads it with ctypes (use_cpu_shim).
#define GEOLOC_SHIM
#include <string>

#include "v2_verifyz.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* v2vz_shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    if (n == "v2vz_ncc")
        LAUNCH(v2vz_ncc, G, B, A<const float*>(a, 0), A<const float*>(a, 1), A<const unsigned char*>(a, 2), A<const int*>(a, 3), A<const int*>(a, 4),
               A<float*>(a, 5), A<int*>(a, 6));
    else
        return "unknown kernel";
    return nullptr;
}
