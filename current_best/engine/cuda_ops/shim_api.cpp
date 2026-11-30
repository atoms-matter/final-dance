// Test-only: geoloc_kernels.cu compiled for the CPU with cpu_shim.h, behind one C entry point with the same calling convention as
// cuLaunchKernel (kernel name, grid, block, array of pointers to the arguments). cuda_ops.use_cpu_shim loads it with ctypes, so the
// Python launcher that drives the GPU (grid sizes, argument types and order) is exactly what the tests exercise.
#define GEOLOC_SHIM
#include <string>

#include "geoloc_kernels.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    typedef const unsigned short* ch;
    if (n == "cfog_kernel")
        LAUNCH(cfog_kernel, G, B, A<cf>(a, 0), A<int>(a, 1), A<int>(a, 2), A<float*>(a, 3), A<float*>(a, 4), A<int>(a, 5), A<cf>(a, 6));
    else if (n == "struct_kernel")
        LAUNCH(struct_kernel, G, B, A<cf>(a, 0), A<int>(a, 1), A<int>(a, 2), A<float*>(a, 3), A<cf>(a, 4));
    else if (n == "cmul_conj_kernel")
        LAUNCH(cmul_conj_kernel, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4));
    else if (n == "sub_sq_div_kernel")
        LAUNCH(sub_sq_div_kernel, G, B, A<float*>(a, 0), A<cf>(a, 1), A<float>(a, 2), A<int>(a, 3));
    else if (n == "ncc_finish_kernel")
        LAUNCH(ncc_finish_kernel, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<float>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6));
    else if (n == "row_stats_f32")
        LAUNCH(row_stats_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<float*>(a, 2), A<float*>(a, 3));
    else if (n == "row_stats_f16")
        LAUNCH(row_stats_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<float*>(a, 2), A<float*>(a, 3));
    else if (n == "row_conf_max_f32")
        LAUNCH(row_conf_max_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<cf>(a, 4), A<cf>(a, 5), A<float*>(a, 6), A<int*>(a, 7));
    else if (n == "row_conf_max_f16")
        LAUNCH(row_conf_max_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<cf>(a, 4), A<cf>(a, 5), A<float*>(a, 6), A<int*>(a, 7));
    else if (n == "match_finalize_kernel")
        LAUNCH(match_finalize_kernel, G, B, A<cf>(a, 0), A<const int*>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<float>(a, 4), A<int>(a, 5), A<int>(a, 6),
               A<int>(a, 7), A<int>(a, 8), A<int>(a, 9), A<unsigned char*>(a, 10));
    else
        return "unknown kernel";
    return nullptr;
}
