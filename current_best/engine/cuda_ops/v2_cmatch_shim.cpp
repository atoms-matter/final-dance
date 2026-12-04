// Test-only: v2_cmatch.cu compiled for the CPU with cpu_shim.h behind one C entry point with cuLaunchKernel's calling convention
// (kernel name, grid, block, array of pointers to the arguments). cuda_ops/v2_cmatch.py loads it with ctypes (use_cpu_shim).
#define GEOLOC_SHIM
#include <string>

#include "v2_cmatch.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* v2cm_shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    typedef const unsigned short* ch;
    if (n == "cm_row_stats_f16")
        LAUNCH(cm_row_stats_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<float>(a, 2), A<float*>(a, 3), A<float*>(a, 4), A<float*>(a, 5));
    else if (n == "cm_row_stats_f32")
        LAUNCH(cm_row_stats_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<float>(a, 2), A<float*>(a, 3), A<float*>(a, 4), A<float*>(a, 5));
    else if (n == "cm_col_part_f16")
        LAUNCH(cm_col_part_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<int>(a, 2), A<int>(a, 3), A<float>(a, 4), A<float*>(a, 5), A<float*>(a, 6));
    else if (n == "cm_col_part_f32")
        LAUNCH(cm_col_part_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<int>(a, 2), A<int>(a, 3), A<float>(a, 4), A<float*>(a, 5), A<float*>(a, 6));
    else if (n == "cm_col_merge")
        LAUNCH(cm_col_merge, G, B, A<cf>(a, 0), A<cf>(a, 1), A<int>(a, 2), A<int>(a, 3), A<float*>(a, 4), A<float*>(a, 5), A<float*>(a, 6));
    else if (n == "cm_row_arg_f16")
        LAUNCH(cm_row_arg_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<float>(a, 2), A<cf>(a, 3), A<cf>(a, 4), A<cf>(a, 5), A<cf>(a, 6), A<cf>(a, 7),
               A<float*>(a, 8), A<int*>(a, 9));
    else if (n == "cm_row_arg_f32")
        LAUNCH(cm_row_arg_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<float>(a, 2), A<cf>(a, 3), A<cf>(a, 4), A<cf>(a, 5), A<cf>(a, 6), A<cf>(a, 7),
               A<float*>(a, 8), A<int*>(a, 9));
    else if (n == "cm_col_arg_f16")
        LAUNCH(cm_col_arg_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<int>(a, 2), A<int>(a, 3), A<float>(a, 4), A<cf>(a, 5), A<float*>(a, 6), A<int*>(a, 7));
    else if (n == "cm_col_arg_f32")
        LAUNCH(cm_col_arg_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<int>(a, 2), A<int>(a, 3), A<float>(a, 4), A<cf>(a, 5), A<float*>(a, 6), A<int*>(a, 7));
    else if (n == "cm_finalize")
        LAUNCH(cm_finalize, G, B, A<cf>(a, 0), A<const int*>(a, 1), A<cf>(a, 2), A<const int*>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6),
               A<float>(a, 7), A<int>(a, 8), A<int>(a, 9), A<int>(a, 10), A<int>(a, 11), A<int>(a, 12), A<unsigned char*>(a, 13));
    else
        return "unknown kernel";
    return nullptr;
}
