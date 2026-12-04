// Test-only: v2_loftr.cu compiled for the CPU with cpu_shim.h behind one C entry point with cuLaunchKernel's calling convention
// (see shim_api.cpp). cuda_ops/v2_loftr.py loads it with ctypes and drives it with the same Python launcher as the GPU build.
#define GEOLOC_SHIM
#include <string>

#include "v2_loftr.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    typedef const unsigned short* ch;
    typedef const int* ci;
    if (n == "la_kv_f32")
        LAUNCH(la_kv_f32, G, B, A<cf>(a, 0), A<cf>(a, 1), A<int>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<float*>(a, 8));
    else if (n == "la_kv_f16")
        LAUNCH(la_kv_f16, G, B, A<ch>(a, 0), A<ch>(a, 1), A<int>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<float*>(a, 8));
    else if (n == "la_q_f32")
        LAUNCH(la_q_f32, G, B, A<cf>(a, 0), A<int>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<float>(a, 9), A<float*>(a, 10));
    else if (n == "la_q_f16")
        LAUNCH(la_q_f16, G, B, A<ch>(a, 0), A<int>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<float>(a, 9), A<unsigned short*>(a, 10));
    else if (n == "la_small_f32")
        LAUNCH(la_small_f32, G, B, A<cf>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<int>(a, 9), A<float>(a, 10), A<float*>(a, 11));
    else if (n == "la_small_f16")
        LAUNCH(la_small_f16, G, B, A<ch>(a, 0), A<ch>(a, 1), A<ch>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<int>(a, 9), A<float>(a, 10), A<unsigned short*>(a, 11));
    else if (n == "ln_cat_f32")
        LAUNCH(ln_cat_f32, G, B, A<cf>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<int>(a, 4), A<float>(a, 5), A<float*>(a, 6));
    else if (n == "ln_cat_f16")
        LAUNCH(ln_cat_f16, G, B, A<cf>(a, 0), A<ch>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<int>(a, 4), A<float>(a, 5), A<unsigned short*>(a, 6));
    else if (n == "ln_add_f32")
        LAUNCH(ln_add_f32, G, B, A<cf>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<int>(a, 4), A<float>(a, 5), A<float*>(a, 6));
    else if (n == "ln_add_f16")
        LAUNCH(ln_add_f16, G, B, A<cf>(a, 0), A<ch>(a, 1), A<cf>(a, 2), A<cf>(a, 3), A<int>(a, 4), A<float>(a, 5), A<float*>(a, 6));
    else if (n == "fine_match_f32")
        LAUNCH(fine_match_f32, G, B, A<cf>(a, 0), A<cf>(a, 1), A<int>(a, 2), A<int>(a, 3), A<int>(a, 4), A<float>(a, 5), A<float*>(a, 6));
    else if (n == "unfold_gather_f32")
        LAUNCH(unfold_gather_f32, G, B, A<cf>(a, 0), A<ci>(a, 1), A<int>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<float*>(a, 9));
    else if (n == "unfold_gather_f16")
        LAUNCH(unfold_gather_f16, G, B, A<ch>(a, 0), A<ci>(a, 1), A<int>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5), A<int>(a, 6), A<int>(a, 7), A<int>(a, 8),
               A<unsigned short*>(a, 9));
    else
        return "unknown kernel";
    return nullptr;
}
