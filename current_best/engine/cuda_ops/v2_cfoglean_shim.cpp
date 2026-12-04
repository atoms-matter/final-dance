// Test-only CPU build of v2_cfoglean.cu (see v2_cfogncc_shim.cpp).
#define GEOLOC_SHIM
#include <string>

#include "v2_cfoglean.cu"

template <class T> static T A(void** a, int i) { return *(T*)a[i]; }

extern "C" const char* v2l_shim_run(const char* name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** a) {
    const dim3 G(gx, gy, gz), B(bx, by, bz);
    const std::string n(name);
    typedef const float* cf;
    if (n == "v2l_cmul_sum")
        LAUNCH(v2l_cmul_sum, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4), A<int>(a, 5));
    else if (n == "v2l_prod_w")
        LAUNCH(v2l_prod_w, G, B, A<float*>(a, 0), A<cf>(a, 1), A<cf>(a, 2), A<int>(a, 3), A<int>(a, 4));
    else if (n == "v2l_sqsub")
        LAUNCH(v2l_sqsub, G, B, A<float*>(a, 0), A<cf>(a, 1), A<float>(a, 2), A<int>(a, 3), A<int>(a, 4));
    else
        return "unknown kernel";
    return nullptr;
}
