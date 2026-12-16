// A direct call whose return address is the program counter of a LEPC immediately before it:
// the shape of some direct calls in NVIDIA's sm_75 libraries (cuBLASLt 13.5, cuDNN). nvcc gives
// a direct call a MOV of the return address; tests/kernels/translate/make_lepc_cubin.py turns
// that MOV into the LEPC and the callee's RET.REL into RET.ABS on its register, choosing a
// register pair that nothing else of the function uses (`LEPC Rd` writes Rd:Rd+1, and
// `RET.ABS` reads the pair), so that k_lepc.sm75.cubin has the shape without being NVIDIA's code
// and computes the same result. The other k_lepc.*.sm75.cubin are the cases that the script
// makes from the same build and that the translators must refuse (its docstring has the nvcc
// command and each case); k_lepc.upper-written is the first build of the pair, on R4:R5, which
// the callee writes (IADD3 R5).
#include <stdint.h>

__device__ __noinline__ int32_t dev_lepc_inc(int32_t x) {
    return x + 1;
}

extern "C" __global__ void k_lepc(int32_t* out, const int32_t* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = dev_lepc_inc(in[i]);
    }
}
