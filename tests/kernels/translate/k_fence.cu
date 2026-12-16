// A comparison of doubles whose predicate a branch reads after a store and a fence (__threadfence():
// MEMBAR.SC.GPU, then ERRBAR, whose scheduling field is DRAIN, then CCTL.IVALL), as cuSOLVER's
// triangular solves have it. NVIDIA's compilers put the branch 12 cycles after the DSETP there, for
// sm_70 and for sm_75, where Volta's own code otherwise keeps a guard 15 cycles from a DSETP.
//   toolkits/cuda-12.9.2/bin/nvcc -allow-unsupported-compiler -arch=sm_70 -O3 -cubin -o k_fence.sm70.cubin k_fence.cu
//   toolkits/cuda-13.5.0/bin/nvcc -arch=sm_75 -O3 -cubin -o k_fence.sm75.cubin k_fence.cu
// taken[i] is 1 where x[i] is 1 (the branch not taken), and stays as it was elsewhere.

extern "C" __global__ void k_fence_double(int* taken, double* stored, const double* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double v = x[i] - 1.0;
    *(volatile double*)&stored[i] = v;
    __threadfence();
    if (v != 0.0)
        return;
    taken[i] = 1;
}

// The same with a pair (one store of 128 bits, two comparisons, the second ORed into the first).
extern "C" __global__ void k_fence_double2(int* taken, double2* stored, const double2* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double2 v = x[i];
    v.x -= 1.0;
    v.y -= 2.0;
    asm volatile("st.volatile.global.v2.f64 [%0], {%1, %2};" ::"l"(stored + i), "d"(v.x), "d"(v.y) : "memory");
    __threadfence();
    if (v.x != 0.0 || v.y != 0.0)
        return;
    taken[i] = 1;
}
