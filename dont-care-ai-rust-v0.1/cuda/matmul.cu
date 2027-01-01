#include <cuda_runtime.h>
#include <stddef.h>

__global__ void dcai_mm_kernel(const float* a, const float* b, float* o,
                               int m, int n, int k, int mode) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    float sum = 0.0f;
    for (int q = 0; q < k; ++q) {
        float av = mode == 2 ? a[q * m + row] : a[row * k + q];
        float bv = mode == 1 ? b[col * k + q] : b[q * n + col];
        sum += av * bv;
    }
    o[row * n + col] = sum;
}

extern "C" int dcai_cuda_device_count(int* count) {
    cudaError_t e = cudaGetDeviceCount(count);
    return (int)e;
}

extern "C" int dcai_cuda_matmul(const float* a, const float* b, float* out,
                                int m, int n, int k, int mode, int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return (int)e;
    float *da = nullptr, *db = nullptr, *doo = nullptr;
    size_t asz = (size_t)m * k * sizeof(float);
    size_t bsz = (size_t)k * n * sizeof(float);
    size_t osz = (size_t)m * n * sizeof(float);
    if ((e = cudaMalloc(&da, asz)) != cudaSuccess) goto cleanup;
    if ((e = cudaMalloc(&db, bsz)) != cudaSuccess) goto cleanup;
    if ((e = cudaMalloc(&doo, osz)) != cudaSuccess) goto cleanup;
    if ((e = cudaMemcpy(da, a, asz, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((e = cudaMemcpy(db, b, bsz, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (m + 15) / 16);
        dcai_mm_kernel<<<grid, block>>>(da, db, doo, m, n, k, mode);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) goto cleanup;
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) goto cleanup;
    e = cudaMemcpy(out, doo, osz, cudaMemcpyDeviceToHost);
cleanup:
    if (da) cudaFree(da);
    if (db) cudaFree(db);
    if (doo) cudaFree(doo);
    return (int)e;
}
