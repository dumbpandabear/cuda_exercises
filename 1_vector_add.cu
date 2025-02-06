/*
A vector addition CUDA Kernel.

Example:
A = [1, 2, 3, 4, 5]
B = [6, 7, 8, 9, 10]
C = A + B = [7, 9, 11, 13, 15]
*/

#include <cuda.h>
#include <stdio.h>
#include <time.h>

// Define num. of elements
#define N 10000000
#define size N * sizeof(float)

//>>>> HELPER FUNCTIONS >>>>//
// Initialize an array A with N random floats from 0 - 10
void random_floats(float *A) {
  for (int i = 0; i < N; i++) {
    A[i] = rand() / float(RAND_MAX) * 10.0;
  }
}

// Helper function to print an array
void print_array(const float *A) {
  for (int i = 0; i < N; i++) {
    printf("%f, ", A[i]);
  }

  printf("\n");
}

// Measure execution time
double get_time() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
//<<<< HELPER FUNCTIONS <<<<//

// CPU vector addition
void vector_add_cpu(const float *A, const float *B, float *C) {
  for (int i = 0; i < N; i++) {
    C[i] = A[i] + B[i];
  }
  return;
}

// GPU vector addition
__global__ void vector_add_gpu(const float *A, const float *B, float *C,
                               int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    C[i] = A[i] + B[i];
}

int main() {
  double start_time, end_time;
  float *h_A, *h_B, *h_C;
  float *d_A, *d_B, *d_C;

  // Force CUDA runtime start
  cudaFree(0);

  // Allocate host memory
  h_A = new float[N];
  h_B = new float[N];
  h_C = new float[N];

  // Initialize input data
  random_floats(h_A);
  random_floats(h_B);

  // Allocate device memory
  cudaMalloc(&d_A, size);
  cudaMalloc(&d_B, size);
  cudaMalloc(&d_C, size);

  // 1) Copy input data to device
  cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

  // 2) Execute kernel
  // Each block will have its own index to compute
  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) /
                      threadsPerBlock; // Always round up even if
                                       // N is not perfectly divisible

  // Benchmark GPU implementation
  start_time = get_time();
  vector_add_gpu<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
  end_time = get_time();
  double gpu_time = end_time - start_time;

  // Benchmark CPU implementation
  start_time = get_time();
  vector_add_cpu(h_A, h_B, h_C);
  end_time = get_time();
  double cpu_time = end_time - start_time;

  // Print Results
  printf("CPU time: %fms\n", cpu_time);
  printf("GPU time: %fms\n", gpu_time);

  // 3) Copy result data to host
  cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
  printf("A[0] = %f\n", h_A[0]);
  printf("B[0] = %f\n", h_B[0]);
  printf("C[0] = %f\n", h_C[0]);

  // Free memory
  free(h_A);
  free(h_B);
  free(h_C);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
}
