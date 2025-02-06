/*
A vector addition CUDA Kernel.
*/

#include <chrono>
#include <cuda.h>
#include <iostream>
#include <stdio.h>

// Define num. of elements
#define N 10000000
#define size N * sizeof(float)

// For timing cuda vs regular vector addition
using std::chrono::duration;
using std::chrono::high_resolution_clock;
using std::chrono::milliseconds;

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
//<<<< HELPER FUNCTIONS <<<<//

// CUDA Kernel
__global__ void VecAdd(const float *A, const float *B, float *C) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    C[i] = A[i] + B[i];
}

// CUDA vector addition
// Allocate the device memory
// 1) Copy host memory to device memory for computations
// 2) Kernel Launch: Invoke the CUDA Kernel for vector addition
// 3) Copy device memory to host memory for results
// Free device memory
void cuda_vector_add(const float *h_A, const float *h_B, float *h_C) {
  // Allocate arrays in device memory
  float *d_A;
  cudaMalloc(&d_A, size); // the address of the pointer d_a is passed
                          // because cudaMalloc modifies the pointer
                          // to point to the newly allocated device memory.

  float *d_B;
  cudaMalloc(&d_B, size);

  float *d_C;
  cudaMalloc(&d_C, size);

  // 1) Copy input arrays from host memory to device memory
  cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

  // 2) Kernel Launch
  // Launch N=10 blocks w/ 1 thread each
  // Each block will have its own index to compute
  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) /
                      threadsPerBlock; // Always round up even if
                                       // N is not perfectly divisible
  VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);

  // 3) Copy result array from device memory to host memory
  cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

  // Cleanup memory (takes extra time)
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
}

// Regular vector addition
void vector_add(const float *A, const float *B, float *C) {
  for (int i = 0; i < N; i++) {
    C[i] = A[i] + B[i];
  }
  return;
}

// Solution
void solution() {
  const int DSIZE = N;
  const int block_size = 256;
  float *h_A, *h_B, *h_C, *d_A, *d_B, *d_C;

  h_A = new float[DSIZE];
  h_B = new float[DSIZE];
  h_C = new float[DSIZE];
  for (int i = 0; i < DSIZE; i++) {
    h_A[i] = rand() / (float)RAND_MAX;
    h_B[i] = rand() / (float)RAND_MAX;
    h_C[i] = 0;
  }

  cudaMalloc(&d_A, DSIZE * sizeof(float));
  cudaMalloc(&d_B, DSIZE * sizeof(float));
  cudaMalloc(&d_C, DSIZE * sizeof(float));

  cudaMemcpy(d_A, h_A, DSIZE * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, DSIZE * sizeof(float), cudaMemcpyHostToDevice);
  // cuda processing sequence step 1 is complete

  VecAdd<<<(DSIZE + block_size - 1) / block_size, block_size>>>(d_A, d_B, d_C);
  // cuda processing sequence step 2 is complete

  cudaMemcpy(h_C, d_C, DSIZE * sizeof(float), cudaMemcpyDeviceToHost);
  // cuda processing sequence step 3 is complete
}

// Setup host and device memory and initialize host input data
int main() {
  // Allocate arrays in host memory
  float *h_A = new float[N];
  float *h_B = new float[N];
  float *h_C = new float[N];

  // Initialize host input vectors with random numbers
  for (int i = 0; i < N; i++) {
    h_A[i] = rand() / (float)RAND_MAX;
    h_B[i] = rand() / (float)RAND_MAX;
    h_C[i] = 0;
  }

  // Force CUDA context creation (runtime, memory, scheduling)
  // to time runs without the CUDA creation overhead
  cudaFree(0);

  // Time both cuda and regular vector additions
  auto cuda_t1 = std::chrono::high_resolution_clock::now();
  cuda_vector_add(h_A, h_B, h_C);
  auto cuda_t2 = std::chrono::high_resolution_clock::now();

  auto reg_t1 = std::chrono::high_resolution_clock::now();
  vector_add(h_A, h_B, h_C);
  auto reg_t2 = std::chrono::high_resolution_clock::now();

  auto sol_t1 = std::chrono::high_resolution_clock::now();
  solution();
  auto sol_t2 = std::chrono::high_resolution_clock::now();

  duration<double, std::milli> cuda_ms_double = cuda_t2 - cuda_t1;
  std::cout << "CUDA Time: " << cuda_ms_double.count() << "ms\n";

  duration<double, std::milli> reg_ms_double = reg_t2 - reg_t1;
  std::cout << "Regular Time: " << reg_ms_double.count() << "ms\n";

  duration<double, std::milli> sol_ms_double = sol_t2 - sol_t1;
  std::cout << "Solution Time: " << sol_ms_double.count() << "ms\n";

  // Print vectors to verify result
  // printf("A = ");
  // print_array(h_A);

  // printf("B = ");
  // print_array(h_B);

  // printf("C = ");
  // print_array(h_C);

  // Cleanup host memory
  free(h_A);
  free(h_B);
  free(h_C);
  return 0;
}
