/*
A naive matrix multiplication kernel

Example:
A = [[1, 2],
     [3, 4],
     [5, 6]]

B = [[7,  8,  9],
     [10, 11, 12]]

C = A * B = [[1 * 7 + 2 * 10, 1 * 8 + 2 * 11, 1 * 9 + 2 * 12],
             [3 * 7 + 4 * 10, 3 * 8 + 4 * 11, 3 * 9 + 4 * 12],
             [5 * 7 + 6 * 10, 5 * 8 + 6 * 11, 5 * 9 + 6 * 12]]

C         = [[27, 30, 33],
             [61, 68, 51],
             [95, 104, 107]]
*/

#include <cuda.h>
#include <stdio.h>
#include <time.h>

#define M 256 // # of rows in A
#define K 512 // # of cols in A and rows in B
#define N 256 // # of cols in B
#define BLOCK_SIZE 2

//>>>> HELPER FUNCTIONS >>>>//
// Initialize a matrix A with N random floats from 0 - 10
void random_floats_matrix(float *A, int row, int col) {
  for (int i = 0; i < row * col; i++) {
    A[i] = rand() / float(RAND_MAX) * 10.0;
  }
}

// Measure execution time
double get_time() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
//<<<< HELPER FUNCTIONS <<<<//
void matmul_cpu_2(float *A, float *B, float *C, int m, int k, int n) {

  for (int i = 0; i < m; i++) {

    for (int j = 0; j < n; j++) {

      float sum = 0.0f;

      for (int l = 0; l < k; l++) {

        sum += A[i * k + l] * B[l * n + j];
      }

      C[i * n + j] = sum;
    }
  }
}
// CPU matrix multiplication
// (M x K) @ (K x N) -> (M x N)
void matmul_cpu(const float *A, const float *B, float *C, int m, int k, int n) {
  for (int r = 0; r < m; r++) {
    for (int c = 0; c < n; c++) {
      float sum = 0.0f;

      for (int l = 0; l < k; l++) {
        // A[r * k + l]
        // -> r * k = shifts to the start of the rth row
        // -> + l = add l offset to get idx

        // B[l * n + c]
        // -> l * n = shifts to the start of the lth col
        // -> + c = adds c offset to get idx
        sum += A[r * k + l] * B[l * n + c];
      }

      // C[r * n + c]
      // -> r * n = shifts to the start of the rth row
      // -> + c = adds c offset to get idx
      C[r * n + c] = sum;
    }
  } // for each row in A
}

// GPU matrix multiplication
// (M x K) @ (K x N) -> (M x N)
__global__ void matmul_gpu(const float *A, const float *B, float *C, int m,
                           int k, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < m && col < n) {
    float sum = 0.0f;
    for (int l = 0; l < k; l++) {
      sum += A[row * k + l] * B[l * n + col];
    }

    C[row * n + col] = sum;
  }
}

int main() {
  double start_time, end_time;
  float *h_A, *h_B, *h_C;
  float *d_A, *d_B, *d_C;
  int size_A = M * K * sizeof(float);
  int size_B = K * N * sizeof(float);
  int size_C = M * N * sizeof(float);

  // Init CUDA runtime
  cudaFree(0);

  // Allocate host memory
  h_A = new float[size_A];
  h_B = new float[size_B];
  h_C = new float[size_C];

  // Init input data
  random_floats_matrix(h_A, M, K);
  random_floats_matrix(h_B, K, N);

  // Allocate device memory
  cudaMalloc(&d_A, size_A);
  cudaMalloc(&d_B, size_B);
  cudaMalloc(&d_C, size_C);

  // 1) Copy input data to device
  cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);

  // 2) Execute kernel
  // M x N blocks in grid w/ BLOCK_SIZE x BLOCK_SIZE threads in each block
  dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
  dim3 blocksPerGrid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
                     (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

  // Benchmark GPU implementation
  start_time = get_time();
  matmul_gpu<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, K, N);
  end_time = get_time();
  double gpu_time = end_time - start_time;

  // Benchmark CPU implementation
  start_time = get_time();
  matmul_cpu(h_A, h_B, h_C, M, K, N);
  end_time = get_time();
  double cpu_time = end_time - start_time;

  // Print Results
  printf("CPU time: %fms\n", cpu_time);
  printf("GPU time: %fms\n", gpu_time);
  printf("Speedup: %fx\n", cpu_time / gpu_time);

  // 3) Copy result data to host
  cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);

  // Free memory
  free(h_A);
  free(h_B);
  free(h_C);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  return 0;
}
