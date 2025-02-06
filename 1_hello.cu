/*
A simple Hello World CUDA Kernel that prints out the blockId and threadId.
Introduces the GPU kernel function, kernel launch, and GPU/CPU synchronization.
*/

#include <stdio.h>
#include <cuda.h>

// __global__ indicates it is a GPU kernel function
__global__ void hello(){
    printf("Hello from block: %u, thread %u\n", blockIdx.x, threadIdx.x);
}

int main() {
    hello<<<2,2>>>(); 
    cudaDeviceSynchronize(); // synchronizes the GPU buffer with the CPU
                             // to wait for GPU to finish work before terminating.
    return 0;
}
