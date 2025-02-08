# cuBLAS Library
cuBLAS is CUDA Basic Linear Algebra Subroutines library.

SGEMM (Single Precision General Matrix Multiplication) and HGEMM (Half Precision) are highly optimized subroutines for matrix multiplications.

# To run
```bash
nvcc matrix_mul_cublas.cu -ccbin g++-11 -lcublas -o matrix_mul_cublas
./matrix_mul_cublas
```
