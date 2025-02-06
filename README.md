# Introduction
This repo contains a series of CUDA kernels to learn about GPU programming and optimizations.

# Setup
Setup [CUDA toolkit + PyTorch on WSL2](https://github.com/cherifsid/Setting-Up-CUDA-11.8-and-PyTorch-with-NVIDIA-537-Driver-on-WSL2)

# Compiling + Run
To compile and run e.g. `hello.cu`:

```bash
nvcc hello.cu -ccbin g++-11 && ./a.out 
```
