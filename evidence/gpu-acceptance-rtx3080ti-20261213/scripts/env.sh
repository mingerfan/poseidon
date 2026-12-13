# Source this for the session toolchain: user-space CUDA 12.2 + CMake 3.28.1, sm_86.
export CUDA_HOME=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2
export CUDAToolkit_ROOT=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2
export CUDACXX=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2/bin/nvcc
export CUDAToolkit_TARGET_DIR=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2
export CMAKE_CUDA_ARCHITECTURES=86
export CMAKE_PREFIX_PATH=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/prefix
export PATH=/home/tjj/Downloads/tangjiajian_linux_backup/.cache/JetBrains/RemoteDev/dist/3d8b36b2566c3_CLion-241.14494.229/bin/cmake/linux/x64/bin:/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2/bin:$PATH
export LD_LIBRARY_PATH=/tmp/poseidon-gpu-acceptance-rtx3080ti-20261213/cuda-redist/cuda-12.2/lib64:${LD_LIBRARY_PATH:-}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
