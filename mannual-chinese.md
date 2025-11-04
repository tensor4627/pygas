# GPU-MetaD 中文手册
## 介绍
GPU-MetaD 是基于 GPUMD 开发的增强采样动力学插件。支持多种增强采样方案，如伞采样、元动力学采样等。

GPU-MetaD 控制程序 pygas 通过 python 编写，主要使用库为 pytorch。与 GPUMD 通过 libtorch-c++ 链接。


## 安装与使用
程序安装使用包含两个部分，包括包含 GPU-MetaD 接口的 GPUMD 程序编译（下称 GPUMD-Torch）和 python 控制程序 pygas 的安装。

### GPUMD-Torch 的安装
#### 从源码编译
使用我们提供的 CMakeLists, 您可以方便地从源码编译。您需要下载与您本地工作环境的 pytorch 版本一致的 libtorch-c++ 版本，并修改 CMakeLists 中对应的路径。

```
# Specify the Python environment
set(PYTHON_INCLUDE  path/to/your_python)
set(PYTHON_LIB path/to/your_python_lib)

# Set the libtorch path
list(APPEND CMAKE_PREFIX_PATH "/home/tensor/software/libtorch/share/cmake/Torch")
```
