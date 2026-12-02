# Implementing Intel Flash Attention & XMX Optimization for SYCL on 2× Intel Arc B580

This guide outlines the architectural approach and implementation steps for porting custom Intel Flash Attention and XMX (Systolic Array) hardware optimizations to the `llama.cpp` SYCL backend, targeted specifically at a dual Intel Arc B580 (Battlemage / BMG G21, 2× 12GB VRAM) setup.

---

## 1. Architectural Strategy

On Intel Battlemage (B580), peak prefill performance relies on two hardware features:
1. **XMX (Matrix Engines):** Systolic arrays capable of high-throughput half-precision (`fp16` / `bf16`) matrix multiplication.
2. **Sub-group barriers & Shared Local Memory (SLM):** Fusing the attention softmax and scaling steps inside fast on-chip SRAM to eliminate round-trips to global VRAM.

While Vulkan uses GLSL compute shaders (`.comp`), the **SYCL backend** uses C++ template-based SYCL kernels compiled via `dpcpp` or `icpx`, interacting directly with **oneDNN** primitives or custom SYCL sub-group extensions.

---

## 2. Step-by-Step Implementation Plan

### Step 1: Enable SYCL Sub-group Matrix Multiply (DPAS / XMX)
For GEMM operations in `ggml-sycl.cpp`, ensure XMX hardware instructions are targeted for BMG G21 (`gen12` / `xe2` architecture flags):
- Pass architecture flags in CMake: `-DCMAKE_CXX_FLAGS="-fsycl -Xsycl-target-backend=spir64 -device bmg"`
- Modify `ggml-sycl.cpp` GEMM kernels to utilize `sycl::ext::intel::matrix::matrixed_multiply` or dispatch via **oneDNN** gemm primitives which auto-vectorize to XMX.

### Step 2: Implement Fused Flash Attention in `ggml-sycl.cpp`
1. Locate the SYCL attention kernel implementation in `ggml-sycl.cpp` (typically under `ggml_sycl_flash_attn`).
2. Replace the standard multi-pass attention (Q×K^T $\rightarrow$ Softmax $\rightarrow$ Score×V) with a tiled single-pass online softmax Flash Attention kernel inspired by the Vulkan custom FA shader:
   - Load blocks of $Q$, $K$, and $V$ into **SLM (Shared Local Memory)**.
   - Compute running max and sum for online softmax scaling within each thread group.
   - Execute sub-group reductions using `sycl::shift_left` or `sycl::reduce_over_group`.

### Step 3: Configure Multi-Device Tensor/Layer Parallelism for 2× B580
To run large models (like Qwen 3.8B 27B) across 2× B580 cards using SYCL:
1. Initialize multiple SYCL queues targeting each device (`sycl::device` enumeration).
2. Implement split-buffer tensor parallelism (`-sm row` or `-sm layer`) in `ggml-sycl.cpp` by managing inter-device peer-to-peer (P2P) transfers or host-staging buffers across the PCIe bus.

---

## 3. Example SYCL Fused Attention Kernel Skeleton

```cpp
// Conceptual skeleton for SYCL Flash Attention tile processing on Battlemage XMX
using sycl::access;
using sycl::ext::oneapi::sub_group;

void sycl_flash_attn_kernel(
    sycl::nd_item<2> item,
    const hvl_float16 * Q,
    const hvl_float16 * K,
    const hvl_float16 * V,
    hvl_float16 * Out,
    int seq_len, int head_dim
) {
    // Local memory tile allocation
    sycl::local_accessor<hvl_float16, 2> l_k(sycl::range<2>(BLOCK_SIZE, HEAD_DIM), item.get_local_range());
    sycl::local_accessor<hvl_float16, 2> l_v(sycl::range<2>(BLOCK_SIZE, HEAD_DIM), item.get_local_range());

    sub_group sg = item.get_sub_group();
    
    // Online softmax accumulators stored in registers
    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Tiled loop over sequence blocks
    for (int block = 0; block < seq_len; block += BLOCK_SIZE) {
        // Cooperative load into SLM
        // ... load K and V tiles ...
        item.barrier(sycl::access::fence_space::local_space);

        // Compute Q * K^T using sub-group matrix operations / XMX
        // Apply online softmax update: m_new = max(m_i, m_block)
        
        item.barrier(sycl::access::fence_space::local_space);
    }
}
```

---

## 4. Build and Test Instructions

1. **Configure CMake with SYCL:**
   ```bash
   cmake -B build/sycl -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx ..
   ```
2. **Compile:**
   ```bash
   cmake --build build/sycl --config Release -j$(nproc)
   ```
3. **Run Benchmark / Server on 2× B580:**
   ```bash
   ./build/sycl/bin/llama-server -m model.gguf --device SYCL0,SYCL1 -sm layer -ts 0.5,0.5 -fa on -c 192512
   ```
