# MoE FP8 Block 量化对齐问题

## 问题描述

使用 vLLM 部署 MoE FP8 量化模型（如 `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`）时，在 8 卡 TP（Tensor Parallel）配置下依次遇到两个错误：

### 错误一：FP8 block 量化对齐失败

```
ValueError: The output_size of gate's and up's weight = 192 is not divisible
by weight quantization block_n = 128.
```

### 错误二：nvcc 缺失导致 TensorRT-LLM deep_gemm JIT 编译失败

在通过 `--enable-expert-parallel` 修复错误一后，出现：

```
sh: 1: nvcc: not found
RuntimeError: Assertion failed: !cubin.empty() || isPathValid(path_)
```

---

## 根因分析

### 错误一：intermediate_size / TP 不满足 block 对齐

模型的关键参数（来自 `config.json`）：

- `moe_intermediate_size`: **1536**（每个专家的中间层维度）
- `quantization_config.weight_block_size`: **[128, 128]**（即 block_n=128, block_k=128）

FP8 block-wise 量化要求权重分片后的维度必须能被 `block_n` 整除。在 vLLM 中（`vllm/model_executor/layers/quantization/fp8.py`），加载权重时会校验：

```python
if self.block_quant:
    block_n, block_k = self.weight_block_size[0], self.weight_block_size[1]
    if intermediate_size_per_partition % block_n != 0:
        raise ValueError(...)
```

TP=8 时，`intermediate_size_per_partition = 1536 / 8 = 192`，而 `192 % 128 = 64 ≠ 0`，触发报错。

| TP | partition | % block_n | 结果 |
|----|-----------|-----------|------|
| 1  | 1536      | 0         | OK   |
| 2  | 768       | 0         | OK   |
| 4  | 384       | 0         | OK   |
| **8** | **192** | **64**    | **FAIL** |

### 错误二：EP 触发了依赖 nvcc 的 MoE 后端

vLLM 中 EP（Expert Parallel）和 TP 对 MoE 层是互斥的。开启 `--enable-expert-parallel` 后，MoE 层的 `tp_size=1`，`ep_size=8`，分片问题解决。

但 vLLM 的 MoE 后端选择逻辑（`vllm/model_executor/layers/fused_moe/oracle/fp8.py`）中：

```python
# On Hopper for Block Fp8, prefer Triton for TP and FI CUTLASS for EP.
if ep_size > 1:
    _move_to_front(backends, FLASHINFER_CUTLASS)   # EP → 选 FLASHINFER_CUTLASS
else:
    _move_to_front(backends, TRITON)                # 纯 TP → 选 TRITON
```

- **纯 TP**（4 卡时）：选 `TRITON` 后端，纯 Python JIT，不依赖 nvcc
- **开 EP**（8 卡时）：选 `FLASHINFER_CUTLASS` 后端，内部调用 TensorRT-LLM deep_gemm，需要 nvcc 做 CUDA kernel JIT 编译

环境中 `nvcc` 不在 PATH 中 → JIT 失败 → 断言错误。

---

## 解决方案

### 方案一（推荐）：EP + 强制 Triton 后端

```bash
vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --moe-backend triton
```

- `--enable-expert-parallel`：MoE 层不分片，解决 block 对齐问题
- `--moe-backend triton`：强制使用 Triton 后端，不依赖 nvcc

### 方案二：让 nvcc 可用

```bash
# 查找 nvcc 位置
find / -name nvcc 2>/dev/null

# 加入 PATH
export PATH=/usr/local/cuda/bin:$PATH
```

这样 EP 选中的 FLASHINFER_CUTLASS 后端也能正常 JIT 编译。

### 方案三：使用 TP=4 + PP=2

```bash
vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 2
```

TP=4 时 `1536 / 4 = 384`，能被 128 整除，不需要 EP，自动走 Triton 后端。

---

## 预防措施：部署前兼容性检查

部署前可以通过模型的 `config.json` 提前验证。所需数据：

- `moe_intermediate_size`（MoE 模型）或 `intermediate_size`（Dense 模型）
- `quantization_config.weight_block_size`

获取方式：

```bash
# HuggingFace API
curl -s https://huggingface.co/<model_id>/raw/main/config.json | python3 -m json.tool
```

检查公式：

```
# 不开 EP 时
partition = moe_intermediate_size / tp_size
要求: partition % block_n == 0 且 partition % block_k == 0

# 开 EP 时（MoE 层 tp=1，不分片）
partition = moe_intermediate_size
通常天然满足对齐要求
```

自动化决策伪代码：

```python
def plan_deployment(model_id, num_gpus):
    config = fetch_config(model_id)
    is_moe = "num_experts" in config or "num_local_experts" in config
    intermediate = config.get("moe_intermediate_size") if is_moe else config.get("intermediate_size")
    block_size = config.get("quantization_config", {}).get("weight_block_size")

    result = {"tp": num_gpus, "ep": False, "moe_backend": "auto"}

    # 非 block FP8 量化，无需处理
    if not block_size:
        return result

    block_n = block_size[0]

    # 非 MoE 模型
    if not is_moe:
        assert (intermediate // num_gpus) % block_n == 0
        return result

    # MoE：纯 TP 是否对齐
    if (intermediate // num_gpus) % block_n == 0:
        return result

    # 纯 TP 不对齐 → 开 EP
    result["ep"] = True

    # EP 会触发 FLASHINFER_CUTLASS → 需要 nvcc
    if not shutil.which("nvcc"):
        result["moe_backend"] = "triton"

    return result
```

---

## 为什么会遇到这个问题

这个问题本质上是**三个独立特性交叉产生的兼容性问题**：

1. **MoE 架构**：每个专家的 `intermediate_size` 可能很小（如 1536），不像 Dense 模型那样通常设计为 2 的幂次或大数
2. **Block-wise FP8 量化**：引入了 block 对齐约束（block_n=128），这在 per-tensor 量化中不存在
3. **Tensor Parallelism**：对权重做维度切分，进一步缩小 partition 大小

三者叠加后，小的 `intermediate_size` 在较大 TP 下很容易不满足对齐要求。而 EP 作为替代方案又引入了 MoE 后端切换的问题。

---

## 建议扩充的知识领域

| 领域 | 为什么重要 | 学习方向 |
|------|-----------|---------|
| **量化原理** | 理解 per-tensor vs block-wise vs group-wise 的区别，知道什么时候会有对齐约束 | FP8 (E4M3/E5M2) 标准、block quantization scale 的存储方式 |
| **MoE 并行策略** | TP/EP/DP 的关系，以及为什么 EP 开启后 MoE 层的 TP=1 | vLLM 的 `FusedMoEParallelConfig`、Megatron-LM 的 MoE 并行论文 |
| **GPU Kernel 后端** | 不同 MoE kernel 后端（Triton / CUTLASS / deep_gemm）的依赖和适用场景 | Triton 编程、CUTLASS 基础、TensorRT-LLM 架构 |
| **CUDA 工具链** | nvcc / CUDA runtime vs driver API 的区别，JIT 编译机制 | CUDA Toolkit 安装、`nvidia-smi` vs `nvcc` 的关系 |
| **vLLM 配置体系** | 熟悉 vLLM 的 CLI 参数、环境变量、kernel config 之间的优先级关系 | `vllm serve --help`、`vllm/envs.py`、`vllm/config/kernel.py` |
