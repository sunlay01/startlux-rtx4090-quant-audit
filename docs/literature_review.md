# 大模型推理优化文献综述与实战指南（2023–2026）

> **定位**：面向大模型推理新手快速建立第一性原理心智模型，同时精准对标工业界核心推理算法/系统岗 JD（Roofline 瓶颈定位、端到端评测、KV Cache/调度、量化/混合精度、投机解码、Triton/CUDA Profiling）的实战手册。

---

## 一、一图看懂大模型推理核心心智模型

### 1.1 Prefill vs Decode：Roofline 模型与算术强度（Arithmetic Intensity）

理解大模型推理优化的第一性原理是 **Roofline Model** 与 **算术强度（$I = \text{FLOPs} / \text{Bytes}$）**。现代 GPU 的计算-访存拐点（**Ridge Point**，峰值算力与 HBM 带宽之比）通常在 $150\sim 300\text{ FLOPs/Byte}$ 量级（例如 H100 SXM5 稠密 FP16 约 $989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295$；A100 80GB 约 $312\text{ TFLOPS} / 2.0\text{ TB/s} \approx 156$；RTX 4090 稠密 FP16 约 $165\text{ TFLOPS} / 1.01\text{ TB/s} \approx 163$）。

```mermaid
flowchart LR
    subgraph Prefill["Prefill 阶段（首字生成 / TTFT 主导）"]
        P1["输入 B × L_in 个 Token<br/>大矩阵乘 GEMM"] --> P2["权重从 HBM 读 1 次被大量复用<br/>算术强度 I ≫ Ridge Point"]
        P2 --> P3["Compute-Bound（计算密集）<br/>瓶颈：Tensor Core 利用率"]
        P3 --> P4["核心优化手段：<br/>• W8A8 / FP8 / FP4 低精度 Tensor Core<br/>• FlashAttention-2/3 Tiling<br/>• Prefix Caching / RadixAttention<br/>• Chunked Prefill 防阻塞"]
    end

    subgraph Decode["Decode 阶段（逐字生成 / TPOT & ITL 主导）"]
        D1["自回归每步生成 1 个 Token<br/>窄矩阵/向量乘 GEMV / Skinny GEMM"] --> D2["B=1 FP16 时 I ≈ 1 FLOP/Byte<br/>远低于硬件 Ridge Point"]
        D2 --> D3["Memory-Bandwidth-Bound（访存密集）<br/>瓶颈：HBM 搬运权重 + 历史 KV Cache"]
        D3 --> D4["核心优化手段：<br/>• W4A16 权重量化（Marlin/Machete）<br/>• KV Cache 量化/稀疏/MLA<br/>• Continuous Batching 增大 B 摊薄权重<br/>• 投机解码（用闲置算力并行验证）"]
    end

    Prefill -->|"输出首 Token + 写入初始 KV Cache"| Decode
```

- **Prefill（Compute-Bound）**：线性层计算 $[B \cdot L_{\text{in}}, d] \times [d, d']$，当 $B \cdot L_{\text{in}} \ge 256$ 时权重访存被充分摊薄，算术强度迅速越过 Ridge Point，决定 **TTFT（Time To First Token）**。
- **Decode（Memory-Bandwidth-Bound）**：线性层退化为 $[B, d] \times [d, d']$。在 $B=1$、FP16 下，每读 $2\text{ Byte}$ 权重仅做 $2\text{ FLOPs}$，$I \approx 1\text{ FLOP/Byte}$，Tensor Core 绝大多数时间在空等 HBM 数据。每步生成延迟 **TPOT / ITL** 近似由下式决定：
  $$\text{TPOT} \approx \frac{\text{Model Weights Bytes} + \text{Active KV Cache Bytes}}{\text{HBM Effective Bandwidth}}$$

### 1.2 KV Cache 显存与带宽账本 + MoE 独特瓶颈

单 Token 在全模型所有层产生的 KV Cache 字节数为：
$$\text{KV Bytes/token} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{sizeof(dtype)}$$

- **容量墙（Capacity Wall）**：在长上下文（$32\text{K}\sim 1\text{M}$）与高并发下，KV Cache 显存迅速超过模型权重本身，直接卡死最大并发数 $B_{\max}$，阻断 Decode 通过增大 $B$ 获取吞吐红利的路径。
- **带宽墙（Bandwidth Wall）**：Linear 权重可在 Batch 内跨请求共享，但 Decode 阶段 Attention 必须为每个请求独立读取全部历史 KV Cache。当 $B \cdot L_{\text{ctx}}$ 很大时，读取 KV Cache 的 HBM 带宽开销反超模型权重，成为第一延迟来源。
- **MoE（Mixture-of-Experts）推理三大额外瓶颈**：
  1. **大 Batch 下访存恶化**：总参数极大（如 DeepSeek-V3 671B 总参、37B 激活），Batch 稍大时不同 Token 会激活几乎所有专家，仍需搬运海量冷/热专家权重，算术强度相比同激活量 Dense 模型暴跌；
  2. **All-to-All 小包通信放大**：多卡 Expert Parallelism（EP）下每层需 `Dispatch` + `Combine` 两次同步通信，Decode 小包延迟逐层累加；
  3. **专家负载倾斜（Load Imbalance）**：热点专家形成木桶效应 Straggler，拖慢整组 GPU 并导致 All-to-All Buffer 预留困难。

---

### 1.3 JD 第 4 条灵魂考点精讲：严格区分“模型变小”、“算子变快”与“端到端变快”

面试官最常追问的底层问题：**“你把模型压到了 4-bit / 手写了一个快 2 倍的 Triton 算子 / 把投机接受长度 $\tau$ 提高了 20%，为什么端到端延迟没降甚至更慢？”**

| 层次 | 常见表象（局部指标） | 为什么不能等同于“端到端变快”？（典型反例） |
| :--- | :--- | :--- |
| **1. 模型变小** | 参数量/权重文件体积缩小 $4\times$、KV 显存减半 | • **伪量化（Fake Quantization）**：只做截断模拟，无真实 Bit-packing 与融合反量化 Kernel，显存不降反增、推理更慢；<br>• **Unfused 反量化**：先读 2-bit/4-bit 解压写回 FP16 到 HBM，再由 GEMM/Attention 读出，总 HBM 读写不降反升；<br>• **KV 稀疏元数据开销**：每层新增小 Kernel 算 Top-K 选页与随机 Scatter/Gather，吞噬节省的带宽。 |
| **2. 算子变快** | 单个 GEMM / Attention Micro-benchmark 提速 $2\times$ | • **Amdahl 定律**：单算子仅占端到端耗时一小部分，Attention/Norm/RoPE/通信成为新瓶颈；<br>• **CUDA Graph 回退**：自定义算子引入动态 Shape/指针，导致 Serving 引擎回退 Eager Mode，CPU Python Dispatch 开销制造大量 GPU 空闲 Bubble；<br>• **Batch Size Crossover**：W4A16 Marlin 在 $B=1\sim 16$ 快 $3.5\times$，但高并发 $B \ge 64$ 进入 Compute-bound 后，反量化指令开销使其被 BF16/FP8 反超。 |
| **3. 端到端变快** | 真实推理引擎下 **TTFT / TPOT / ITL 下降** 或 **SLO Goodput 提升** 且 **下游精度达标** | 必须经过连续批处理调度、KV 内存管理、CUDA Graph 捕获与真实到达率压测的全链路验证，并由硬件 Profiler 证明瓶颈确实被消除而非转移。 |

#### 标准实验评估清单（面试/报告必备四维证据）
1. **精度维度（严禁只报 WikiText-2 PPL）**：
   - 基础语言建模：`WikiText-2 PPL`（仅作下限烟雾测试）；
   - 下游推理能力：`GSM8K`、`MATH-500`、`HumanEval` / `LiveCodeBench`（检验长 CoT 舍入误差级联放大）；
   - 长上下文保真度：`Needle-in-a-Haystack`、`LongBench`、`RULER`（检验 KV 压缩与低比特量化的长程检索崩塌）；
   - 投机解码分布无损性：同时汇报 $T=0$（Greedy）与 $T \in [0.6, 1.0]$（Sampling）下的下游得分或 KL 散度。
2. **延迟维度**：
   - `TTFT`（首字延迟，P50/P95/P99）；
   - `TPOT`（每输出 Token 平均延迟）与 `ITL`（Inter-Token Latency，重点看 P99 尖刺以暴露 Prefill 阻塞或回滚卡顿）。
3. **吞吐与服务效率维度**：
   - `End-to-End Throughput`（`tokens/s` 与 `req/s`）；
   - `Goodput`（满足指定 SLO 如 `TTFT < 1s` 且 `TPOT < 50ms` 下的最大有效并发 QPS）；
   - `Peak VRAM`（显存峰值与支持的最大 Batch Size）。
4. **硬件 Profiling 拆解（证明“为什么快/慢”）**：
   - **Nsight Systems (`nsys`) / PyTorch Profiler**：抓取端到端 Timeline，拆解 GEMM / Attention / Norm+RoPE / CPU Python Dispatch / CUDA Sync Bubble / PCIe H2D-D2H Overlap 占比；
   - **Nsight Compute (`ncu`)**：针对 Hotspot Kernel 核验 `SM Occupancy`、`Compute vs Memory Throughput (%)` 与实际 `dram__bytes_read`。

---

## 二、三大方向全景文献综述（2023–2026）

### 2.1 方向 A：推理系统优化（Serving 调度、KV Cache、MoE、Kernel）

**核心思想**：在不改变模型数学等价性（或可控稀疏/压缩）的前提下，围绕 **Roofline 硬件利用率**、**KV Cache 显存碎片与前缀复用**、**Prefill/Decode 相间干扰消除** 及 **异步流水线重叠** 进行系统与内核级重构。

| 细分领域 | 代表论文 / 系统 | 年份与会议 | 核心突破 | 主要局限 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Serving 调度** | **Orca** (Yu et al.) | OSDI 2022 | 提出 Iteration-level Scheduling（Continuous Batching），消除请求级批处理尾部空转 | 未解决 KV 显存碎片与 Prefill 阻塞 Decode |
| **KV 内存管理** | **vLLM / PagedAttention** (Kwon et al.) | SOSP 2023 | 分页虚拟内存管理 KV Cache，几乎消除显存碎片，大幅拉高并发 $B_{\max}$ | 原版大 Prefill 仍会阻塞同批 Decode |
| **混批与 PD 分离** | **Sarathi-Serve** / **DistServe** / **Splitwise** | OSDI / ISCA 2024 | Chunked Prefill 混批稳态化 ITL；PD Disaggregation 将计算密集与访存密集解耦优化 Goodput | PD 分离引入跨节点 KV Cache 传输带宽与集群配比复杂度 |
| **前缀复用与分层缓存** | **SGLang (RadixAttention)** / **Mooncake** / **Strata** | NeurIPS 2024 / FAST 2025 / OSDI 2026 | Radix Tree 自动复用多轮/Agent 共享前缀；Mooncake 与 Strata 将 KV 池扩展至分布式与分层存储 | 依赖真实负载存在前缀共享；长距离存储卸载受限于网络/PCIe 带宽 |
| **细粒度流水线** | **LoongServe** / **NanoFlow** | SOSP 2024 / OSDI 2025 | 弹性序列并行（长文本）；Nano-batch 拆分实现 Compute/Memory/Network 深度重叠 | 调度与 Kernel 切分复杂度高，对小 Batch 收益有限 |
| **KV 压缩与稀疏** | **H₂O** / **StreamingLLM** / **Quest** / **KIVI** / **DuoAttention** | 2023–2025 (NeurIPS/ICLR/ICML) | Heavy-Hitter 驱逐、Attention Sink、Query-Aware 分页稀疏、非对称 2-bit KV 量化、Retrieval/Streaming Head 分离 | 静态驱逐易损长程检索；动态索引与非融合反量化在小 Batch 易引入额外开销 |
| **原生架构级压缩** | **DeepSeek-V2/V3 MLA** & **DeepSeek NSA** / **ECHO** | 2024–2026 (arXiv / ACL 2025 Best Paper / OSDI 2026) | 低秩联合压缩 KV（MLA）与硬件对齐原生稀疏注意力（NSA），配合无损预取卸载（ECHO） | 需预训练/继续训练支持，存量 Dense 模型无法免训练直接套用 |
| **Kernel 与 MoE 系统** | **FlashAttention-2/3** / **FlashInfer** / **MoE-Lightning** / **DeepEP** / **MoE-APEX** / **ProfInfer** | 2024–2026 (ICLR/NeurIPS/MLSys/ASPLOS) | Hopper WGMMA+TMA 异步与 FP8 注意力；可组合块稀疏 Serving 内核（兼容 CUDA Graph）；受限显存 MoE 流水线卸载与 FP8 All-to-All 通信优化；eBPF 细粒度剖析 | 高度绑定 GPU 微架构（Ampere/Hopper），工程维护与移植成本高 |

**方向 A 常见评测陷阱**：
1. KV 稀疏/量化导致显存变小，但每层 Top-K 选页、Scatter/Gather 或 Unfused 反量化拖慢了 TPOT；
2. 手写 Triton Kernel 单点测速变快，但接入 Continuous Batching 后破坏 CUDA Graph 捕获，CPU Python Overhead 制造大量 GPU Bubble；
3. 忽视显式/隐式同步（如 `tensor.item()` 或非 Pinned 内存拷贝），导致多卡通信或 CPU Offload 无法与计算重叠；
4. 仅看短文本 PPL 忽视长上下文 `Needle-in-a-Haystack` / `RULER` 召回暴跌。

---

### 2.2 方向 B：模型量化与混合精度（W4A16 / W8A8 / FP8 / FP4、旋转、混合精度与 QAT）

**核心思想**：依据 Roofline 匹配精度——Decode 访存受限用 **Weight-Only（W4A16/W3A16）** 砍 HBM 搬运量，Prefill/大 Batch 计算受限用 **Weight-Activation（W8A8/FP8/FP4）** 吃低精度 Tensor Core 算力；算法核心围绕解决 >6.7B 模型涌现的 **Massive Activations（与 Attention Sinks 强相关）** 展开。

| 演进阶段 | 代表论文 / 算子 | 年份与会议 | 核心突破 | 主要局限 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **异常值发现与 PTQ 奠基** | **LLM.int8()** / **GPTQ** / **SmoothQuant** / **AWQ** | 2022–2024 (NeurIPS/ICLR/ICML/MLSys Best Paper) | 揭示 0.1% 激活异常值；GPTQ 二阶 Hessian 补偿；SmoothQuant 等价尺度迁移；AWQ 保护 1% 显著权重通道 | 难以无损推至 W4A4；静态校准对长 CoT/分布外任务敏感 |
| **敏感度混合精度** | **OWQ** / **SpQR** / **SqueezeLLM** / **Atom** / **SliM-LLM** | 2024–2025 (AAAI/ICML/MLSys) | 按 Hessian/显著性将极少数异常列/权重留 FP16，实现高精度低比特或混合精度 W4A4 服务 | 非规则稀疏格式难以高效映射至 GPU Tensor Core，需定制 Kernel |
| **旋转与仿射去异常值** | **QuIP#** / **AQLM** / **QuaRot** / **DuQuant** / **SpinQuant** / **FlatQuant** / **OSTQuant** | 2024–2025 (ICML/NeurIPS/ICLR) | 用 Hadamard/可学习正交或仿射变换将激活异常值均匀打散，实现 4-bit 甚至 2-bit 极低比特推理 | 在线旋转（如对 Down-proj 输入做 Hadamard）会引入额外算子开销，需融合进 Kernel |
| **工业级 Kernel 与 FP8/FP4** | **Marlin** / **Machete** / **QServe** / **DeepSeek-V3 FP8** / **Quartet** / **NVFP4** / **Four Over Six** | 2024–2026 (arXiv/MLSys/NeurIPS) | Marlin（W4A16 标杆）与 Machete（Hopper `wgmma`）；QServe W4A8KV4 协同；128×128 分块 FP8；Blackwell 原生 FP4 2D 自适应块缩放 | Marlin 高并发存在 Batch Crossover 衰减；FP8/FP4 原生加速依赖 Hopper/Blackwell 硬件 |
| **高效 QAT 与极低比特** | **EfficientQAT** / **ParetoQ** / **BitNet b1.58** | 2024–2025 (ACL/arXiv) | 两阶段高效 QAT 将微调显存降至单卡可控；探索 1.58–3 bit 缩放律 | 需额外训练数据与算力，难以免训练即插即用 |
| **MoE 混合精度** | **MxMoE** / **GEMQ** | ICML 2025 / ICML 2026 | 面向 MoE 的专家级敏感度分配、Router 保护与 Group-GEMM 协同优化 | 异构位宽专家增加 Group-GEMM 调度与负载均衡难度 |

**方向 B 常见评测陷阱**：
1. **Fake Quantization（伪量化）陷阱**：PyTorch 模拟截断无 Bit-packing 与真 Kernel，只降精度不降延迟；
2. **W4A16 的 Batch Size Crossover 陷阱**：低并发（$B=1\sim 16$）Marlin 可快 $3.5\times\sim 4\times$，但高并发（$B \ge 64\sim 128$）或 Prefill 进入 Compute-bound 后反量化开销导致优势消失甚至反超变慢；
3. **仅报 WikiText-2 PPL 掩盖推理链与长文本崩塌**：多项实证研究（ICML 2024 `2402.18158`、ACL 2025 `2411.02355`、COLM 2025 `2504.04823`、`2505.20276`）表明，4-bit 量化在 PPL 几乎无损时，GSM8K/MATH 长 CoT 可掉点 $11\%\sim 30\%$，$>64\text{K}$ 长文本掉点最高可达 $59\%$；
4. **单层 GEMM 加速 $\neq$ 端到端提速**：必须放进 `vLLM`/`SGLang` 实测全链路 TTFT/TPOT。

---

### 2.3 方向 C：投机解码（Speculative Decoding）

**核心思想**：利用 Decode 阶段（Memory-bound）验证 $K$ 个并行候选 Token 的耗时 $\approx$ 生成 1 个 Token 的硬件红利，通过廉价 Draft 提出候选、Target 单次前向并行验证，并以 **Modified Rejection Sampling** 严格保证输出分布与原模型完全一致（数学无损）。

端到端加速比核心公式：
$$\text{Speedup}_{\text{E2E}} = \frac{\tau}{\gamma \cdot c + \eta_{\text{verify}}(N_{\text{tree}}, B, L) + \delta_{\text{sys}}}$$
其中 $\tau$ 为平均接受长度，$\gamma$ 为草稿步数，$c = T_{\text{draft\_step}} / T_{\text{target\_1tok}}$ 为草稿开销比，$\eta_{\text{verify}}$ 为 Target 验证膨胀系数，$\delta_{\text{sys}}$ 为树构造、Mask、Rejection Sampling 与 KV 回滚系统开销。**提升 $\tau$ 只是分子，必须同时压低分母各项才能真正提速。**

| 演进阶段 | 代表论文 / 生态 | 年份与会议 | 核心突破 | 主要局限 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **奠基与树验证** | **Leviathan et al.** / **Chen et al.** / **SpecInfer** / **PLD** | 2023–2024 (ICML Oral / ASPLOS) | 确立 Draft-Verify 与严格无损拒绝采样；SpecInfer 引入 Token Tree 并行验证；PLD 免模型 N-gram 原文检索 | 独立小模型部署与词表对齐繁琐；PLD 仅限高原文重合场景 |
| **特征级投机（EAGLE 脉络）** | **Medusa** / **EAGLE** / **EAGLE-2** / **HASS** / **AdaEAGLE** / **EAGLE-3** | 2024–2025 (ICML/EMNLP/ICLR/NeurIPS) | EAGLE 将起草移至倒数第二层特征空间；EAGLE-2 动态草稿树；HASS 缓解训练-解码失配；EAGLE-3 取消特征 $L_1$ 回归、融合多层特征 + Training-Time Test（最高 6.5×） | 仍需串行运行 $\gamma$ 步 Draft；需针对 Target 模型训练专用 Draft Head |
| **原生 MTP 与自投机** | **DeepSeek-V3 MTP** / **Lookahead** / **LayerSkip** | 2024–2025 (ICML/ACL/arXiv) | MTP 将多 Token 预测融入预训练，推理原生自投机；Lookahead/LayerSkip 无需外部草稿模型 | MTP 需预训练阶段植入；免训练自投机 $\tau$ 通常低于 EAGLE-3 |
| **长上下文与大 Batch 破壁** | **TriForce** / **MagicDec** / **QuantSpec** | 2024–2025 (COLM/ICLR/ICML) | 揭示长上下文巨量 KV Cache 使大 Batch 重回 Memory-bound，结合稀疏/4-bit 分层量化 KV 实现长文本高并发双赢 | 需精细管理分层稀疏/量化 KV Cache 与主引擎内存池的兼容 |
| **并行草稿与 Agentic 新范式** | **SuffixDecoding** / **DFlash** | NeurIPS 2025 Spotlight / ICML 2026 | SuffixDecoding 用 CPU 动态后缀树加速高重复 Agent/代码负载（最高 ~5.3×）；DFlash 用单步 Block Diffusion 并行生成整块草稿（>6×，已接入 SpecForge） | SuffixDecoding 依赖重复模式；DFlash 处于快速生态演进期 |

**方向 C 常见评测陷阱**：
1. **$\tau$ 高 $\neq$ 端到端 Wall-clock 变快**：盲目加大 $\gamma$ 或树节点 $N_{\text{tree}}$ 会线性抬高 $\gamma \cdot c$、拉高 $\eta_{\text{verify}}$ 与 $\delta_{\text{sys}}$，出现“$\tau$ 涨 20% 但 tok/s 反而下降”；
2. **Batch Scaling Wall**：短上下文下增大 $B$ 会使 Target 越过 Roofline 拐点进入 Compute-bound，并行验证树会抢占算力导致**负加速**；
3. **只报 $T=0$（Greedy）掩盖 $T>0$ 落差**：线上与 CoT 采样常用 $T \in [0.6, 1.0]$，分布熵增会显著拉低接受率，必须同时报告 $T=0$ 与 $T>0$；
4. **长上下文 Draft KV 膨胀与回滚碎片**：长序列下全精度 Draft KV 破坏廉价假设，且频繁回滚若与 Paged/Radix 缓存不对齐会引发拷贝开销；
5. **“假无损”陷阱**：量化 Target 与未对齐 Draft 混用或采样核数值偏差会悄然破坏分布等价性，必须校验下游精度。

---

## 三、三方向横向对比与选型建议（研博单卡/双卡快速出项目）

针对**研博在读、手头有 1×RTX 4090 (24GB) 或 1×A100 (40/80GB)（或本地 Apple Silicon Mac）、希望在 1–2 周内跑出高含金量可展示项目**的场景，三方向横向打分如下（5★ 最高）：

| 评估维度 | 方向 A：推理系统优化 | 方向 B：模型量化与混合精度 | 方向 C：投机解码 |
| :--- | :--- | :--- | :--- |
| **新手友好度**（上手快慢） | ★★★☆☆（需理解调度/显存/异步，但 `mini-sglang`/`nano-vllm` 已极大降低门槛） | ★★★★★（生态工具链最成熟，`vLLM`+`llm-compressor` 当天跑通） | ★★★★☆（`EAGLE`/`SpecForge`/`vLLM V1` 现成权重多，逻辑直观） |
| **单卡 4090/A100 适配度** | ★★★★☆（7B/8B 单卡可测完整调度与长文本；多卡 EP 需双卡或单卡 Offload 模拟） | ★★★★★（单卡 4090 可完整覆盖 7B–14B PTQ、Marlin 测速、甚至 EfficientQAT） | ★★★★★（单卡 4090 即可复现 8B EAGLE-3 推理、Batch 拐点与 Suffix 混合） |
| **出亮眼 Profiling 曲线的难易度** | ★★★★★（`nsys` Timeline Bubble、P99 ITL 尖刺、Goodput 帕累托前沿视觉冲击力极强） | ★★★★★（Batch Size Crossover 交叉曲线 + CoT 精度-延迟 Pareto 图直击 JD 痛点） | ★★★★☆（Roofline Batch Scaling Wall 拐点图 + $\tau$ vs Wall-clock 拆解极有说服力） |
| **面试追问深度与天花板** | ★★★★★（可一路深挖到 CUDA Graph、FlashInfer、DRAM 带宽、调度器理论） | ★★★★☆（可深挖 Outlier 机理、W4A16 反量化指令、FP8/FP4 硬件支持与 CoT 退化） | ★★★★☆（可深挖拒绝采样数学证明、Tree Attention 掩码、与 KV 压缩/连续批处理的耦合） |

### 明确推荐优先级
1. **第一优先级（最稳妥、最快出简历硬货）：方向 B（量化 Crossover + CoT 敏感层）或 方向 C（EAGLE-3 Batch-Aware 调度）**
   - **理由**：7–10 天即可在单卡 4090 上把“精度（PPL + GSM8K/MATH + 长文本）+ 端到端速度（TTFT/TPOT/吞吐）+ `nsys`/`ncu` Profiling 拆解”四件套全部跑齐，天然命中 JD 第 4 条灵魂考点，几乎零烂尾风险。
2. **第二优先级（系统/底层极强加分）：方向 A（`mini-sglang`/`nano-vllm` 调度协同 或 Triton 融合 KV 稀疏算子）**
   - **理由**：如果你有较好的 Python/C++/CUDA 基础，改写轻量推理引擎调度器或手写 Triton 融合算子并用 `ncu` 证明消除内存瓶颈，在顶级推理系统团队面试中辨识度极高。
3. **跨方向组合拳（强烈建议）**：不要把三个方向割裂！把 **“算法机制（B/C）放进真实引擎（A）并用硬件 Profiler 验明正身”** 是最容易打动面试官的叙事结构。

---

## 四、“复现 + 轻量创新”实战抽卡池（6 张 SSR/SR 候选项目卡）

每个方向精选 2 张最适合单卡/双卡 1–2 周落地的项目卡（共 6 张）：

### 【卡 A1】Chunked Prefill 粒度 × CUDA Graph Bucket 协同调度
- **稀有度 / 推荐度**：`SSR`（稳妥高回报，系统岗面试王牌）
- **基线复现项目**：`sgl-project/mini-sglang`（约 5,000 行 Python，内置 Radix Cache、Chunked Prefill、Overlap Scheduling）或 `GeeeekExplorer/nano-vllm`（约 1,200 行纯 Python + Triton）
- **轻量创新点**：揭示连续批处理中“静态 Chunk Size + 静态 CUDA Graph Batch Bucket”的隐性冲突（大 Chunk 引发 Decode ITL 尖刺，小 Chunk 破坏 Prefill 算术强度且触发非对齐 Batch 的 Eager Fallback），设计 **Workload-Aware Dynamic Chunking & Graph-Padding Co-Scheduler**，在 ShareGPT + 长文档 RAG 混合负载下动态权衡 Padding 开销与 Prefill 切片粒度。
- **硬件与耗时预算**：`1× RTX 4090 (24GB)` 或 `1× A100`，模型选 Qwen2.5/Qwen3-7B/8B 或 Llama-3-8B；**10–14 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. `TTFT / P99 ITL vs 并发 QPS` 的 SLO Goodput 帕累托前沿对比图（静态 256/512/1024 vs 动态协同）；
  2. `nsys` Timeline 截图对照：直观展示消除 Eager Fallback 后 CPU Dispatch Bubble 与 CUDA Graph Replay 占比的变化；
  3. GSM8K / LongBench 零精度损失一致性校验表。
- **命中 JD 核心/加分项**：连续批处理调度、TTFT/TPOT/ITL/Goodput 联合评估、CUDA Graph 机制、`nsys` 定位 CPU-GPU Bubble。

---

### 【卡 A2】基于 Triton 融合算子的 Layer-Adaptive Page-Level KV 稀疏与索引开销消除
- **稀有度 / 推荐度**：`SR`（底层加分 / 硬核算子向）
- **基线复现项目**：`mit-han-lab/Quest`（ICML 2024 Page-level 稀疏注意力）+ `GeeeekExplorer/nano-vllm`（PagedAttention Block Manager）
- **轻量创新点**：针对 Quest 每层 Decode 前单独启动小 Kernel 做 Min/Max 估算与 Top-K 排序在大 Batch/混合长度下吞噬 HBM 收益的痛点：（1）编写 **Triton Fused Page-Scoring & Index Gathering Kernel**，将多头 Page 评分与局部规约融合进单次 Shared Memory 访存；（2）受 DuoAttention 启发引入 **Layer-Adaptive Sparsity Gate**（浅层/Retrieval 层高预算，Streaming 层滑窗压缩），将算子加速真正转化为多并发端到端 TPOT 下降。
- **硬件与耗时预算**：`1× RTX 4090 (24GB)`（跑至 32K）或 `1× A100 (80GB)`（跑至 64K–128K）；**10–14 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. `ncu` 算子对比图：融合前后的 `dram__bytes_read`、Kernel Launch 次数与 SM Occupancy；
  2. 随 Context Length（4K→64K）与 Batch Size（1→32）变化的“单算子加速比 vs 端到端 TPOT 加速比”双折线图；
  3. `Needle-in-a-Haystack` 热力图 + `LongBench` / `RULER` 精度-预算曲线。
- **命中 JD 核心/加分项**：Triton 融合算子开发、SRAM/HBM 存储层次优化、`ncu` 深度剖析、正面破解“算子变快但端到端不变快”陷阱。

---

### 【卡 B1】W4A16 Marlin vs W8A8/FP8 Crossover 实证与 CoT 敏感层混合精度路由
- **稀有度 / 推荐度**：`SSR`（稳妥高回报，新手最易出全套硬核图表）
- **基线复现项目**：`vllm-project/vllm` + `vllm-project/llm-compressor` / `ModelCloud/GPTQModel`（Marlin W4A16 & W8A8/FP8 基线）+ `facebookresearch/SpinQuant` / `spcl/QuaRot`
- **轻量创新点**：面向推理模型（如 DeepSeek-R1-Distill-Qwen-7B/14B），摒弃短文本 WikiText-2 校准，改用**长思维链（CoT）校准集**统计各层激活异常值与 Hessian 敏感度；仅将对数值推理/Attention Sink 最敏感的极少数投影层（如首尾层、部分 `down_proj`/`q_k_proj`）保留为 W8A8/BF16，其余维持 W4A16 (Marlin) 或旋转 4-bit，并在 `vLLM` 中实测不同并发下的 Accuracy-Latency 帕累托最优解。
- **硬件与耗时预算**：`1× RTX 4090 (24GB)` 或 `1× A100 (40/80GB)`；**7–10 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. **Batch Size Crossover 曲线**：$B \in [1, 128]$ 与 $L \in [512, 16\text{K}]$ 下，BF16 vs W4A16 Marlin vs W8A8/FP8 的 TTFT/TPOT/Throughput 交叉拐点图；
  2. `ncu` 拆解图：低 Batch 的 DRAM 带宽利用率 vs 高 Batch 的反量化指令与 Tensor Core 活跃度；
  3. **PPL vs CoT 反差表**：展示均匀 4-bit PPL 接近但 GSM8K/MATH-500 掉点严重，而敏感层混合精度以极小 TPOT 代价大幅挽回推理精度。
- **命中 JD 核心/加分项**：W4A16/W8A8/Marlin 实战、Roofline Crossover 实证、敏感层混合精度、CoT 与长文本精度评测闭环。

---

### 【卡 B2】稀疏 MoE 专家敏感度与 Router Shift 缓解：混合精度分配 + Triton 解量化验证
- **稀有度 / 推荐度**：`SR`（底层与热点架构双加分）
- **基线复现项目**：`vllm-project/vllm` + `ModelCloud/GPTQModel`（参考 ICML 2025 `MxMoE` 思路），选用单卡/双卡可承载的开源 MoE 模型（如 Qwen1.5-MoE-A2.7B 或 DeepSeek-V2-Lite-16B）
- **轻量创新点**：针对 MoE 低比特量化后常见的 **Routing Shift（路由漂移导致激活错误专家）** 问题，设计“**Router Gate 强制保护 + 激活频次与 Hessian 联合的专家混合精度分配**”（高频 Shared/Hot Experts 留 8-bit/BF16，低频冷专家压至 3/4-bit）；并用 Triton 编写轻量 W4A16 融合反量化 Microbenchmark，定量对照 PyTorch Fake Quant 与真解量化 Kernel 的时延鸿沟。
- **硬件与耗时预算**：`1× A100 (40/80GB)` 或 `2× RTX 4090`；**10–14 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. 量化前后 Router Top-K Overlap / KL Divergence 偏移热力图 + GSM8K/HumanEval/MMLU 精度恢复对照；
  2. PyTorch Fake Quant vs Unfused Dequant vs Triton Fused Dequant 算子时延与 DRAM 读写量对比；
  3. 端到端 Decode TPOT、Expert GroupGEMM 耗时占比与显存峰值拆解。
- **命中 JD 核心/加分项**：MoE 推理与量化痛点、敏感专家混合精度、Triton 反量化 Kernel 实践、戳穿 Fake Quant 伪加速。

> **零云算力备选变体（适合手头有 Apple Silicon M2/M3/M4 Pro/Max 24GB+ 的同学）**：用 `ml-explore/mlx-lm` + `ggml-org/llama.cpp`（GGUF K-Quants）与按小时租用的单卡 RTX 4090（Marlin）做**端云异构 Roofline 对照**（5–7 天），实测 UMA 统一内存与 HBM 在 W4+KV8 vs W4+KV4 长 CoT 下的带宽利用率与性价比，直接命中 Apple Silicon 本地推理加分项。

---

### 【卡 C1】基于 SGLang/SpecForge 的 Batch-Aware EAGLE-3 动态草稿树与自适应旁路调度
- **稀有度 / 推荐度**：`SSR`（稳妥高回报，直击投机解码落地最大痛点）
- **基线复现项目**：`sgl-project/SpecForge` + `sgl-project/sglang`（加载现成 Qwen3-8B / Llama-3-8B EAGLE-3 checkpoint）+ `hemingkx/Spec-Bench`
- **轻量创新点**：先用 `nsys` / PyTorch Profiler 在单卡上精准测绘不同 Batch Size $B \in [1, 64]$ 与 Context Length $L \in [512, 16\text{K}]$ 下 Target Verification 的 **Roofline 拐点（Batch Scaling Wall）**；随后在 SGLang 调度环内植入轻量查表/启发式控制器，依据实时队列 $(B, L)$ 与滑动平均接受长度 $\hat{\tau}$ 动态缩减 EAGLE-3 树深/节点预算，越过 Compute-bound 拐点时自动旁路回原生自回归解码，彻底消除高并发负加速。
- **硬件与耗时预算**：`1× RTX 4090 (24GB)` 或 `1× A100 (40/80GB)`；**7–10 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. **Batch Scaling Wall 3D/热力图**：$(B, L)$ 平面上静态 EAGLE-3 的负加速区 vs 自适应旁路的全域正向加速包络线；
  2. 延迟公式拆解柱状图：各 Batch 下 $\gamma \cdot c$（Draft）、$\eta_{\text{verify}}$（Target Verify）与 $\delta_{\text{sys}}$（树构造/采样/回滚）的时间占比；
  3. $T=0$ 与 $T=0.6$ 双温度下的 $\tau$、Wall-clock Speedup 与 GSM8K/MMLU 无损校验表。
- **命中 JD 核心/加分项**：EAGLE-3/SpecForge/SGLang 工程闭环、Roofline 拐点定量定位、破解 Batch Scaling Wall。

---

### 【卡 C2】面向 Agentic/代码场景的 Suffix-EAGLE3 置信门控混合投机解码
- **稀有度 / 推荐度**：`SR`（前沿加分，融合 NeurIPS 2025 Spotlight + EAGLE-3）
- **基线复现项目**：`vllm-project/vllm`（V1 引擎 `speculative_decoding` 模块，原生内置 `eagle3`、`ngram` 与 `suffix` 后端）
- **轻量创新点**：在代码编辑、工具调用 JSON 与多轮 Agent 自纠错中，CPU 侧 `SuffixDecoding` 几乎零 GPU 开销即可命中超长片段，但在自由文本生成上命中率低；而 `EAGLE-3` 泛化强但有固定串行 Draft 成本。在 vLLM V1 Proposer 层实现 **Confidence-Gated Hybrid Proposer**：每步先执行亚毫秒级 CPU 后缀树匹配，若匹配长度/历史置信度过阈值则直接跳过 EAGLE-3 前向提交 Target 验证，未命中再回落至 EAGLE-3 短步草稿，实现跨场景自适应最优。
- **硬件与耗时预算**：`1× RTX 4090 (24GB)` 或 `1× A100 (40GB)`；**7–12 天**。
- **面试必杀实验图与 Profiling 证据**：
  1. 分场景加速比分组柱状图（自由对话 MT-Bench vs 代码编辑/多轮 Agent vs 长 CoT）：展示单一 Suffix/EAGLE-3 的短板与混合策略的全场景胜出；
  2. `nsys` CPU-GPU 异构时间线：定量证明 CPU 后缀检索延迟被有效控制且省下了大量 Draft GPU 耗时；
  3. 高并发下的 P99 ITL、Throughput 与输出分布一致性校验。
- **命中 JD 核心/加分项**：vLLM V1 源码级二次开发、前沿论文工程融合、CPU-GPU 异构协同与全链路 Profiling。
