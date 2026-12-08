# StartLux-Decision × OOD 量化校准与敏感层混合精度改进方案

> **目标岗位**：StartLux（原点星辉）大模型推理研究实习生  
> **硬件约束**：自租单卡 `1× RTX 4090 (24GB)`（代码调试与 0.8B/4B 冒烟测试可先在本地完成，云端集中跑实验预计 20–30 卡时，总成本约 ¥50–80）  
> **目标对象**：`StartLuxLabs/StartLux-Decision`（4B / 9B，Instant & AutoThink）+ `StartLuxLabs/StartLux-Prism`（原生 GGUF W8A8 / W4A8 引擎）

---

## 一、深度调研：为什么这个切入点能直击 StartLux 痛点？

### 1.1 学术文献现状（2024–2026）
1. **量化对概率校准与 OOD 不确定性的“双向偏移（Dual Shift）”**：
   - 近期研究（如 *Understanding and Improving Uncertainty Calibration for Quantized LLMs*、*Revisiting Uncertainty Estimation and Calibration of LLMs* 等）指出：低比特权重量化（尤其 4-bit）对模型可靠性的破坏远不止 Top-1 准确率，而表现为显著的**校准退化（ECE、Brier Score、NLL 上升）**——具体呈现为**“答对时欠自信（Underconfident），答错/OOD 时过自信（Overconfident）”**。
   - 对普通聊天大模型，略微过自信不易察觉；但对**决策模型（Decision Models）**和**置信度门控自适应推理（Read-or-Think）**，校准偏移会直接导致系统级失效。
2. **GGUF `imatrix` 与 KLD 驱动的自动混合精度演进**：
   - `llama.cpp` 自 2024 年引入 **Importance Matrix (`imatrix`)** 后，社区从静态手写预设（如 `Q4_K_M` 默认规则）演进到**数据驱动的逐张量敏感度分析 + 约束优化（Lagrangian / ILP）混合精度**（最小化相对于 BF16 的输出分布 **KL 散度 $\text{KL}(P_{\text{BF16}} \parallel P_Q)$**）。
   - **关键学术空白**：现有 `imatrix` 与 GGUF 混合精度几乎全用通用生成语料（WikiText-2 / C4）最小化 Next-Token PPL，**从未针对“双向 Prompt 注意力 + 校准概率输出 + OOD/反事实对比样本（Contrast-Pair）+ 置信度门控（AutoThink）”做敏感度建模**。

### 1.2 StartLux 自身开源项目的精确技术事实与痛点
1. **架构独特性**：
   - `StartLux-Decision`（0.8B / 2B / 4B / 9B / 27B）在部分层使用 **双向 Prompt 注意力（`jev_prompt_attention: bidirectional`）**，通过单次前向输出结构化选项的**校准概率**（`Instant`）。
   - `AutoThink` 变体通过 **RLCD²（基于 Brier 等严格评分规则）** 训练，采用置信度门控 **Read-or-Think**：先快速前向读出，若最大置信度 $g < 0.9$ 则触发显式短思维链思考。
2. **官方文档已暴露的真实痛点（`docs/quantization.md`）**：
   - `FP8` 和 `GGUF Q8_0` 基本无损保持 BF16 决策与校准性能；
   - **但 `Q4_K_M` 在复杂细节敏感逻辑基准 `DecisionPivot`（测试单细节反事实改动的对比对数据集）上会掉点高达 ~4.3 分！**
3. **推理引擎兼容红利（`StartLux-Prism`）**：
   - `StartLux-Prism` 直接读取标准 GGUF，在 NVIDIA Tensor Core（Ampere–Blackwell，含 4090）上将 `Q8_0` 跑成 **W8A8**，将 `Q4_K_M`（本身已是混合精度 GGUF）跑成 **W4A8**。
   - **这意味着**：只要我们产出的敏感层混合精度模型使用 `StartLux-Prism` 原生支持的 GGUF 张量类型组合（如主体 `Q4_K` + 极少数校准敏感张量提升至 `Q6_K` / `Q8_0`），就能**零 CUDA 重写、零引擎魔改，直接跑出端到端真加速与 Profiling 证据**！

---

## 二、核心科学假设（OOD 视角 × 推理系统视角）

1. **假设 H1（量化引发 AutoThink 门控失灵）**：
   在 4-bit 量化（`Q4_K_M` / `Q4_0`）下，面对 OOD 或单细节反事实样本（如 `DecisionPivot` 风格样本），模型同时出现“简单 ID 样本欠自信（误触发 Think，拉高平均延迟）”与“OOD/反事实难样本过自信（$g \ge 0.9$ 漏触发 Think，导致准确率骤降）”的双重退化。
2. **假设 H2（校准敏感层与 PPL 敏感层错位）**：
   通用 `Q4_K_M` 启发式规则与 WikiText `imatrix` 保护的是语言建模 PPL 敏感层；而对 **选项校准概率（$\text{KL} / \text{Brier}$）与双向 Prompt 特征交互** 最脆弱的层高度集中在少数特定张量（例如 `output/lm_head`、双向注意力关键层与末段 `down_proj`），仅需提升 **5%–15% 权重占比** 到 `Q8_0/Q6_K` 即可大幅挽回 OOD 校准与 AutoThink 一致性。
3. **假设 H3（端到端 Pareto 优势）**：
   相比均匀 `Q8_0`（显存大、高并发吞吐受限）和默认 `Q4_K_M`（OOD/反事实掉点），**OOD-Calibration-Aware 混合精度 GGUF** 能在 `StartLux-Prism` 上以接近 `Q4_K_M` 的显存与端到端延迟，逼近 `Q8_0` 的决策准确率、ECE/Brier 校准度与 AutoThink 触发保真度。

---

## 三、分阶段实验与改进方案（7–10 天，单卡 RTX 4090）

### 阶段 0：零算力成本准备（本地 Mac / CPU，Day 1–2）
1. Clone 并通读 `StartLuxLabs/StartLux-Decision`（重点看 `docs/quantization.md`、`engines.md`、评测脚本与 `DecisionPivot`/Decision Index 数据格式）及 `StartLuxLabs/StartLux-Prism`（**关键核查**：确认 Prism CUDA kernel 实际支持的 GGUF tensor types 白名单，例如是否同时支持 `Q4_K` + `Q6_K` + `Q8_0` 混排）。
2. 用本地 `llama.cpp` / `MLX` 跑通 `StartLux-Decision-0.8B` 或 `4B` 的推理与评测脚本，提前写好 **Accuracy + ECE + Brier + KL(BF16||Q) + AutoThink Trigger Confusion Matrix** 的全自动评估器。

### 阶段 1：端到端基线复现与 Roofline / Profiling 测绘（租 4090，Day 3–4）
**模型**：`StartLux-Decision-4B`（Instant & AutoThink）+ `StartLux-Decision-9B`（AutoThink）  
**对照矩阵**：
- **引擎对照**：`StartLux-Prism`（`Q8_0` W8A8 vs `Q4_K_M` W4A8）vs `vLLM`（`BF16` vs `W4A16 Marlin`）vs `llama.cpp`（`Q4_K_M`）。
- **负载扫描**：Batch Size $B \in \{1, 4, 16, 32, 64\}$ × 输入长度 $L \in \{512, 2048, 8192\}$ × 单 Prompt 多问题（Multi-question）场景。
- **必出证据（直击 JD 第 4 条）**：
  1. 端到端延迟（P50/P95/P99 Latency）、吞吐（decisions/sec & tokens/sec）、显存峰值（Peak VRAM）对比表；
  2. **`nsys` Timeline + `ncu` 热点算子拆解**：定位 `StartLux-Prism` W4A8 vs W8A8 在不同 $B$ 下的 Compute/Memory 占比与 Batch Crossover 拐点，解释为什么“模型缩小一半不等于所有 Batch 下延迟减半”。

### 阶段 2：OOD 分布偏移下的量化校准与 AutoThink 失效诊断（Day 5–6）
**构造 4 组层次化测试环境（ID → OOD）**：
1. **ID 常规决策**：标准结构化文本/JSON 路由与分类样本；
2. **反事实微扰（Contrast-Pair / DecisionPivot 风格）**：仅改动单条关键约束/数字/否定词使正确答案翻转的成对样本；
3. **长上下文干扰（Long-Context Distractor OOD）**：在有效决策证据前后注入 2K–8K 无关上下文噪音；
4. **跨域分布偏移（Domain Shift OOD）**：代码审查/数学逻辑判断/边界模糊（本应高不确定性触发 AutoThink）样本。

**量化诊断指标（全部以 BF16 为真值参照）**：
- `Decision Accuracy` & `Contrast-Pair Consistency`（成对样本同时答对率）；
- `ECE`（Expected Calibration Error）、`Brier Score`、`Mean KL(P_BF16 || P_Q)`；
- **AutoThink 触发混淆矩阵**（以 BF16 在阈值 $g=0.9$ 下的触发决策为基准）：
  - **False Skip Rate（过自信漏思考率）**：BF16 触发了 Think，但 Q4 因过自信跳过且答错的比例；
  - **False Trigger Rate（欠自信误思考率）**：BF16 直接 Instant 秒答，但 Q4 触发了冗长 Think，导致端到端平均延迟反而变慢的比例！

### 阶段 3：提出并验证轻量改进方案（Day 7–9）
提出 **OOD-Calib-MP（OOD Calibration-Aware Mixed-Precision Quantization）**，包含两个完全可消融（Ablation）的轻量模块：

1. **模块 A：Multi-Environment Decision `imatrix`（校准集 OOD 鲁棒化）**
   - 对照：`无 imatrix` vs `WikiText-2 imatrix` vs **`多环境决策 imatrix`**（均衡混合 ID 决策、反事实对比对、长上下文与模糊决策样本，并按环境加权防止单一简单分布主导激活统计）。
2. **模块 B：KL / Brier 敏感度驱动的约束混合精度分配（ILP / 贪心升级）**
   - **敏感度打分**：在多环境校准集 $E$ 上，逐张量/逐层将单个模块从 BF16 替换为 4-bit，计算其导致的**最坏环境输出分布偏移（Worst-Group $\Delta \text{KL}$ / $\Delta \text{Brier}$）**与 **AutoThink 置信度 $g$ 偏移 $|\Delta g|$**，得到每个张量的“单位字节精度挽回比”：
     $$S_i = \frac{\max_{e \in E} \Delta \text{KL}_e(i) + \lambda \cdot \Delta \text{Flip}_g(i)}{\Delta \text{Bytes}_i}$$
   - **约束求解**：在严格显存/位宽预算（例如平均位宽 $\le 4.8\text{ bpw}$，仅比 `Q4_K_M` 多 5%–10% 体积）且**严格限定在 `StartLux-Prism` 原生支持的 GGUF 张量类型白名单内**，自动将 Top-K 高敏感张量升级至 `Q8_0`（其余保持 `Q4_K`），通过 `llama-quantize --imatrix ... --tensor-type ...` 一键生成标准 GGUF。
3. **可选加分彩蛋（模块 C：推理期零训练温度重校准 + 阈值自适应）**
   - 在极小验证集上为 4-bit 模型拟合单标量 Temperature Scaling $T^*$ 或重校准 AutoThink 门控阈值 $g^*$，作为**纯后处理基线（Occam's Razor Baseline）**与模块 A+B 正面对比——如果仅改温度无法修复排序翻转与反事实掉点，而敏感层混合精度可以，你的结论说服力会直接翻倍！

### 阶段 4：端到端交付物整理（Day 10）
整理成一份可直接附在简历/GitHub 上的硬核技术报告（含可复现脚本）：
1. **图 1（系统侧）**：4090 上 `StartLux-Prism` vs `vLLM` 的 Latency / Throughput / VRAM 曲线 + `nsys` 算子耗时拆解；
2. **图 2（OOD 诊断）**：ID → 反事实 → 长上下文 → OOD 四环境下的 Accuracy / ECE / Brier / AutoThink 漏触发率热力图；
3. **图 3（改进消融与 Pareto 前沿）**：横轴为 `StartLux-Prism` 真实端到端延迟（ms）/ 显存（GB），纵轴为 OOD 校准度（Brier/ECE）与反事实准确率，展示 `Q4_K_M` → `+OOD imatrix` → `+Temperature Scaling (Occam基线)` → **`OOD-Calib-MP (Ours)`** → `Q8_0` 的完整 Pareto 曲线。
4. **（强烈建议）开源回馈**：若在 `StartLux-Prism` 上测出真实的混合精度收益或 profiling 发现，直接给 `StartLuxLabs` 提一个数据扎实的 GitHub Issue / Discussion / PR。

---

## 四、防踩坑红线（直接继承自 `llm_inference_opt` 世界书）
1. **先查 Prism 代码再定混合精度白名单**：务必先确认 `StartLux-Prism` 对每层混用 `Q4_K` / `Q6_K` / `Q8_0` 的真实支持情况，禁止做出引擎不支持或触发 fallback 变慢的伪混合精度。
2. **严禁拿 `AutoThink` 欠自信误触发当成“模型变慢的偶发噪声”**：必须把 **Instant 单次延迟** 和 **AutoThink 触发率变化导致的期望端到端延迟** 分开统计，这正是你区别于普通量化实验的最大亮点。
3. **必须保留 Occam 基线**：务必对比纯 Temperature Scaling / 阈值微调，证明敏感层混合精度确实修复了后处理修不了的 Logit 排序与反事实表征损坏。
