# 阶段 0 源码核查报告（StartLux-Decision + StartLux-Prism）

> 核查目录：`/Users/sunlay/.gemini/antigravity/scratch/startlux-ood-quant/`  
> 核查目的：零租卡费用下摸清目标公司两个开源仓库的底层架构、GGUF 混合精度白名单、激活校准逻辑与评测接口，避免上 4090 后踩坑。

---

## 一、三大高价值源码发现（直接决定实验设计）

### 发现 1：`StartLux-Decision/docs/quantization.md` 的量化对照表全是 `TODO`！
- 文件位置：`StartLux-Decision/docs/quantization.md` 第 52–80 行。
- 官方自己明确指出了两个核心痛点：
  1. 决策模型的答案是**概率分布本身**，哪怕 Top-1 选项不变，校准度（ECE、Brier）也会偏移；
  2. `AutoThink` 门控在首轮最大概率 `< 0.9` 时触发思考，**百分之几的概率偏移就能改变哪些问题触发思考，从而同时改变答案、延迟和 Token 数**。
- 文档底部的 4B Instant/AutoThink 量化对照表（FP8 / Q8_0 / Q4_K_M / MLX 8-bit）目前全部标记为 **`TODO`**——你跑完阶段 1 就能顺手把这张官方空表补齐！

### 发现 2：`StartLux-Prism` 的 W4A8 引擎混合精度白名单与融合约束（避开重大踩坑！）
- 文件位置：`StartLux-Prism/startlux_prism/gguf_weights.py`（L244–303）与 `startlux_prism/kernels/w4a8.py`（L70–120）。
- **底层模型架构**：`StartLux-Decision` 底层是 **`qwen35` 混合架构**——每 4 层中有 3 层是 **线性注意力（Gated Delta Net / GDN）**（`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_out`），每第 4 层（含最后一层）是 **Full Attention**（`attn_q`, `attn_k`, `attn_v`, `attn_output`；Instant 版为双向 Prompt 注意力）。
- **W4A8 路径严格白名单**：
  - `w4a8.py:repack()` **仅支持 `GGML_Q4_K` 和 `GGML_Q6_K`**！如果在 `Q4_K_M` 文件里把敏感张量升级成 `Q8_0` 或 `Q5_K`，Prism 的 `--precision w4a8` 会直接抛 `ValueError` 报错！
  - **但 `segments()` 原生支持任意逐张量混排 `Q4_K` 和 `Q6_K`**！
- **融合感知约束（Hardware-Aware Mixed Precision 加分点）**：
  - `w4a8.py:segments()` 会将相邻同类型权重拼成单次融合 GEMM（例如 `ffn_gate + ffn_up`、`attn_q + attn_k + attn_v`、`attn_qkv + attn_gate + ssm_beta + ssm_alpha`）。
  - **关键推论**：混合精度升级时应以**融合组（Fused Group）为单位**一起升至 `Q6_K`（或优先升级独立投影 `ffn_down`、`attn_output`、`ssm_out`），避免把一个融合 GEMM 拆成两次 Kernel 启动！

### 发现 3：`StartLux-Prism` 的 W8A8 SmoothQuant 激活校准只有 17 条玩具样本！（第二个 OOD 切入点）
- 文件位置：`StartLux-Prism/startlux_prism/calibration.py`（L1–37）与 `engine/model.py:calibrate()`（L449–472）。
- Prism 启动 `--precision int8`（W8A8 SmoothQuant）时，仅用 **17 条极短的合成玩具请求**（6 条客服工单、3 条短商品列表、4 条短酒店评论、3 条常识题如 `17*3`、1 条 40 行日志）统计每通道激活最大值 `amax`。
- **OOD 风险**：面对长上下文、代码、复杂逻辑或对抗反事实请求时，激活幅值可能显著超过这 17 条玩具请求测出的 `amax`，导致 SmoothQuant 尺度失配或激活截断。你完全可以顺手做一个 **17 条默认校准 vs 多域 OOD 校准 `--calib`** 的对照消融！

---

## 二、阶段 0 已交付脚本与下一步

- **已交付 OOD 校准与 AutoThink 门控诊断评测器**：`eval_ood_calib.py`
  - 直接兼容 `startlux-decide eval` 导出的 JSONL，补齐了上游 `evaluate.py` 缺失的：
    1. 分布级 $\text{KL}(P_{\text{BF16}} \parallel P_Q)$（均值 / P95 / 最大值）；
    2. 双向校准偏移（答对均值置信度 vs 答错均值置信度）；
    3. **AutoThink 门控混淆矩阵**（`false_skip` 漏思考率及其导致的准确率损失 + `false_trigger` 误思考率及其浪费的额外 Token）；
    4. 按环境分片（ID / 反事实 / 长上下文 / 跨域 OOD）与 **Contrast-Pair 成对一致率**。
- **建议将工作区切换到**：`/Users/sunlay/.gemini/antigravity/scratch/startlux-ood-quant`
- **进入阶段 1（租单卡 4090）前清单**：
  1. 租 1× RTX 4090（Linux + CUDA 12.6/13 + Python 3.12）；
  2. 下载 `StartLux-Decision-4B-AutoThink`（BF16 + GGUF `Q8_0` + `Q4_K_M`）；
  3. 跑通 `StartLux-Prism` (`Q8_0` W8A8 & `Q4_K_M` W4A8) 与 `vLLM` (BF16) 的延迟/吞吐/显存 + `nsys` 基线。
