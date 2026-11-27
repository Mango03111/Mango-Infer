# Mango-Infer 后续开发路线图

本文档从现有实现基线继续规划，范围聚焦于 **PD 分离之前** 的功能完善、硬件验证和性能优化。PD 分离、跨设备 KV 传输及光交换网络调度不属于本路线图，后续单独立项。

此前的完整阶段规划和历史进度已封存于 [ROADMAP_ARCHIVE.md](ROADMAP_ARCHIVE.md)。本路线图记录当前仍开放的功能缺口和已确认的开发阶段；后续阶段的拆分、分支和 PR 顺序将在评审后逐步补充。NVFP4 暂缓，不纳入当前开发范围。

## 当前基线

- 请求调度、Paged KV、本地前缀缓存、流式生成、基础服务和 Docker 启动已具备。
- 完整 Qwen3-30B-A3B BF16 已在 A100 80GB PCIe 完成单卡推理验证。Triton 专家路径支持 batch 1–4 的 Decode 图及 GPU 元数据更新。
- TP/PP 的输出、编译和本地分片修复已合入。单机在线 DP 已验证，等待审阅。
- 单卡 dense FP8 已合入，已验证显存收益；当前实测吞吐低于 BF16。
- Chat Completions 工具调用尚未实现。

## 当前 Feature 缺口

| Feature | 当前缺口 | 后续工作方向 | 跟踪项 |
|---|---|---|---|
| FP8 性能 | FP8 常驻显存约为 BF16 的 46.8%，但 Qwen3-0.6B 实测吞吐约低 26%～31%；瓶颈尚未通过算子级 profiling 确认 | 分解 Prefill/Decode 与 Linear 耗时，评估量化/GEMM 融合和投影合并，增加不同模型及 batch 对比 | Issue [#28](https://github.com/Mango03111/Mango-Infer/issues/28) |
| TP/PP/DP 完整性 | PP 正确性、编译及稠密 Qwen3 TP/PP 本地分片已合入。单机在线 DP 已完成实测，等待审阅 | 审阅在线 DP。四卡 NCCL 组合留待设备可用后验证 | Issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26) |
| OpenAI 工具调用 | `/v1/chat/completions` 尚不能生成标准 `tool_calls`，也没有 Qwen3 增量解析和多轮 tool 消息支持 | 建立可插拔 Parser，支持协议校验、非流式/流式 tool calls 与 `role=tool` 多轮对话 | Issue [#15](https://github.com/Mango03111/Mango-Infer/issues/15) |
| 模型列表接口 | `/v1/models` 响应缺少末尾换行，`curl` 输出与提示符连在一起 | 修复已通过回归和真实服务验证，待审阅 | Issue [#14](https://github.com/Mango03111/Mango-Infer/issues/14) |
| 架构文档 | 已有架构文档与当前代码需要同步 | 更新模块职责、数据流和能力边界 | Issue [#4](https://github.com/Mango03111/Mango-Infer/issues/4) |

## 范围边界

- 优先完成上表中已有 Issue 跟踪的工作，再据测试和 benchmark 结果决定是否拆分新阶段。
- 每个开发阶段继续使用独立分支和 PR，并在合入前整理为一个最终 commit。
- GPU 功能需报告设备、模型、配置、正确性结果及可复现性能数据；没有实测的硬件和组合不宣称已支持。
- NVFP4 暂不开发。PD 分离、KV 张量传输和光交换调度留待后续路线图。

## 第一阶段：A100 单卡 Qwen3-MoE 验证

跟踪 Issue [#29](https://github.com/Mango03111/Mango-Infer/issues/29)

阶段 PR [#31](https://github.com/Mango03111/Mango-Infer/pull/31)，测试结果见 [A100 单卡验证记录](pull_requests/0031-a100-moe-validation.md)。

目标模型为 Qwen3-30B-A3B BF16。

目标硬件为单张 A100 80GB。阶段 PR 记录实测设备和软件版本。

阶段分支为 `feature/29-a100-moe-validation`。

阶段 11 已实现 Qwen3-MoE 单卡执行后端，但当时只在小型合成 MoE 上完成 GPU 验证，完整模型仅在 CPU 上完成校验与推理。本阶段补足真实模型在 A100 上的端到端证据。若加载、执行或资源管理存在缺陷，在本阶段内修复并添加回归覆盖。

### 工作内容

1. 记录 A100、驱动、CUDA、PyTorch、Transformers、模型配置和权重分片信息，核验 checkpoint 与 tokenizer。测试命令通过参数指定 GPU 和模型。
2. 在真实模型上分阶段验证权重加载、初始化峰值显存、短 Prefill、单 token Decode、短文本生成和 KV 页面回收，定位并修复实际运行错误。
3. 将 Mango-Infer 输出与 Transformers Qwen3-MoE 参考执行进行数值及首选 token 对照。固定输入与 seed，记录允许误差和 token 一致情况。
4. 对所有适用且已实现的单卡 BF16 路径执行有效配置矩阵，覆盖 SDPA 与可用的 FlashAttention、fast ops、GPU metadata/融合算子、CUDA Graph、compiled Prefill、async Decode 及有效组合。明确记录配置前置条件、失败项和不支持组合。不得将无效组合或未实测项记为通过。
5. 验证 KV 容量/策略、前缀缓存和不同请求批量对单卡 MoE 正确性、显存和稳定性的影响。对正确性通过的配置测加载时间、峰值显存、Prefill/Decode 与端到端吞吐。
6. 验证真实模型的 HTTP 流式、非流式和 Chat Completions 请求。运行适用的 MoE 单卡集成测试及完整 CPU 测试，检查重复请求终态、KV 释放和显存稳定性。性能报告包含预热次数、重复次数和原始 JSON。

### 验收标准

- 完整 Qwen3-30B-A3B BF16 权重可在单张 A100 80GB 上由 Mango-Infer 加载，并成功完成 Prefill、Decode 和端到端生成。若发现暂时无法解决的阻塞，需保留复现日志并明确阶段未通过，不能以合成 MoE 结果替代。
- 真实模型输出与参考实现对照结果、误差指标、生成结果和显存峰值均有记录。请求结束后 KV/请求状态按预期回收。
- 阶段内声明支持且适用于 A100 单卡的配置都有对应测试结果。不适用、依赖缺失、数值不正确或 OOM 的组合单独列出原因，不计为通过。
- 性能结果具备可复现命令和原始数据，覆盖 eager 基线及通过正确性验证的优化配置。
- 更新本节阶段状态、Issue #29、带 PR 编号的阶段记录和 PR 索引。阶段分支在合入前整理成一个最终 commit。

### 测试边界

本阶段验证单卡 MoE BF16 后端，并补齐小批次 Decode 的 Triton 专家路径与 CUDA Graph。较大批次继续使用 PyTorch 专家实现。量化和多卡专家并行留待单独阶段。测试矩阵按各执行选项的前置条件选取组合。

### 进度

- [x] 从最新 `master` 创建阶段分支。
- [x] 将阶段范围、工作项和验收标准加入活动 Roadmap。
- [x] 建立关联 Draft PR #31。
- [x] 完成真实模型单卡加载、参考对照、执行路径和 HTTP 服务验证。
- [x] 完成有效配置矩阵、稳定性和性能测试。
- [x] 接入 MoE CUDA Graph、异步 Decode 和 GPU 元数据更新，复测编译 Prefill 的数值和性能。
- [x] 验证 1K–8K 输入的输出一致性、KV 页回收和显存分配，以及 8K HTTP 流断开和超限后恢复。
- [x] 整理单一阶段 commit、PR 验证记录与结果索引。
- [x] PR #31 已合入 `master`。


## 第二阶段：补齐 TP、PP 和 DP 执行能力

跟踪 Issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26)。先以 Qwen3-0.6B 稠密模型验证多卡路径。每个子阶段使用独立分支和 PR，合入时各保留一个 commit。四个子阶段全部验收后关闭 Issue。

| 子阶段 | 工作内容 | 验收标准 | 状态 |
|---|---|---|---|
| 2.1 PP2 输出正确性 | 校验跨 stage 的残差与最后一层归一化，修复导致 fast ops 和 CUDA Graph 输出偏差的路径 | 在单卡与 PP2 上对照固定输入的 hidden state、logits 和 greedy token。实测 eager、FlashAttention、fast ops、CUDA Graph，覆盖输入 128/512、批量 1/4 和 32 个输出 token。验证每个 rank 的完成、错误、取消和 KV 页回收 | 已合入 |
| 2.2 PP2 编译与图执行 | 分离各 stage 的本地计算和 NCCL 通信。验证编译 Prefill、Decode CUDA Graph 和两者组合，并明确不可用配置的报错 | 合法组合在 rank 间输出一致，记录实际编译与图回放次数、回退条件和性能对照 | 已合入 |
| 2.3 TP/PP 权重及 KV 分片 | PP 仅加载所属层和对应的输入、输出组件，TP 按 rank 加载权重与 KV head。完善组合配置的校验 | 按 rank 记录参数形状、加载峰值、KV 容量和输出一致性，覆盖 TP2、PP2 及可运行的组合 | 已合入 |
| 2.4 DP 在线路由 | 为 Engine 和 HTTP 接入 DP 副本路由、请求归属和回压，打通流式响应、取消及指标聚合 | 用 DP2 验证并发请求的独立归属、异常处理和资源回收，对照单副本及 DP2 在线吞吐和延迟 | 已验证，待审阅 |

阶段 2.1 已完成 Qwen3-0.6B 的 16 组单卡与 PP2 对照及 FP16/BF16 数值和请求生命周期验证。复现命令、误差和吞吐见 [PR #33 验证报告](pull_requests/0033-pp2-output-correctness.md)。

阶段 2.2 已完成 20 组 PP2 测试，覆盖编译 Prefill、Decode CUDA Graph 和异步 Decode。复现命令、预热开销和逐 rank 数据见 [PR #34 验证报告](pull_requests/0034-pp2-compiled-prefill.md)。

阶段 2.3 完成稠密 Qwen3 的 TP/PP 本地权重与 KV 分片。双卡实测及 TP2×PP2 Gloo 组合验证见 [PR #35 验证报告](pull_requests/0035-rank-local-sharding.md)。

阶段 2.4 已验证单端口 DP2 的请求分流、断连取消、页回收及副本故障处理。吞吐、延迟和复现命令见 [PR #36 验证报告](pull_requests/0036-online-dp-routing.md)。

## 第三阶段：修复模型列表输出换行

跟踪 Issue [#14](https://github.com/Mango03111/Mango-Infer/issues/14)，阶段分支为 `fix/14-model-list-newline`。修复和验证已完成，[PR #37](https://github.com/Mango03111/Mango-Infer/pull/37) 待审阅。复现命令和结果见[阶段验证记录](pull_requests/0037-model-list-newline.md)。

1. 在 `GET /v1/models` 的成功响应中，为序列化后的 JSON 追加一个 LF (`\n`)。其他响应沿用各自的序列化和分帧规则。
2. 增加响应字节断言，验证状态码、内容类型、模型 ID 和 `7d 0a`（`}\n`）结尾。运行 OpenAI 协议和服务回归检查。
3. 用 Qwen3-0.6B 启动真实 HTTP 服务，验证普通 `curl` 输出后终端提示符落到下一行，并检查响应仍可解析为 JSON。

## 第四阶段：模型架构扩展与执行解耦

目标是在同一套 CLI、HTTP 和调度链路上接入不同模型架构。模型适配器负责配置、权重映射、前向执行与分片规则，声明缓存需要和已验证的执行组合。模型专用实现集中于 `mango/models/architectures/`。目标目录及依赖见[架构文档](../architecture/ARCHITECTURE_PLAN.md#模型扩展目标架构)。

| 子阶段 | 实现范围 | 实机验收 | 状态 |
|---|---|---|---|
| 4.1 架构注册和启动校验 | 注册 Qwen3 Dense/MoE，按 `architectures` 和受控的 `model_type` 别名选择架构，区分 checkpoint 与文本配置。单卡 Worker 和在线 DP 共用部署校验，启动时拒绝不支持的架构、量化或并行组合。 | 真实 Qwen3 Dense BF16/FP8、MoE BF16、TP2、PP2 和在线 DP2。核对输出、加载时间、TTFT、TPOT、吞吐和显存，验证不支持的 checkpoint 在读权重前失败。 | 已合入 |
| 4.2 迁移现有 Qwen3 实现 | 将原生前向、MoE 权重校验、Qwen3 分片与 TP 模块名迁入适配器。通用 Safetensors 读取与模型映射分离。Runtime 经适配器取得前向、logits、可编译入口和 rank 本地缓存规格。独立保留 Transformers 对照路径。 | 实测 Dense BF16/FP8、MoE BF16、TP2、PP2 和在线 DP2。覆盖 eager、CUDA Graph、编译 Prefill 和适用的组合，核对逐 token、图回放及回退计数、KV 回收和性能。 | 已合入 |
| 4.3 接入第二个全注意力家族 | 使用小型 Llama checkpoint 验证架构注册、加载、现有 Paged KV 和 HTTP 链路。模型差异集中在适配器及注册项。 | 实机比较 Transformers 的 logits 和 greedy token，检查多请求、流式输出、长短输入以及 KV 释放，同时复测已支持的 Qwen3。 | 按当前计划跳过 |
| 4.4 接入小型混合模型 | 接入小型稠密 Qwen3.5 的单卡纯文本路径。按层类型分配 Paged KV、卷积状态和递归状态。使用固定状态槽，支持 eager、Decode 图回放、编译 Prefill 及两者组合。 | 实机对照整段和分块 Prefill、逐步 Decode、长输出、并发和取消。核对图回放和回退、编译计数、状态隔离和显存回收。同时复测已有模型。 | 已合入 |
| 4.5 完善混合缓存生命周期 | 接入前缀复用、抢占重计算和动态容量。前缀命中须同时恢复 KV 页和同一 token 边界的递归快照。Scheduler 只接受 CPU 容量与命中元数据。 | 实机比较冷启动、前缀命中和抢占恢复的输出、TTFT 与吞吐。验证快照逐出与状态不足时的重计算、取消和资源回收。同时复测已有模型。 | 实机验证完成，待审阅 |

4.1 对应 [PR #38](https://github.com/Mango03111/Mango-Infer/pull/38)，实现和实机配置见[阶段验证记录](pull_requests/0038-model-architecture-registry.md)。

4.2 对应 [PR #39](https://github.com/Mango03111/Mango-Infer/pull/39)，实现、实机负载和基线对照见[阶段验证记录](pull_requests/0039-qwen3-model-adapter.md)。

4.4 对应 [PR #40](https://github.com/Mango03111/Mango-Infer/pull/40)，覆盖 Qwen3.5-0.8B 的单卡纯文本推理、CUDA Graph Decode、编译 Prefill、并发状态隔离、长输出和既有 Qwen3 性能回归。详见[阶段验证记录](pull_requests/0040-qwen35-hybrid-text.md)。

4.5 对应 [PR #41](https://github.com/Mango03111/Mango-Infer/pull/41)，覆盖 Qwen3.5-0.8B 混合前缀复用、动态 KV 和抢占恢复。实机性能、并发数值差异和缓存成本见[阶段验证记录](pull_requests/0041-hybrid-cache-lifecycle.md)。

4.2 依赖 4.1。4.3 和 4.4 都依赖 4.2，可独立推进。4.5 依赖 4.4。小模型验收通过后，再为真实 Qwen3.8-27B-FP8 的多卡权重分片，以及 Qwen3.6-35B-A3B-FP8 的路由、共享专家和 FP8 专家执行分别安排验收。视觉输入、MTP、工具调用各自跟踪。

每个子阶段使用独立分支和 PR，最终保留一个带类型前缀的提交。分支需在真实 GPU 和真实 checkpoint 上通过正确性和性能验收，随后更新阶段进度和 PR 验证记录。

- 从该阶段 PR 的目标基线做 A/B 对照。固定硬件、模型、输入与输出 token、请求并发、种子和执行参数。分别记录启动/加载、首次编译和稳定运行。覆盖短输入、长输入、持续 Decode 和并发。
- 记录逐 token 或输出哈希、完成状态、TTFT/TPOT 的 P50 与 P95、吞吐、峰值与驻留显存、KV/状态槽位回收。保存预热次数、重复次数、执行计数和原始样本。新增架构另用参考实现验证正确性。
- 已支持路径存在可复现的延迟、吞吐或显存退化时，定位并修复后复测。对接近硬件波动的结果交替重复，依据样本波动判断。报告列出实际覆盖的执行组合与尚未验证的组合。
