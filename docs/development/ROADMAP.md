# Mango-Infer 后续开发路线图

本文档从现有实现基线继续规划，范围聚焦于 **PD 分离之前** 的功能完善、硬件验证和性能优化。PD 分离、跨设备 KV 传输及光交换网络调度不属于本路线图，后续单独立项。

此前的完整阶段规划和历史进度已封存于 [ROADMAP_ARCHIVE.md](ROADMAP_ARCHIVE.md)。本路线图记录当前仍开放的功能缺口和已确认的首个阶段；后续阶段的拆分、分支和 PR 顺序将在评审后逐步补充。NVFP4 暂缓，不纳入当前开发范围。

## 当前基线

- 请求调度、Paged KV、本地前缀缓存、流式生成、基础服务和 Docker 启动已具备。
- 完整 Qwen3-30B-A3B BF16 已在 A100 80GB PCIe 完成单卡推理验证。Triton 专家路径支持 batch 1–4 的 Decode 图及 GPU 元数据更新。
- TP/PP/DP 基础执行已合入，但多卡能力仍有正确性、分片和在线请求路由缺口。
- 单卡 dense FP8 已合入，已验证显存收益；当前实测吞吐低于 BF16。
- Chat Completions 工具调用尚未实现。

## 当前 Feature 缺口

| Feature | 当前缺口 | 后续工作方向 | 跟踪项 |
|---|---|---|---|
| FP8 性能 | FP8 常驻显存约为 BF16 的 46.8%，但 Qwen3-0.6B 实测吞吐约低 26%～31%；瓶颈尚未通过算子级 profiling 确认 | 分解 Prefill/Decode 与 Linear 耗时，评估量化/GEMM 融合和投影合并，增加不同模型及 batch 对比 | Issue [#28](https://github.com/Mango03111/Mango-Infer/issues/28) |
| TP/PP/DP 完整性 | PP fast/graph 输出偏差；PP 与 compile 组合不支持；TP/PP 尚未 rank-local 加载权重和 KV；DP 尚未接入在线请求路由 | 修复或明确拒绝不正确组合，实现 rank-local 分片与 HTTP/Engine DP 请求分发 | Issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26) |
| OpenAI 工具调用 | `/v1/chat/completions` 尚不能生成标准 `tool_calls`，也没有 Qwen3 增量解析和多轮 tool 消息支持 | 建立可插拔 Parser，支持协议校验、非流式/流式 tool calls 与 `role=tool` 多轮对话 | Issue [#15](https://github.com/Mango03111/Mango-Infer/issues/15) |
| 模型状态接口 | 已报告返回内容存在换行错误 | 修复响应格式并增加接口回归测试 | Issue [#14](https://github.com/Mango03111/Mango-Infer/issues/14) |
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
- [ ] 完成独立审阅并合入。
