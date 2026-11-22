# Mango-Infer 后续开发路线图

本文档从现有实现基线继续规划，范围聚焦于 **PD 分离之前** 的功能完善、硬件验证和性能优化。PD 分离、跨设备 KV 传输及光交换网络调度不属于本路线图，后续单独立项。

此前的完整阶段规划和历史进度已封存于 [ROADMAP_ARCHIVE.md](ROADMAP_ARCHIVE.md)。本路线图先记录当前仍开放的功能缺口；后续阶段的拆分、分支和 PR 顺序将在评审后逐步补充。NVFP4 暂缓，不纳入当前开发范围。

## 当前基线

- 请求调度、Paged KV、本地前缀缓存、流式生成、基础服务和 Docker 启动已具备。
- 单卡 MoE 后端已合入；完整 Qwen3-30B-A3B 在 A100 80GB 上的运行尚待实机验证。
- TP/PP/DP 基础执行已合入，但多卡能力仍有正确性、分片和在线请求路由缺口。
- 单卡 dense FP8 已合入，已验证显存收益；当前实测吞吐低于 BF16。
- Chat Completions 工具调用尚未实现。

## 当前 Feature 缺口

| Feature | 当前缺口 | 后续工作方向 | 跟踪项 |
|---|---|---|---|
| A100 上的 MoE 实际运行 | 尚未在 A100 80GB 上用 Qwen3-30B-A3B 完成端到端验证 | 验证权重加载、单请求生成、显存占用、稳定性与基准性能 | Issue [#29](https://github.com/Mango03111/Mango-Infer/issues/29) |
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
