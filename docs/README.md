# Mango-Infer 文档

按主题浏览项目架构、使用方法、部署方式和开发记录。

| 文档 | 内容 |
|---|---|
| [架构规划](architecture/ARCHITECTURE_PLAN.md) | 当前模块职责、依赖方向和未完成目标架构 |
| [开发路线图](development/ROADMAP.md) | PD 分离前的功能缺口和性能优化范围 |
| [封存路线图](development/ROADMAP_ARCHIVE.md) | 历史阶段计划与交付状态 |
| [开发流程](development/README.md) | 本地检查、GPU 测试和 PR 交付约定 |
| [协作贡献流程](development/contribution-workflow.md) | Issue 认领、任务分工、并行协作、审阅和合并规则 |
| [Docker 部署](deployment/docker.md) | 镜像构建、GPU 选择、容器服务和 Compose |
| [端到端 benchmark](benchmarks/end-to-end.md) | Engine、KV、执行模式与流式性能测试 |
| [在线 HTTP benchmark](benchmarks/online-throughput.md) | 服务端并发、流式延迟和吞吐测试 |
| [Qwen3.5 MangoInfer 与 vLLM 对比](benchmarks/qwen35-framework-comparison.md) | 阶段 4.5 完成后的 RTX 4090 跨框架实测 |
| [单机在线数据并行](guides/online-data-parallel.md) | 单端口 DP 启动、请求行为和监控 |
| [Qwen3.5 混合缓存](guides/hybrid-cache.md) | 前缀复用、动态 KV、抢占恢复与指标 |
| [流式客户端示例](guides/streaming-client.md) | 调用原生 NDJSON 流式接口 |
| [PR 开发记录](development/pull_requests/README.md) | 每个阶段的实现、测试和性能数据索引 |
