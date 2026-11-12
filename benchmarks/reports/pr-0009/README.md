# PR #9 性能测试状态

2026-11-13：已恢复并完成全部性能测试。

- 基线：36 组、108 次测量，干净 revision `5de8a4d7de572a4715b69c2f3d179fecc6d8f4a1`。
- 当前实现：72 组、216 次测量，输出 hash、工作量恒等式和终态资源检查全部通过。
- 合计：324 次测量；正式结果见 `before-capacity.json`、`after-capacity.json` 和 `comparison.json`。
- CLI 自动容量、单请求容量拒绝、请求超时 smoke 均通过，结果见 `cli-auto.json` 和 `cli-smokes.json`。

此前暂停期间生成的旧测量结果已移出仓库，不参与本次结论。
