VERDICT: FAIL

**12 格均已覆盖实际生产路径，9 格严格通过，3 格存在同一断言缺口。** 未发现生产搜索算法回归。

### 4×3 覆盖矩阵

| 生产搜索路径 | 全 NaN | 混合 NaN/±Inf + 极端有限值 | 有限候选不足 |
|---|---|---|---|
| P1 Vanilla CEM | ✅ RuntimeError | ✅ `mean ≥ 0.4` | ✅ RuntimeError |
| P1 Adapted CEM | ✅ RuntimeError | ✅ `best_seq ≥ 0.3` | ⚠️ 仅首坐标阈值 |
| P2 CF-JEPA CEM | ✅ RuntimeError | ✅ `best_a ≥ 0.3` | ⚠️ 仅首坐标阈值 |
| P3 实际 MPPI | ✅ RuntimeError | ✅ `a_out ≥ 0.0` | ⚠️ 仅首坐标阈值 |

### 唯一剩余缺口

以下三处均正确构造了 `n_fin=2 < 8`，但未直接断言返回动作属于两个有限评分候选。

- [P1 Adapted 第 1538 行](whatif/stage65d/eval_control_aligned_s65d.py#L1538)
- [P2 CF-JEPA 第 1596 行](whatif/stage65d/eval_control_aligned_s65d.py#L1596)
- [P3 MPPI 第 2797 行](whatif/stage65d/block_cf_cappo_simple_s65d.py#L2797)

实际断言均等价于 `isfinite(output) && 首坐标 >= min_fin - 1e-6`。

**独立构造反例已确认**，若三个候选首坐标分别为 `0.9375、0.875、0.874999523`，仅前两个评分有限，第三个评分为 NaN，第三个仍能通过上述断言。

最小补齐方式是保存两个有限候选的完整动作，直接验证返回序列等于其中之一。P3 比较对应的首个动作块即可。

### 其他签发条件

- ✅ 四条路径均直接调用真实生产搜索函数。
- ✅ [P3 验证 JSON 第 82–86 行](results/stage65d/simple_cappo_verify_s65d.json#L82) 三项均为 `true`。
- ✅ `whatif/stage65/` 与 HEAD `0b046ec` 逐字节比对，17 个源文件、678,067 字节，内容及 Git 索引零差异。
- ✅ 全程只读，未修改任何文件。两条 `verify` 的 exit code 0 采用你提供的实测记录，未独立重跑。

**最终结论：仅剩三处候选归属断言需要加强。生产选择器无需修改。**