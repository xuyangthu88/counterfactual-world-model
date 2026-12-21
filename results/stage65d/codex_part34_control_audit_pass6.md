VERDICT: PASS

**按 Pass 5 签发标准，12/12 格全部通过，三处精确归属断言均已补齐。**

| 生产搜索路径 | 全 NaN | 混合 NaN/±Inf + 极端有限值 | 有限候选不足 |
|---|---|---|---|
| P1 Vanilla CEM | ✅ RuntimeError | ✅ mean ≥ 0.4 | ✅ RuntimeError |
| P1 Adapted CEM | ✅ RuntimeError | ✅ best_seq ≥ 0.3 | ✅ 完整序列精确归属 |
| P2 CF-JEPA CEM | ✅ RuntimeError | ✅ best_a ≥ 0.3 | ✅ 完整序列精确归属 |
| P3 实际 MPPI | ✅ RuntimeError | ✅ a_out ≥ 0.0 | ✅ 首个动作块精确归属 |

**终审核对**

- ✅ [P1 L1533–1540](whatif/stage65d/eval_control_aligned_s65d.py#L1533)、[P2 L1589–1600](whatif/stage65d/eval_control_aligned_s65d.py#L1589)、[P3 L2790–2799](whatif/stage65d/block_cf_cappo_simple_s65d.py#L2790) 均保存两个有限候选，并使用指定的 `any(... == 0.0)` 精确断言。
- ✅ [验证 JSON L82–86](results/stage65d/simple_cappo_verify_s65d.json#L82) 三项均为 `true`，与 Pass 5 一致。该 JSON 未纳入 Git，缺少旧版快照，无法证明全文逐字节未变。
- ✅ `whatif/stage65/` 全部 17 个源文件、678,067 字节与 HEAD `0b046ec` 逐字节一致，Git 索引零差异。

全程只读，未修改任何文件。exit code 0 采纳你提供的实测记录，未独立重跑。

**Pass 5 唯一剩余断言缺口已关闭，生产选择器无需修改。**