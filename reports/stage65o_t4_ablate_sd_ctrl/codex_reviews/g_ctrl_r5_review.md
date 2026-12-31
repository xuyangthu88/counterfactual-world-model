# Stage 65o 控制器模块 R5 只读复审

**R4 遗留的两项阻断均已修复，42/42 项拒绝记录完整，三份源码 SHA-256 全部一致。**

本轮严格执行只读核查，未修改任何文件，未运行训练、实验或验证脚本。实测结果依据现有 JSON 记录核验。

## 一、B6.1 UUID 严格完整匹配

**通过。**

- `ctrl_s65o.py:150–152` 使用 `\A` 和 `\Z` 严格限定字符串首尾。
- `ctrl_s65o.py:235` 调用 `_GPU_UUID_RE_S65O.fullmatch(uid)`。
- `ctrl_s65o.py:2445` 对同一分段的启动事件和检查点事件同时追加实际换行符 `\n`，准确覆盖 R4 发现的绕过场景。
- `verify_ctrl_s65o.json:141–145` 已记录 `ecc_uuid_trailing_newline`，其中 `rejected=true`，异常类型为 `RuntimeError`，异常消息符合预期。

## 二、B6.3 PushT 部分末块严格布尔校验

**通过。**

`ctrl_s65o.py:356–378` 已实现以下检查。

- 数组必须为一维、长度等于当前回合块数、数据类型为 `np.bool_`。
- 列表必须长度匹配，且逐元素满足 `type(v) is bool`。
- 数组分支在完成布尔类型校验后才进行转换。
- 部分末块通过 `dn_vals[bi] is not True` 拒绝非真实布尔终止标志。

四项新增拒绝记录均已核实。

| 拒绝用例 | 源码行号 | JSON 行号 | 核验结果 |
|---|---:|---:|---|
| `pusht_done_false_partial_final_block` | 2464–2470 | 181–185 | 通过，拒绝布尔假值 |
| `pusht_done_str_false_partial_final_block` | 2471–2477 | 186–190 | 通过，拒绝字符串 `"False"` |
| `pusht_done_int_two_partial_final_block` | 2478–2484 | 191–195 | 通过，拒绝整数 `2` |
| `pusht_done_nan_partial_final_block` | 2485–2491 | 196–200 | 通过，拒绝含 `np.nan` 的浮点数组 |

四项均记录 `rejected=true` 和 `RuntimeError`，异常消息与对应校验分支一致。

## 三、逐项落盘核查

已独立比对源码用例名称、JSON 键名、登记数量、拒绝标志、异常类型及异常消息。

| 验证字段 | 源码用例数 | JSON 记录数 | 拒绝成功数 |
|---|---:|---:|---:|
| `b1_sd_lock_rejection_cases` | 13 | 13 | 13 |
| `b6_p3_resume_rejection_cases` | 25 | 25 | 25 |
| `b6_e2e_corrupted_resume_file_cases` | 4 | 4 | 4 |
| **合计** | **42** | **42** | **42** |

全部 42 项名称唯一，无缺失、无额外记录、无重复、无无效拒绝记录。JSON 顶层 `all_passed=true`。

## 四、SHA-256 独立核验

已读取三份完整磁盘源码，在内存中独立计算 SHA-256，并与 `verify_ctrl_s65o.json:1696–1700` 逐位比较。

| 源码文件 | 独立计算的 SHA-256 | 结果 |
|---|---|---|
| `__init__.py` | `f7f9da6317dcd41fc24eea2c615f78404311ffb108131c2c27966d878ec2bbde` | 一致 |
| `gpu_health_s65o.py` | `0e580fafc91fcb316dd6082a5fc3c6b3ea774b4f467e72678ba0d98272f41e64` | 一致 |
| `ctrl_s65o.py` | `f9ec5c0c197b3433016f688388dfee67ce29e74f411936ebc5d04372f667c274` | 一致 |

两份锁定文件的摘要与 R4 完全一致，只读边界保持完好。

## 五、最终裁决

R4 两项遗留阻断均已闭合，新增 5 项拒绝用例全部落盘且符合预期。R2/R4 已通过的其他项目沿用原结论。本轮限定复审范围内无剩余阻断项。

VERDICT: PASS