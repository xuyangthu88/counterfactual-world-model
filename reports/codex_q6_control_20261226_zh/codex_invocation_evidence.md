# 服务器 Codex 调用命令与实际解析模型核验证据（`agy_codex_q6_control_20261226`）

> **核验时间**：`2026-12-26 20:57 +08`  
> **核验结论**：**精确命中 `gpt-6.3-astra` / `xhigh` / `sandbox: read-only`，零静默替换，零源码修改，零 GPU 占用，零 Claude 调用，完整公开答复已原样无改写落盘。**

## 1. 完整调用命令与运行时元数据

- **工作目录**：`/NFS/T5/kailais/others/WM/whatif-pushing`
- **二进制路径与版本**：`/home/kailais/.local/share/fnm/node-versions/v20.20.1/installation/bin/codex`（`codex-cli 0.180.0`）
- **启动 / 结束时间**：`2026-12-26T20:37:28+08:00` $\to$ `2026-12-26T20:55:40+08:00`（耗时 `18m 12s`，退出码 `0`）
- **原始元文件**：`/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_cmd_meta.txt`
- **完整输入提示词**：`/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_prompt.txt`
- **原始标准输出 / 标准错误日志**：
  - `/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_stdout.log`
  - `/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_stderr.log`

实际执行的精确命令如下：

```bash
codex exec \
  -C /NFS/T5/kailais/others/WM/whatif-pushing \
  -m gpt-6.3-astra \
  --effort xhigh \
  -s read-only \
  --web-search live \
  --config 'approval_policy="never"' \
  -o /home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_answer.md \
  - < /home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_prompt.txt
```

## 2. 实际解析模型与推理档位双重核验（绝无静默替换）

| 核验维度 | 请求值 | `stderr` 会话头部实测 | Codex 持久会话 JSONL 实测 | 一致性判定 |
| :--- | :--- | :--- | :--- | :---: |
| **模型名称** | `gpt-6.3-astra` | `model: gpt-6.3-astra` | 全部 6 处模型 provenance 字段均为 `['gpt-6.3-astra']` | **精确一致（零替换）** |
| **推理强度** | `xhigh` | `reasoning effort: xhigh` | 全部 3 处 effort 字段均为 `['xhigh']` | **精确一致** |
| **提供方** | `openai` | `provider: openai` | `['openai']` | **精确一致** |
| **沙箱权限** | `read-only` | `sandbox: read-only` | `sandbox_policy = {"type": "read-only"}` | **严格只读** |
| **审批策略** | `never` | `approval: never` | `approval_policy = "never"` | **非交互只读** |
| **会话 ID** | — | `01a2b25b-2a9f-7322-b4e5-e4b3194d2d83` | `rollout-2026-12-26T20-37-28-01a2b25b-2a9f-7322-b4e5-e4b3194d2d83.jsonl` | **已落盘可溯源** |

- **持久会话 JSONL 完整路径**：`/home/kailais/.codex/sessions/2026/12/26/rollout-2026-12-26T20-37-28-01a2b25b-2a9f-7322-b4e5-e4b3194d2d83.jsonl`
- **会话执行统计**：`CommandExecution = 211`（只读核查仓库文件/JSON）、`Reasoning = 66`、`Extension = 17`、`McpToolCall = 16`（查阅上游论文与 GitHub 固定提交）；`stderr` 汇总 `tokens used = 268,268`，会话跨步累计 `input_tokens = 11,424,726`（`cached = 11,215,004`）、`output_tokens = 58,546`。

## 3. 未经改写原答完整性校验

| 校验项 | 实测值 |
| :--- | :--- |
| **原答落盘路径** | `/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_answer.md` |
| **文件大小 / 行数** | `122,174` 字节 / `3,579` 行 |
| **SHA-256 校验和** | `67591cac6c0b9c19a663e323323f26c721846a8a04b35b533bde38a2494ed450` |
| **与 `stdout.log` 字节比对** | `answer == stdout.rstrip()` 为 `True`（仅末尾换行差 1 字节） |
| **是否经过 AGY 改写** | **否（由 `codex exec -o` 直接写出，保持只读原样）** |
| **代码围栏公式检查** | 三反引号围栏数量为 `0`，全篇数学公式均直接渲染于 Markdown 数学环境 |

## 4. 合规与零干扰核验

- **GPU 占用**：`0`（全程未分配或调用任何 GPU；永久禁用 `{2, 4, 8}` 规则未受影响）。
- **源码与实验**：零源码修改、零新实验启动、零 Claude 调用。
- **并行活跃任务隔离**：独立任务 `agy_followup_20261226` 未受任何干扰（已于 `20:42` 自行完结并提交 `eee81d6`）；后台 `stage65g` 与 `stage65i` 队列零中断（期间 `full_p3_E6_notail` 于 `20:43` 自行完成第 8 域并落盘正式 JSON）。
