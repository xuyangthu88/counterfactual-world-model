# 项目持久中文报告语言规范（`REPORT_LANGUAGE_POLICY_ZH`）

- **生效时间**：`2026-12-25`
- **指令来源**：用户最新指令——「让 agy 以后报告都用中文。」
- **适用仓库**：`/NFS/T5/kailais/others/WM/whatif-pushing`（以及关联运行根目录 `/home/kailais/whatif_review_20261124`）
- **协同入口**：与仓库根目录 [AGENTS.md](../AGENTS.md) 保持一致，最小追加、不覆盖项目既有科研与工程规则。

---

## 1. 适用范围

本规范对本项目中**此后生成或更新的全部面向人类阅读的汇报材料**永久生效，包括但不限于：

1. **阶段报告与最终报告**：`reports/stages/`、`reports/stage65g/`、`reports/stage65h_combo/` 及后续阶段目录下的全部 Markdown 报告。
2. **进度报告**：运行根目录及仓库中的 `*_progress.md` 等阶段进度说明。
3. **GitHub 报告与发布说明**：提交推送到 GitHub 的汇报文档与关键变更说明。
4. **用户答复与阶段摘要**：`*_answer.md`、`final_answer.md` 以及 Agent 向用户输出的最终回复文本。

---

## 2. 中文写作与图表要求

1. **全要素中文化**：
   - 标题、各级小节标题、正文论述、表格表头与表注、图注、结果分析、消融归因、局限性与未测清账均须使用中文。
   - 明确区分 `【已完成】`、`【部分完成 / 进行中】`、`【未测 / 后续计划】` 等状态标记，杜绝将未完成或计划中的实验表述为已实测结论。
2. **图中文字尽可能中文**：
   - 后续新绘或重绘的统计图、对比图与学习曲线中，图标题、坐标轴标签、图例、分组标签与关键注释应尽可能使用中文（绘图脚本应显式配置可用中文字体，如 Noto Sans CJK / SimHei / WenQuanYi 等，并设置 `axes.unicode_minus = False`，避免负号与中文乱码）。
   - 对于已冻结的历史英文原图，如无重绘必要可保留原图文件不变，但必须在紧邻图片下方的中文图注中完整说明图中横纵轴、各色图例、核心数值与物理结论。
3. **必要英文保留与中文解释**：
   - 以下要素可保留英文原形，但应在首次出现或图注/表注中给出准确中文解释：
     - **通用英文缩写与评测指标**：如 `AUROC`（受试者工作特征曲线下面积）、`AP`（平均精确率）、`RMSE`（均方根误差）、`AC-MPC`（动作条件模型预测控制）、`CEM`（交叉熵方法）、`OOD`（分布外）、`ID`（分布内）、`EMA`（指数移动平均）、`ECC`（显存纠错码）、`pp`（百分点）。
     - **代码标识符、模型变体名、参数与路径**：如 `b1_canon`、`b1_numerics_min`、`b1_no_dom_emb_hdrop`、`dom_emb`、`--force-zero-contact`、`--p3-phi-tiebreak 0.15`、`results/stage65f/*.json`。
     - **论文名、外部方法名与基准名**：如 `WhatIf`、`CF-JEPA`、`Fork-JEPA`、`LeWM`、`NCII`、`SPARTAN`、`Causal-JEPA`、`FetchPush`、`FetchSlide`、`OGBench`、`PushT`、`CausalWorld`。

---

## 3. 数学公式渲染规范

1. **直接数学环境渲染**：
   - 行内公式一律使用单个美元符包裹：`$...$`（例如 $R^2_{\text{PE}}$、$e_{\text{con}} := 0$、$\tau_{\text{end}} = 0$）。
   - 独立公式块一律使用前后各空一行的双美元符包裹：`$$...$$`。
2. **严禁使用代码块包裹公式**：
   - 不得把数学公式放进三反引号代码围栏（包括普通代码围栏、`math` 或 `latex` 语言标记的代码围栏），确保在 GitHub 页面与常规 Markdown 阅读器中直接渲染为数学排版。
3. **跨渲染器兼容性**：
   - 指示函数优先写作 $\mathbb{I}[\cdot]$ 或 $\mathbf{1}[\cdot]$，避免部分 GitHub/KaTeX 环境下 `\mathbb{1}` 渲染失败。
   - 多位数字千分位或带单位公式按标准 LaTeX 书写（如 $2{,}314{,}827$、$+6.00\text{ pp}$），不改变任何原始公式的数学含义、符号定义或约束条件。

---

## 4. 豁免范围与防冒充边界

以下文件属于原始记录或外部文献，**无需改译为中文，严禁篡改原内容或改译冒充**：

1. **原始机器日志与结构化数据文件**：包括 `.log`、`.jsonl`、`stdout`/`stderr`、训练/评测原始 `.json`、`.csv`、校验和 `SHA256SUMS.txt` 等。
2. **第三方与历史审核原文**：包括退出登录前已完成的历史 Claude 讨论/审计原稿（如 `results/stage65f/claude_*.md`、`results/stage65g/claude_*.md`）、Codex 审计原稿（如 `results/stage65d/codex_*.md`）、上游仓库文档与英文论文原文。
3. **程序源代码与配置键名**：实验代码、配置字典键名、CLI 参数及检查点元数据保持原状；本规范不要求也不允许借翻译之名改动实验代码、训练进程或模型权重。

---

## 5. 与核心叙事、无 Claude 指令及既有报告的协同

1. **保核心叙事不变**：所有报告与分析始终紧扣论文唯一核心叙事——**因果图建立 $\to$ 事实轨迹溯因 $\to$ 根据因果图反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度**；控制实验严格用于验证更准确反事实物理预测所带来的决策增益。
2. **零新增 Claude 调用**：继续严格执行 `2026-12-23` 无 Claude 指令，所有验证均由 AGY 独立完成；引用退出登录前的历史 Claude 文档时须准确标明「历史只读存档」，绝不冒充新审核。
3. **既有报告处理台账（`2026-12-25` 落地）**：
   - **原样保留的既有中文报告**：
     - [65f-stage1-q2-q3-unified-contact-acmpc-supervision.md](stages/65f-stage1-q2-q3-unified-contact-acmpc-supervision.md)
     - [65f-stage2-acmpc-p2-causal-proof-p1-p3-early.md](stages/65f-stage2-acmpc-p2-causal-proof-p1-p3-early.md)
     - [65f-stage3-complete-p1-p2-p3-breakthrough-and-q1-q5-ablations.md](stages/65f-stage3-complete-p1-p2-p3-breakthrough-and-q1-q5-ablations.md)
     - [stage65h_b1_combo_report_s6501.md](stage65h_combo/stage65h_b1_combo_report_s6501.md)
   - **已原路径完成中文翻译更新的未交付英文阶段报告**（数值、公式、协议与图链 100% 保持不变，旧英文原稿已独立备份至运行根目录 `backup_en_reports_20261225/`）：
     - [65f-stage4-all7-b1-ablations-q5-hdrop-breakthrough-and-p1p2p3-causal-proof.md](stages/65f-stage4-all7-b1-ablations-q5-hdrop-breakthrough-and-p1p2p3-causal-proof.md)
     - [65f-stage5-complete-p3-all-families-all15-p2-and-p1-mechanisms.md](stages/65f-stage5-complete-p3-all-families-all15-p2-and-p1-mechanisms.md)
     - [stage65g_report_s6501.md](stage65g/stage65g_report_s6501.md)
