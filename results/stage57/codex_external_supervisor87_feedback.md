## AGY85 中期只读结论

取证截止：2026-12-11 19:38 +08。未修改代码、未启动训练、未等待结束。

总体结论：Stage57/v8 只能判定“结构前检部分成立，正式验收远未完成”。60% 目标未达到；正式 v8 权重、测试 R²、训练后图审计和控制结果均不存在。

| 项目 | 状态 | 证据与问题 |
|---|---|---|
| 当前提交 | 未修 | HEAD=`6802c1c89056e96ee58567ecfa25237d99e6ea08`，仍是 Stage56。Stage57 均为未提交工作文件；本地缓存 `origin/main` 甚至仍为 `79775bb...`，不能视为已上传。 |
| v8/v7 产物隔离 | 部分 | 当前源码使用 `whatif_v8_s57.py`，无 v7 权重/JSON 混入；但仍残留 `__pycache__/whatif_v7_s57...pyc`，且 [stage56_forensic_audit.json](/NFS/T5/kailais/others/WM/whatif-pushing/results/stage57/stage56_forensic_audit.json) 是旧审计，不能算 Stage57 证据。 |
| 纯图与结构掩码 | 已修（结构） | [official_envs_s57.py:93](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/official_envs_s57.py:93) 明确禁止 PROPRIO↔OBJ；OBJ/STATIC 动作在模型内归零。关闭图后被动物体分支差为零，说明动作旁路在结构上被阻断。 |
| 完整原生观测进入图 | 部分 | Gate1 只是把同一映射函数重新作用于采集数据，再与采集时生成的图张量比较，[verify_stage57.py:71](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/verify_stage57.py:71)，属于接口自洽检查，不是原生观测可逆重构；Fetch/OGB/CW 的目标字段也未作为动力学图输入。 |
| 未来动作经图作用于物体 | 部分 | 无图时严格无被动物体动作差、有图时随机初始化即有梯度；但 Gate4 是随机权重结构检查，[verify_stage57.py:121](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/verify_stage57.py:121)，不能证明训练后确实学到接触边。 |
| 前检九项 | 部分 | [verification_stage57.json](/NFS/T5/kailais/others/WM/whatif-pushing/results/stage57/verification_stage57.json) 九项 PASS 主要覆盖形状、掩码、随机梯度和数据协方差；不能替代训练后图质量。 |
| 被动物体 H1/H5 效果 R² | 未修 | 当前目录没有 `wm_s57_whatif_v8_full.pt`、`decomposed_r2_s57.json` 或训练日志。声称的约 0.055/0.046 没有落盘证据，且显著低于 0.60，只能判未达到。 |
| 明确学习阻碍 | 部分发现 | 500 步时边门已在 step251 解冻，稀疏损失要 step700 才启用，因此低 R² 不能归因于过早稀疏。当前损失确有接触过采样、全部六对差分及归一化，但差分项使用同时包含绝对运动的 `scale_dyn`，可能稀释小动作效果；尚无消融证据证明这是主因。 |
| 外生单因素消融 | 未修 | Gate6 只检查键名差异。full 在共享层之前额外初始化 `neural_exo_*`，[whatif_v8_s57.py:193](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/whatif_v8_s57.py:193)，会改变后续共享层初值及随机批次序列；因此训练实验并非真正“只差一条路径”。 |
| 因果边指标 | 部分 | 代码明确把 `ep_*` 称为 graph proxy，边界披露正确；但没有真值边标签、PR/AUROC，也没有训练后 contact/non-contact 边概率 JSON。 |
| 八域 F=5 动作块 | 已修（接口/数据） | 八域均采集、训练、搜索、执行 5 个独立原生动作；Gate7 报告无 hold，训练样本数分别为 1503/1472/1536/1536/1536/1473/1467/1536。正式控制尚未运行。 |
| 目标、恢复与 witness | 部分 | 32 个独立 seed/域已生成；但 Gate8 只重放每域前2个 episode，却报告为“100% witness”。OGB 检查主动忽略观测尾部，[verify_stage57.py:210](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/verify_stage57.py:210)，规划时又覆盖目标尾部，[planner_s57.py:148](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/planner_s57.py:148)，更接近放松断言，不能证明完整接口已修复。 |
| 目标视界/难度 | 部分 | 规划起点到目标为5块×5步；但 OGB 先有3块 warmup，所以目标距原始 reset 实为40步、距规划起点25步，应透明披露。生成器若16次均未达难度阈值仍保存 best，没有硬性 `best_disp >= min_disp` 断言。 |
| CEM/FORK 搜索 | 部分 | JEPA 使用终端 latent MSE，[planner_s57.py:228](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/planner_s57.py:228)；P=300/E=30/H=5，PushT 30轮、其余10轮，执行完整首块。Gate9只检查输出形状/有限值并硬写布尔 PASS，未与固定上游源码逐行或数值对照；仓库也没有固定 `stable-worldmodel@21446f1e` 副本，故“exact”未验证。 |
| 官方奖励/成功 | 部分 | 最新目标状态搜索授权已落实，不应因非官方奖励搜索而拒绝。但当前报告成功是自定义目标状态容差，不是环境官方 success/reward；正式报告必须并列披露，不能称官方成功率。 |
| 数据/探针/评测隔离 | 未修 | 训练、val、test、9M eval seed 分离；但 M-ID 动作探针在每个 val/test 内部重新半分拟合固定 ridge，[train_and_eval_s57.py:619](/NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage57/train_and_eval_s57.py:619)，不是 train 拟合后冻结到评测，也不是论文所述 RidgeCV。 |
| 基线公平性 | 部分 | 明确是本地状态复现、非官方视觉原版；参数约13.1–13.6M，远大于 v8 的0.42–0.95M，且默认 JEPA 每步128/域、v8仅12/域，未见刻意弱化。现有 [mid_eval_s57.json](/NFS/T5/kailais/others/WM/whatif-pushing/results/stage57/mid_eval_s57.json) 中三种基线测试动作探针 R²均为负，不能宣称基线有效。 |
| 正式控制 | 未验证 | 无任何 `cem_s57_*.json`；搜索成功率、官方奖励及恢复环境均待验证。 |
| 旧实验停止/保留 | 未验证 | Stage55/56及旧审计产物仍保留；没有停止记录或进程清单证据，不能确认旧实验已停。 |

当前存在的训练权重仅：

- `wm_s57_lewm_s57.pt`：54,000,897 bytes
- `wm_s57_fork_jepa_s57.pt`：56,010,460 bytes
- `wm_s57_fork_jepa_s57_forks_only.pt`：54,003,217 bytes
- v8及全部 v8 消融权重：不存在

审计期间文件确实继续变化：`whatif_v8_s57.py` 与 `train_and_eval_s57.py` 于19:35:25被覆盖，随后 forks-only 权重和 M-ID JSON 才出现。因此本结论只对应上述截止快照。容器的 `sha256sum` 被 `bwrap` 权限故障拦截，未取得可靠文件 SHA256；不能伪报，已给出 HEAD、精确时间和文件尺寸作为当前指纹。