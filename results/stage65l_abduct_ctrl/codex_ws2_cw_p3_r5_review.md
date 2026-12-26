已只读核查第 543–554 行。仅 `res1.status == 2` 时进入第二阶段纯 L1 松弛求解，其余失败状态均立即抛出 `RuntimeError`，无静默回退。WS2 阻塞项 #2 已消除。

VERDICT: PASS