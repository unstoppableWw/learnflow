# 实现说明与反思（NOTES）

## 1. 题目二中 3 个最重要的工程决定

1. **持久化存储选用 SQLite（WAL 模式 + 短事务）**
   - 实现：`learnflow/storage.py` 拆为 `sessions`、`messages`、`idempotency` 三张表，开启 `WAL` 与 30s `busy_timeout`，仅在读写瞬间持短连接/短事务。
   - **放弃方案**：放弃“单个 JSON 文件 + 临时文件原子替换”，因为多进程并发写单文件极易互相覆盖，Windows 下频繁 `os.replace` 易触发权限冲突，且历史变长后全量读写开销线性恶化。

2. **并发控制选用“进程内 `threading.Lock` + 每会话独立 OS 文件锁（`fcntl`/`msvcrt`）”**
   - 实现：`learnflow/locks.py` 对 `(db_path, session_id)` 先加进程内线程锁（解决同进程多线程），再对独立锁文件加内核文件锁（解决跨进程），不同会话锁不同文件完全并行。
   - **放弃方案**：放弃“SQLite 写事务包住整轮 `handle_message`”（会锁死整库导致不同会话互等）；放弃“SQLite 租约锁表”（进程崩溃需等租约过期且需维护心跳续期）；放弃引入第三方 `filelock`（严守“包本身只用标准库”约束）。

3. **失败回滚（`TurnFailed`）选用“内存工作副本推演 + 结束时单事务落库”**
   - 实现：`handle_message` 在内存中操作 `_WorkingState` 副本完成全部 `max_tool_rounds` 循环与工具执行，全部成功后再在单个 `BEGIN IMMEDIATE` 事务中原子写入状态、两条历史消息与 `client_msg_id` 幂等记录。
   - **放弃方案**：放弃“每执行一个工具立即落库、失败再回写旧快照”，因为进程中途异常退出会留下半执行脏状态，且增加无效写盘与补偿复杂度。

---

## 2. 题目二与题目一设计的差异及原因

| 维度 | 题目一（线上生产架构） | 题目二（LearnFlow Lite 实现） | 差异原因 |
|---|---|---|---|
| 存储与锁 | PostgreSQL + Redis 分布式锁 + OSS/向量库 | 单机 SQLite WAL + 本地每会话文件锁 | 题目二限定单机运行且包本体仅用标准库，不能引入外部中间件 |
| 上下文管理 | 滑动窗口 + 后台异步滚动摘要 | 代码拼接动态 System Prompt + 最近 10 轮历史 | 题目二严禁额外调 `llm.complete()`，否则会错位消费 `ScriptedLLM` 预设回复 |
| 流程范围 | 多方式共存、课中旁路插话栈、两阶段异步拆课出题 | 单课内状态机执行、3 个固定工具、静态配置校验 | 题目二聚焦核心引擎与并发可靠性，课程与题目已静态提供 |

---

## 3. 细节约定与已知局限

- **未写清处的合理决定**：
  - `max_tool_rounds` 显式拒绝 `bool`（`True`/`False`）；`client_msg_id=""` 按非 `None` 有效 ID 处理。
  - `ask_question` 严禁输出 `question.answer`；`grade_answer` 在判错后会在工具返回中告知正确答案（此时待答题已清空）。
  - 每次 `handle_message` 向模型传入最近 10 轮（20 条）历史，稳健满足“至少最近 5 轮”要求。
- **已知局限**：
  - 锁目录 `.<db>.locks/` 下会保留 0 字节 `.lock` 文件（为避免 `unlink` 正在被其他进程打开的文件导致锁失效竞态，释放锁时故意不删文件）。
  - 进程内 `_thread_locks` 字典未做淘汰回收，长驻高基数会话服务需改为弱引用或定期清理。
  - `ask_question` 通过 `len(asked) % len(questions)` 顺序循环，若课程题库在会话中途增删题目会影响映射位置。

---

## 4. AI 工具使用与纠错实例

- **使用的 AI 工具**：Antigravity（Gemini 模型），用于协助拆解需求边界、起草技术对比方案、实现代码与编写多进程/边界单元测试。
- **AI 输出修正实例**：
  1. **Windows 跨进程文件锁细节修正**：最初设计在 Windows 下使用 `msvcrt.LK_LOCK` 并在拿锁前向锁文件写入 1 字节 `b"\0"`。复盘时发现两个真实隐患：一是 `LK_LOCK` 阻塞超 10 秒会直接抛 `OSError`；二是 Windows 文件锁为强制锁，并发进程在拿锁前尝试写入会被拒报 `PermissionError`。最终改为 `os.open(O_CREAT | O_RDWR)` + `msvcrt.LK_NBLCK` 非阻塞短休眠重试且不预写字节，并在 Windows 11 上通过 `multiprocessing (spawn)` 并发测试验证通过。
  2. **第三方依赖边界确认与冗余测试清理**：在讨论并发锁是否引入 `filelock` 时，重新核对 `README.md`“包本身只用标准库”与 `pyproject.toml` 空依赖约束后明确放弃第三方库；另在编写 `tests/test_engine.py` 的 `test_done_session_continues_and_rejects_any_tool` 时清理了 AI 初稿里重复声明的无效 `ScriptedLLM` 代码块。
