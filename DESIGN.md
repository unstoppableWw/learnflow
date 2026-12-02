# AI 学习伙伴：学习方式与后端架构设计（DESIGN）

## 1. 学习方式表示：代码硬边界 vs 模型软表达

学习方式本质上是**配置驱动的有向状态机（Workflow Config）**，每个步骤定义 5 项内容：

- `tools`：本步允许调用的工具白名单（如 `explain`、`ask_question`、`grade_answer`、`search_material`）。
- `context_policy`：本步注入给模型的材料范围（本课正文、薄弱知识点标签、最近 N 轮历史或全书 RAG 片段）。
- `ui_panel`：前端跟随步骤切换的视图声明（如 `lesson_reader`、`quiz_card`、`weakness_summary`、`free_chat`），驱动页面内容自动变化。
- `next`：按顺序求值的确定性流转规则（`after_tool`、`correct_count`、`wrong_count`、`student_intent` 等）。
- `prompt_hint`：给模型的教学风格与引导指令。

**职责划分原则：确定性规则归代码，开放性表达归模型。**

| 由代码强保证（不可被模型绕过） | 交给模型判断（发挥泛化能力） |
|---|---|
| 每步可用工具白名单与越权拦截 | 讲解措辞、举例方式与循循善诱的语气 |
| 客观题判分、对错计数、错题本写入与步骤流转 | 识别学生是否提出题外话或困惑点 |
| 题目按序抽取与“出题不泄露答案” | 根据薄弱点生成针对性总结或推荐学习方式 |
| 幂等去重、事务提交、并发串行与限流排队 | 开放性自由提问的组织与追问 |

> **取舍**：放弃“纯 Prompt 驱动流程（让模型自己在回复里输出 `[NEXT_STEP]`）”，因为模型在长对话中极易漏跳、乱跳或误判答案，行为不可预测；改为状态机与判分代码强控，模型只负责教学交互。

### 示例配置：「先测后讲（pretest）」

```json
{
  "name": "pretest",
  "start": "pretest",
  "steps": {
    "pretest": {
      "ui_panel": "quiz_card",
      "context_policy": {"lesson_content": false, "rag": false, "history_turns": 6},
      "tools": ["ask_question", "grade_answer"],
      "next": [
        {"when": {"wrong_count": 1}, "to": "explain_weakness"},
        {"when": {"correct_count": 2}, "to": "done"}
      ]
    },
    "explain_weakness": {
      "ui_panel": "lesson_reader",
      "context_policy": {"lesson_content": true, "weak_tags": true, "history_turns": 6},
      "tools": ["explain"],
      "next": [{"when": {"after_tool": "explain"}, "to": "practice"}]
    },
    "practice": {
      "ui_panel": "quiz_card",
      "context_policy": {"lesson_content": false, "history_turns": 8},
      "tools": ["ask_question", "grade_answer"],
      "next": [{"when": {"correct_count": 2}, "to": "done"}]
    },
    "done": {
      "ui_panel": "summary_card",
      "context_policy": {"lesson_content": true, "rag": true, "history_turns": 10},
      "tools": ["search_material"],
      "next": []
    }
  }
}
```

---

## 2. 多种学习方式共存与“课中插话”恢复

系统将**对话流（Thread）**与**课程进度（LessonProgress）**解耦，并在会话里维护一个**轻量上下文栈**：
- **栈底（主进度）**：持久化在数据库的 `lesson_sessions` 表，保存当前课程 `step`、`correct_count`、`wrong_count`、`pending_question`、`asked`。
- **旁路支线（Side-Question）**：当学生在按课学习中途提出与当前课无关的问题时，路由器（规则 + 轻量分类器/工具 `answer_offtopic`）进入临时自由问答上下文，仅使用 `search_material` 检索材料作答，**完全不修改栈底的课程步骤、计数与待答题**。
- **回到课程**：学生说“继续上课”或直接回复选项（如“我选 B”）时，弹出旁路上下文，从 `lesson_sessions` 原样恢复挂起前的步骤与 `pending_question`。

> **取舍**：放弃“每次插话新建独立会话并要求用户手动切换 Tab”，因为割裂对话体验；采用“单对话流 + 旁路不改主进度”，前端只需在 UI 卡片上保留“当前待答题/继续课程”锚点。

### 示例对话与内部状态变迁（课中插话 → 回到课程）

| 轮次 | 学生输入 | 内部路由与工具 | 内部状态变化（`step` / `pending` / `side_mode`） |
|---|---|---|---|
| 1 | “开始学细胞结构” | 主流程 `course` → 调 `explain` → 跳 `practice` → 调 `ask_question(q1)` | `step: explain → practice`，`pending: cells-q1`，`side_mode: None` |
| 2 | “等等，光合作用和呼吸作用啥区别？” | 判定为题外问题 → 压入旁路 `free_qa`，调 `search_material` 检索整份材料作答 | **主进度冻结**：`step: practice`，`pending: cells-q1` 不变；`side_mode: free_qa` |
| 3 | “明白了，回到刚才那题，我选 B” | 命中回课/作答 → 弹出 `side_mode`，恢复 `practice` 调 `grade_answer("B")` | `side_mode: None`，`correct_count: 0 → 1`，`pending: None`（接着出 `q2`） |

---

## 3. 新增与自定义学习方式

- **扩展成本**：新增一种标准学习方式（如「只刷题不听讲」），只需新增一份 JSON 配置并入库，**无需改动引擎主循环代码**；若需全新交互形态，仅需在工具注册表与前端 `ui_panel` 映射表各注册一个组件。AI 推荐则基于学生历史正确率/薄弱标签，从已校验通过的模式模板或参数化配置中生成推荐方案。
- **防配坏机制（静态校验门禁）**：学生自定义或 AI 生成配置保存前，必须通过与题目二同源的静态校验器：
  1. Schema 与白名单校验（工具、条件、UI 面板均在注册表内，无重复工具，计数为正整数且该步含 `grade_answer`）；
  2. **图论校验**：从 `start` 正向 BFS 验证无不可达孤岛；从所有终点（`next=[]`）反向 BFS 验证不存在无法结束的死循环；
  3. **资源上限校验**：限制最大步骤数（如 ≤12）与单轮 `max_tool_rounds`，防止恶意配置刷爆模型额度。

> **取舍**：放弃“让用户写自定义脚本/表达式（如 Python/JS eval）”，安全与可验证性差；采用声明式 JSON + 静态图校验，兼顾灵活度与 100% 可终止保证。

---

## 4. 系统架构、并发与异步材料处理

### 系统架构图

![AI 学习伙伴后端技术架构](assets/architecture.png)

> **核心数据落盘分工**：对话记录、学习状态机、课程题目、错题本、知识画像与向量索引存于 **PostgreSQL 16 + pgvector**；原始 PDF 材料、解析结构 JSON 与文档图片存于 **对象存储 OSS / S3**；会话分布式锁、多端 Pub/Sub 同步、300 RPM 限流计数与异步任务队列存于 **Redis Cluster**。

### 关键并发与容量问题解答

1. **多端同时发消息/答题不出错**：
   - 前端每条请求带唯一 `client_msg_id`；`FastAPI App Cluster` 收到后先在 Redis 抢占 `lock:session:{sid}`（带看门狗续期，锁粒度仅限单会话，绝不阻塞其他用户）。
   - 拿到锁后：先查幂等表 → 读 PG 当前状态到内存副本 → 经 `LLM Gateway` 调模型与工具（此期间不占 DB 事务） → 成功后在 PG **单事务**原子提交“状态更新 + `student/assistant` 成对消息 + 幂等记录 + 错题本 `INSERT ... ON CONFLICT (student_id, question_id) DO UPDATE`”，并通过 Redis Pub/Sub 向双端推送同步事件。
   - 若 LLM 失败（3–10s 超时或 429），直接抛错返回，DB 零写入，客户端可用同一 `client_msg_id` 安全重试。
   - **取舍**：放弃“用数据库行锁 `SELECT FOR UPDATE` 包住 LLM 调用”，因为 2,000 人在线时 3–10 秒长事务会瞬间打满数据库连接池。

2. **多进程/多机部署时，哪些状态绝对不能放进程内存**：
   - 会话状态（`step`、`pending_question`、计数）、对话历史、幂等去重表、会话互斥锁、300 RPM 全局限流配额、异步任务进度——**全部外置至 PG / Redis**，FastAPI 节点完全无状态，可任意水平扩缩容。

3. **20–300 页材料拆课出题（1 分钟内开第一课 + 断点续跑 + 去重）**：
   - **1 分钟内开课（快慢隔离异步池）**：上传后同步只做文件直传 OSS + 计算 `SHA-256`（<2 秒）；`Async Worker Pool` 按快慢隔离——**Fast Worker** 优先提取目录大纲并走 `P1 首课大纲` 队列在 20–40 秒内产出第 1 课讲解与题目（状态切为 `READY_PARTIAL` 即可开课），**Heavy / AI Worker** 在后台走 `P2 后台预生` 逐章完成全量 OCR、切片入向量库与剩余课预生。
   - **防重复出题**：以 `(content_sha256, chunk_version)` 为全局唯一键建 `materials` 表；同一份材料（哪怕不同学生或重复点击上传）二次提交直接命中复用，不重复调模型。
   - **中途失败续跑**：拆课任务拆成 `material_jobs(material_id, chapter_idx, status)` 细粒度子任务，每完成一章原子标记 `DONE`；Worker 崩溃或限流失败后仅重试 `PENDING/FAILED` 章节，绝不推倒重来。
   - **300 RPM 限流应对**：高峰 2,000 在线按人均 30–60 秒发一句估算仍会冲击 300 RPM 上限；`LLM Gateway` 基于 Redis 令牌桶实施**三级优先级调度（P0 实时交互 > P1 首课大纲 > P2 后台预生）**，为 P0 预留保底配额并配合熔断重试与 SSE 流式转发，防止离线拆课拖垮在线对话。
   - **取舍**：放弃“上传后同步全本拆完再让用户进课”，300 页全本拆完可能需 5–10 分钟，无法满足 1 分钟开课目标。

---

## 5. 如何证明修改学习方式后行为依然稳定

构建“上线前分层门禁 + 上线后反馈闭环”的稳定性验证体系：

1. **静态校验 + Diff 增量回归测试**：每次修改先过图论与配置静态校验；再按变更 `diff` 定位受影响的步骤/工具模块，优先跑对应的确定性单测与 `ScriptedLLM` 对抗剧本（越权调工具、单轮多工具跳步、超时回滚等），验证代码硬边界 100% 稳定，合入主干前再跑全量回归。
2. **专用 Benchmark 与黄金数据集**：从线上系统日志提取真实 **Badcase**，搭配核心正例构建保留正反例的黄金数据集，并利用 LLM 对模糊表达、跨步插话等边界场景做适当扩增。发布前用真实模型跑 Benchmark，自动对比基线指标（工具调用合法率 ≥ 98%、流程收敛率 ≥ 95%、判分 100% 经 `grade_answer` 无幻觉），显著回退即阻断发布。
3. **关键样本人工抽检**：自动化单测与 LLM 评测难以完全覆盖讲解逻辑连贯性、语气自然度等主观教学体验；对改动涉及的核心路径与评测边界样本进行人工抽检复核后再放量。
4. **线上答案打分与反馈飞轮**：在对话卡片中提供即时点赞/点踩与打分反馈机制（配合灰度发布与异常监控），将线上低分样本与误判案例自动沉淀为新 Badcase 回流至黄金数据集，形成持续加固闭环。

> **取舍**：放弃“每次改动都全量重跑耗时真模型评测（迭代太慢）”或“只靠纯自动化评测不做人工抽检与线上回收”，采用增量单测 + 黄金集量化 + 人工抽检 + 线上打分闭环，兼顾发布效率与真实教学稳定性。
