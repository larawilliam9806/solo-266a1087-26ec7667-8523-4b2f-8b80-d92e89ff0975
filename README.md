# 每轮预算：读提示 / 生成 token 分配试跑页

一个本地 Flask + NumPy 试跑页，用来核对长提示入队后“每轮计算额度”如何分给
各会话的**读提示**与**续写生成**。模型是内置的固定权重自回归小模型，网页可先后
提交提示 token ID 与续写长度，最多同时跑三条会话，可调每轮预算并逐轮运行。

## 语义（实现即此契约）

- **提示分轮读**：每条会话提交时带一个“每轮读提示 token 上限”`read_chunk`，
  每轮最多读这么多（不会超过提示剩余长度）。提示没读完之前**绝不生成**。
- **读完后的下一轮起生成**：读完提示的那一轮只做读操作；从下一轮开始，每轮
  生成**恰好 1 个 token**，直到续写长度用完。
- **读提示与生成共用同一预算**：每轮的“必需工作量” = 各未完成会话
  `min(read_chunk, 提示剩余)` + 已读完提示的会话各 1 个生成 token。
- **整轮拒绝**：若必需工作量之和 > 每轮预算，则本轮**完全不执行**——没有会话
  前进，不产生任何输出，预算不消耗，进度与既有输出原样保留。下一轮计划会显示
  差多少；把预算调高后重跑即可。
- **所有未完成会话都要推进**：可执行的一轮里，每条未完成会话至少消费 1 个
  token（未读完的读提示，读完的生成 1 个）。
- **预算不结余**：每轮预算是硬上限，不是可累积的池；会话每轮只花必需的量，
  剩余额度直接丢弃。
- **最多三条未完成会话**：已完成的会话仍保留展示与核对，但不占用并发名额。
- **贪心一致**：会话的续写必须与同一模型、同一提示的**独立贪心解码**
  （`ToyLM.generate_greedy`，每条全新上下文、每步 argmax）逐 token 相同。页面的
  “核对全部续写” 按钮会逐会话比对。

## 目录

```
model.py       固定权重玩具 LM（NumPy 手写前向 + 贪心解码，种子固定）
scheduler.py   会话、每轮计划、预算分配、整轮拒绝、逐轮用量记录
app.py         Flask 路由（页面 + JSON API）
templates/     页面
static/        前端 JS/CSS
tools/trace_demo.py   命令行逐轮轨迹（README 中的数字即由它产生）
tests/test_all.py     unittest（模型、调度语义、HTTP API）
Dockerfile / docker-compose.yml
```

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器打开 http://127.0.0.1:5000
```

### 本地直接跑

```bash
python3 -m pip install -r requirements.txt   # flask, numpy
python3 app.py                                # http://127.0.0.1:5000
python3 -m unittest discover -v               # 18 个测试
```

## 使用

1. **提交会话**：填提示 token ID（0..61，逗号/空格分隔）、续写长度、每轮读提示
   上限。最多三条未完成会话。
2. **设置每轮预算**。
3. 看 **下一轮计划**：逐会话显示本轮要读多少、生成多少、合计，以及“可执行 /
   将被拒绝（还差多少）”。
4. **运行一轮** 或 **连续运行直到被拒**（每轮仍是独立的整轮语义，遇到第一个被拒
   的轮就停下，之前已执行的轮全部保留）。
5. 页面下方逐会话列出：每轮读提示 / 生成 / 合计用量、提示读取进度、续写结果、
   **首个输出的轮次**、本会话累计。
6. **核对全部续写**：与独立贪心解码逐 token 比对，完成的会话要求完全一致。

## 实测记录

以下输出均为本机实测（`python3 tools/trace_demo.py` 与运行中的 HTTP 服务）。

### A. 长短提示混合（预算 8，三会话）

| 会话 | 提示长度 | 每轮读上限 | 续写长度 |
|---|---|---|---|
| #1 | 8 | 2 | 4 |
| #2 | 1 | 1 | 4 |
| #3 | 3 | 1 | 4 |

逐轮（`r`=读提示 token 数，`g`=生成 token 数）：

```
round 1: #1 r2/g0, #2 r1/g0, #3 r1/g0
round 2: #1 r2/g0, #2 r0/g1, #3 r1/g0
round 3: #1 r2/g0, #2 r0/g1, #3 r1/g0
round 4: #1 r2/g0, #2 r0/g1, #3 r0/g1
round 5: #1 r0/g1, #2 r0/g1 (done), #3 r0/g1
round 6: #1 r0/g1, #2 r0/g0 (done), #3 r0/g1
round 7: #1 r0/g1, #2 r0/g0 (done), #3 r0/g1 (done)
round 8: #1 r0/g1 (done), #2 r0/g0 (done), #3 r0/g0 (done)
```

结果：#1 续写 `[32, 50, 56, 46]`，首个输出轮次 **5**；#2 `[36, 8, 47, 36]`，首个
输出轮次 **2**；#3 `[61, 55, 46, 55]`，首个输出轮次 **4**。三个会话在每轮里都
要么读提示、要么生成，从未有未完成会话被跳过。预算 8 全程够用；各轮实际需要
依次为 4、4、4、4、3、2、2、1。

### B. 预算不足 → 调高 → 继续（实测）

预算 8 跑 3 轮后，两条会话都读完提示（#1 已有 1 个输出），把预算降到 **1**：

```
REJECTED at round 4: needed 2 / budget 1 (shortfall 1) — nothing applied
```

第 4 轮被整轮拒绝：轮次仍停在 3，两条会话的读取进度与 #1 已有的输出原样保留。
把预算调到 **4** 再运行：

```
round 4: #1 r0/g1, #2 r0/g1
round 5: #1 r0/g1, #2 r0/g1
round 6: #1 r0/g1, #2 r0/g1
round 7: #1 r0/g1 (done), #2 r0/g1
round 8: #1 r0/g0 (done), #2 r0/g1 (done)
```

#1 `[30, 32, 50, 32, 3]`（首个输出轮次 3），#2 `[36, 56, 50, 14, 14]`（首个输出
轮次 4）。调高后从被拒的第 4 轮继续，没有丢进度。

HTTP 服务上同样的流程（三条会话、长提示 `[20..59]` 共 40 token、预算先 5 后被
拒、调高到 10 再连续运行）也实测通过；`/api/verify` 返回
`all_complete_match: true`，三条续写与独立贪心解码逐 token 一致。

### C. 长短提示 + 首轮预算不足 + 调高（同一组会话）

长提示 40 token（每轮读 4）、短提示 2 token（每轮读 2）、中提示 6 token（每轮读
3），三条都续写 5；预算先设 2：

```
budget 2: first round needs 4+2+3 = 9 ->
REJECTED at round 1: needed 9 / budget 2 (shortfall 7) — nothing applied
```

整轮拒绝，第 1 轮没有发生。把预算调到 9 再运行，逐轮：

```
round 1: #1 r4/g0, #2 r2/g0, #3 r3/g0
round 2: #1 r4/g0, #2 r0/g1, #3 r3/g0
round 3: #1 r4/g0, #2 r0/g1, #3 r0/g1
...
round 10: #1 r4/g0, ...
round 11: #1 r0/g1 (40 token 读完，开始生成)
...
round 15: #1 r0/g1 (done), #2 r0/g0 (done), #3 r0/g0 (done)
```

结果：#1 续写 `[50, 55, 3, 3, 3]`，首个输出轮次 **11**（40/4=10 轮读完，第 11 轮
起生成）；#2 `[56, 46, 59, 46, 53]`，首个输出轮次 **2**；#3 `[35, 28, 27, 5, 2]`，
首个输出轮次 **3**。三个会话的读取进度和首个输出轮次都严格由各自提示长度与读取
上限决定，调高预算后从被拒的状态继续，无进度丢失。

### 预算不足时的拒绝信息（HTTP 实测）

`{"plan": {"rejected": true, "needed": 6, "budget": 4, "shortfall": 2,
"reason": "预算不足：本轮需要 6 token，预算 4，尚缺 2；本轮未执行，进度与输出保留"}}`

轮次不前进、所有会话 `read_pos` 与 `generated` 保持不变。

## 实现说明

- **模型**：`model.py` 用固定种子（`SEED = 20261202`）生成权重：token 嵌入 +
  位置嵌入，一个因果多头注意力块（前置 LayerNorm、GELU 前馈），最后 LayerNorm +
  反嵌入得到 logits。全程 `float64` NumPy，`vocab=64`、`d_model=32`、上下文
  `MAX_CTX=96`。控制符 62/63（BOS/EOS）不参与生成。`greedy_next` 是全项目唯一的
  贪心定义（logits 上禁掉控制符后取 argmax），调度器与独立参考解码都调用它。
- **调度**：`scheduler.py` 的 `Engine` 保存会话；`plan_round()` 先算出每会话的必需
  工作量并判断能否整轮接受；`run_round()` 先规划再原子应用。被拒时直接返回，
  不改任何会话状态。每轮用量写入 `token_usage[sid][round] = {read, gen}`。
- **读与生成的分界**：读完后那一轮不生成，因此“首个输出轮次”总在读完后至少
  晚一轮；生成状态由 `prompt_done` 在轮开始时判定，天然避免同一轮边读完边生成。
- **API**：`POST /api/session`、`POST /api/budget`、`POST /api/round`、
  `POST /api/run-until-blocked`、`GET /api/state`、`GET /api/reference/<sid>`、
  `GET /api/verify`、`DELETE /api/session/<sid>`、`POST /api/reset`。所有校验错误
  返回 400 + `{"error": ...}`。
- **并发**：Flask 单进程 + 一把 `threading.Lock`，状态在内存里，重启即清空；
  这是本地试跑页，没做多用户持久化。

## 验证

- `python3 -m unittest tests.test_all -v`：**18 个测试全部通过**，覆盖
  - 模型权重确定性、贪心 = 禁控制符后的 argmax、逐步贪心一致性、上下文上限；
  - 提示分轮读、读完轮不生成、下一轮起每轮恰好 1 个生成；
  - 每轮所有未完成会话至少前进 1；
  - 读/生成共用预算、轮用量统计；
  - 预算不足整轮拒绝的原子性（轮次、进度、输出均不变）；
  - 部分进度后拒绝仍保留既有输出，调高预算后继续；
  - 会话续写与 `MODEL.generate_greedy` 逐 token 一致；
  - 三条未完成会话上限、非法 token / 长度 / 读取上限 / 预算的校验；
  - HTTP 全流程、拒绝→调高→继续、`/api/verify` 一致、错误为 JSON。
- 实机启动 Flask 后用 urllib 脚本按真实 HTTP 跑通上述流程，`/api/verify` 全一致。
- `python3 tools/trace_demo.py` 复现 README 中 A/B/C 三组逐轮轨迹。
- `docker-compose.yml` 用 PyYAML 解析通过；`Dockerfile` 以
  `python:3.11-slim` + `pip install -r requirements.txt` 为构建路径，并带
  `/api/state` 健康检查。

## 待完成 / 已知限制

1. **本机没有 Docker**：环境中不存在 `docker`/`docker compose` 命令，所以
   `docker compose up --build` 这一句**未能实机执行**。Compose 文件与 Dockerfile
   已写好并做过 YAML 解析，但镜像构建与容器内启动未经实测；建议在有 Docker 的
   机器上跑一次 `docker compose up --build` 确认。
2. **模型是玩具规模**：`d_model=32`、单层、`vocab=64`，权重随机固定未训练，
   续写更像“结构正确的任意文本”。用于核对预算分配语义和贪心一致性足够，但不
   代表真实 LLM 的吞吐/显存行为。
3. **单进程内存态**：服务重启会清空所有会话；没有 SQLite/多用户隔离。若要多
   人共用或带快照回放，需要把 `Engine` 状态落盘。
4. **“预算不足”只按必需工作量判定**：不会为了凑满预算做额外的投机生成；预算
   剩余部分不结转，这是刻意的硬上限语义，与题目“预算不足以推进全部会话时拒绝”
   一致。若想要“用剩余额度多生成”，需要另行定义优先级策略。
5. **前端未做自动化浏览器测试**：环境里没有浏览器/Playwright；JS 只做了
   `node --check` 语法检查与手工 API 驱动，页面交互建议实际点一遍。
6. **提示 token 输入范围**：仅接受 0..61（62/63 为控制符），提示按字面逐 token
   读取，不做分词器 UI。
