# 不完全信息协作博弈赛 — 双智能体参赛项目 V1.0

默认策略使用 DanLM V1 掼蛋预训练权重，在本机 CPU 上推理。头客产生前，以本队任一座位率先出完为目标。两名队友分别在独立进程中加载模型，各自只使用本座位可见的手牌和历史。

## 快速启动（比赛服务）

在项目目录使用 Python 3.12 安装推理依赖。

```bash
python -m pip install -r requirements.txt
```

在两个终端分别启动服务。

```bash
python server.py --port 8001 --instance A
python server.py --port 8002 --instance B
```

Windows 可双击 `start_agents.bat`（确保 python 已加入 PATH）；Linux 可运行 `bash start_agents.sh`。默认绑定 `0.0.0.0`。每个进程分别实现 `POST /act`、`POST /callback`，另提供自定义 `GET /health` 用于本机检查。

赛事报名填真实可达的公网 IP + 端口（示例：同一公网 IP 的 8001、8002）。不要填 localhost 或路径；开放对应防火墙/安全组端口，确认公网入站可达；按赛事要求无鉴权，建议仅允许赛事平台的来源地址（需赛事方确认），比赛后关闭公网入口。不要把两个端口代理到同一个实例。两进程都依据请求 seat 动态识别队友，无需固定座位。若采用反向代理，须确保分别转发到两个独立进程。

默认策略为 `--profile danlm`，每次内部预算 0.85 秒。权重在监听端口前加载，`GET /health` 的 `profile` 字段显示正在使用的策略。原启发式策略可用 `--profile balanced` 启动，本地贪心对照可用 `--profile greedy` 启动。两者只依赖 Python 标准库。`--budget` 接受 0.05 到 1.15 秒，需为平台的 2 秒端到端时限预留网络时间。

### 在本地新版和第 17～20 局策略间切换

默认 `--phase2 on` 启用两人残局求解、高炸保护、分批搜索和新的改选条件。用第 17～20 局的策略作对照时，两实例都设 `--phase2 off`，保留默认的 `--tail-belief on`。代码调用可设置 `agent.model.optimize_phase2 = False`。详见[第 17～20 局回归和换边验证](review/phase2_review.md)。

本轮新增 `--reserve-plan on`，只在 `phase2` 开启时检查保炸后的走牌路线。对照上一次本地 P0 版本时，两个实例使用 `--phase2 on --reserve-plan off`。代码调用可设置 `agent.model.optimize_reserve_plan = False`。日志中的 `reserve_plan` 标明开关状态。详见[保炸策略验证](review/reserve_review.md)。

独立开关 `--tail-belief on` 在 DEBUG、R1 和 R1P 加赛启用联合暗牌推断。仅关闭推断时使用 `--tail-belief off` 或 `agent.model.optimize_tail = False`。常驻推理线程、超时保护和异常日志保持开启。`/health` 格式不变，启动日志和 `GUANDAN_TRACE` 用 `phase2` 和 `tail_belief` 标识配置。同一副牌的两局换边应保持相同配置。

```powershell
python server.py --port 8001 --instance A --phase2 off
python server.py --port 8002 --instance B --phase2 off
```

每个服务进程复用一条推理线程。模型忙或到达等待上限时，服务返回安全动作并记录原因。迟到的计算结果不会用于下一次请求。可选策略发生异常时，会尝试用网络 Q 值重新排序并记录 `optional_error`，仍需通过最终合法性检查。

权重文件是 `models/DanLM_v1/dansformer_v1_best_eval.pt`，来自[官方固定版本](https://github.com/dashidhy/DanLM/tree/8358837769979f30548005cfce26bebc5f17fc61/ckpts/DanLM_v1)。跨平台推理器及编码器来自[社区移植 PR #7](https://github.com/dashidhy/DanLM/pull/7)，版本固定为 `7428777a8febc87ad6645c670bc12f63ba452a55`。许可证和署名保存在 `vendor/danlm/LICENSE` 和 `vendor/danlm/NOTICE`。上游许可证含非商业使用条款。

## 结构

| 文件 | 用途 |
| --- | --- |
| rules.py | 十种牌型，六档压制关系，模板枚举，逢人配替换、牌型顺序规范化、多重集合校验 |
| agent.py | 独立局面状态、记牌、隐藏牌风险估计、启发式团队决策、限时记忆化拆牌搜索 |
| danlm_policy.py | 将比赛动作转换成 DanLM 特征，计算合法候选的 Q 值并返回原始出牌声明 |
| danlm_history.py | 根据本座位的连续请求还原可观察的出牌、过牌和出完事件 |
| headrace.py | 检查队友能否稳走最后一张，验证两手内拿头客或队友头客后争第二的路线 |
| head_threat.py | 从已出牌和自己手牌计算下家立即出完一至三张余牌的风险 |
| opponent_model.py | 从完整公开流水学习对手在不同剩余牌数、桌面牌型和局面下的行为分布 |
| bomb_timing.py | 结合反炸风险、余牌和原始 Q 值，在抢头客阶段调整炸弹使用时机 |
| counter_model.py | 计算两名对手联合反炸能力，结合有合法反炸选择时的实际行为频率 |
| tail_belief.py | 按比赛阶段启用对手余五张的一手牌推断，分配实体牌和逢人配 |
| hold_belief.py | 用两名对手此前的公开出牌、过牌修正未知牌分配权重 |
| reserve_model.py | 按剩余张数修正持炸赔率，区分有无普通跟牌时的用炸意愿 |
| chain_risk.py | 计算夺权后首出遭普通牌、炸弹截断或对手直接走完的风险 |
| head_rollout.py | 对相同暗牌分别尝试两种选择，按本队是否取得头客比较 |
| pressure.py | 比较普通牌控权、同牌型反压、诱炸后回收与保炸的收益 |
| mc_search.py | 从 DanLM 评分中选出 3～5 个不同动作，结合成对推演和保炸复核选择出法 |
| mc_rollout.py | 在一批按公开流水加权的暗牌上模拟至队分确定，处理出完、跳位和接风 |
| bomb_belief.py | 按可组成的实体牌组合和公开出炸记录，给短手保炸的完整分配增加权重 |
| mc_team.py | 按模拟座位自己的手牌选择回应，跟踪前两圈的反压、续控和搭档接应 |
| rollout_opponent.py | 按合法选择、剩余张数、牌型和强度估计固定基线的跟牌概率和首出偏好 |
| initiative.py | 估计炸后连出机会，重新首出时检查两手、三手走完路线 |
| cooperation.py | 检查让牌、接风、掩护、喂牌及拦截对方接风的条件 |
| bomb_log.py | 记录保炸、出炸、拆掉最后一炸的原因及候选收益 |
| review/compare_control.py | 从第一手打到终局，同牌换边对比本版与上一版 P0 |
| review/p0_compare.py | 同一份代码在四个独立进程中进行原策略和新策略同牌换边对照 |
| review/arena.py | 通过 HTTPS 同步导出，按平台默认值提交一次调试，核实两局回放 |
| review/sparring/pairs.py | 核对同一调试编号下的初始牌、座位互换、逐步流水和比分，按副汇总 |
| review/control_audit.py | 逐局核对反炸能力和实际反炸预测的误差 |
| hand_plan.py | 无炸弹时记忆化搜索手牌拆分，计算最少手数及该手数下的最少单张数 |
| review/build_opponents.py | 从历史导出按比赛 ID 去重，生成固定基线的统计文件 |
| review/build_counter_choices.py | 从已完赛回放筛选对手确有反炸能力的选择，生成条件概率统计 |
| review/build_reserve.py | 核验调试回放，生成不含原始手牌的保炸统计 |
| review/audit_chain.py | 先用当时可见信息预测，再用赛后标签核查两个阶段 |
| review/compare_chain.py | 交换新旧策略座位，分析首个不同动作是否改变头客归属 |
| review/audit_pressure.py | 按首出、跟对手、跟搭档统计普通牌截断、反压和诱出炸弹后的实际结果 |
| review/compare_pressure.py | 同牌换边比较普通牌策略，单独重放第一处决策差异 |
| review/compare_mc.py | 只切换蒙特卡洛搜索，比较同牌换边后的头客、双下、积分与延迟 |
| review/compare_team.py | 双方均用蒙特卡洛搜索，单独比较对手模拟、反压续控和协作优化 |
| review/team_intervals.py | 按整副牌抽样，估计同牌换边差异的区间 |
| review/team_branches.py | 固定实战某一步之前的流水，比较两个出法对后续牌权和比分的影响 |
| review/replay_team.py | 按比赛顺序在相同的公开流水上比较新旧搜索的动作 |
| review/team_audit.py | 统计实战中有普通反压机会、反压后续控、让牌、接风和掩护的次数 |
| review/build_rollout_opponent.py | 从核验过的固定基线调试回放构建模拟对手统计 |
| review/evaluate_rollout_opponent.py | 逐局检验过牌、普通跟牌和出炸的预测误差 |
| review/team_hidden.py | 从我方当时能看到的信息生成暗牌，检验下家的实际回应 |
| review/live_bomb_audit.py | 对已导出的 DEBUG 逐手比较校准前后概率，可单选局号 |
| review/compare_bomb_calibration.py | 同牌换边，仅切换固定基线出炸校准 |
| review/audit_team_choices.py | 比较模拟首出牌型及跟牌主点的命中率 |
| review/replay_mc.py | 对同一段公开历史逐手比较两个版本，核对候选合法性 |
| review/mc_debug10_branches.py | 固定第 10 局前 32 步，比较各候选在不同模拟对手下的结果 |
| review/http_mc.py | 使用两个本地服务进程检验 HTTP 响应、回执和搜索耗时 |
| review/probe_draw.py | 把已采纳和未采纳的诱炸提案分别与原出法打到头客，检查是否真正引出炸弹 |
| endgame.py | 核验公开牌史、已出完座位的接风顺序和含逢人配的两人残局，搜索争第三的走法 |
| reserve_guard.py | 检查普通牌是否拆掉同花顺或五张以上炸弹，保留必要拦截和走完路线 |
| reserve_plan.py | 扣除保留炸弹实际占用的牌，比较余牌手数、散单、连续牌型和反压能力 |
| review/reserve_replay.py | 回放上一轮因保炸首次分歧的 66 个局面，核对余牌分解 |
| review/reserve_compare.py | 只切换保炸路线检查，用同一副牌交换双方座位对照 |
| review/phase2_replay.py | 对第 17～20 局每个我方决策重建实战前缀，比较新旧开关 |
| review/phase2_compare.py | 用四个独立进程做同牌换边，记录头客、队分、搜索采纳及首处分歧 |
| review/phase2_budget.py | 在实战曾触及搜索时限的局面人为增加模拟耗时，验证按完整批次收尾 |
| server.py | HTTP/1.1 接口、回调、保底响应、日志、参数解析 |
| simulate.py | 本地四座位仿真、换边、接风、终局积分、同队连续传输失败和累计违规统计 |
| tests/test_rules.py | 规则、边界、随机手牌生成、历史状态测试 |
| tests/http_smoke.py | 启动两个真实独立服务进程并测试接口 |
| local_test_report.json | 切换到 DanLM 之前的启发式策略百局结果 |
| local_test_log.txt | 百局原始运行日志 |
| http_smoke_report.json | 双进程 HTTP 测试结果 |

## 接口及决策

1. 每次 /act 使用当前 hand，按 round/stage/game_no/seat 隔离状态；seq 相同的重复请求复用响应。callback 仅快速回执与日志，不自行扣牌。
2. 当前圈三条全 pass 即首出，必须 play；否则识别最大合法牌，允许 pass。只使用实例自身可见信息。历史根据 seq、座位、观察快照及牌数守恒增量累计，无法确定的历史保留未知；占位 pass 不作为确切行为证据。其他玩家剩余牌数是已确认出牌推导的上界（finished 为零），不是直接获得的真实牌数。
3. 生成十种牌型候选，区分物理牌和替代牌；H2 不当王；顺子、三连对、钢板、同花顺按连牌位次升序。普通牌力中 2>A，连牌位置中 2 只能在 A 与 3 之间。同花顺比较最高位次和花色。同点同花面最多2张物理牌。
4. DanLM 将本座位可见的公开历史编码一次，结合手牌和合法动作的 134 维特征分批计算 Q 值。跟牌时也给过牌评分，通常选预算内已评分的最高分动作。能一手出完时直接出完。`balanced` 使用超几何风险估计、启发式评分和限时拆牌搜索。
   当四家均在场、公开流水完整，下家只剩一张且另外两家已经过牌时，我方再过就会把首出权还给下家。若有合法压牌，智能体会阻止这次过牌。对手与搭档均只剩一张且对手打出多张牌时，同样优先拦截。启用追踪时，`decision.override` 会记录改选。
   完整公开流水下，若下家对手只剩 1～3 张，按未知实体牌等可能分配计算对方下一手出完的概率，包括我方过牌后对方重新首出的情况。用该概率调整候选排序，每降低 0.1 的即时风险加 0.2 个 Q 值单位。这项估计只描述下一手，不等于整局头客率。日志以 `immediate_head_threat` 记录改选前后的风险。
   若下家从五张牌中自由领出三张或对子，另外两家都过了，策略保留 DanLM 对过牌与压牌的排序。它假设对手有三带二或五张炸弹时通常会直接走完。对手跟牌时可能受当前牌型限制，因此跟牌不应用该假设。
   保证我方率先出完的路线优先级最高。智能体可以把稳拿的牌权让给还剩一张的搭档；自己最多剩 12 张时，也会验证出一手后，余牌能否一手走完。它用所有未知牌对可能的反压取保守上界，考虑对手能否抢先走完。日志用 `proven_team_first` 记录这类改选，验证预算上限为 18 毫秒。
   两家不同队伍各剩一人时，从两副牌扣除所有公开出牌和本座手牌，核对出牌顺序、名次、张数及当前牌权。新版在每家最多 12 张、合计最多 22 张时搜索全部必要应对，支持红桃 2、已出完者持有牌权及接风。原选能保证第三就保留，否则只在找到必胜路线后改选，记为 `secure_third`。我方头客时争第三可多得 1 分，对方头客时则能少丢 1 分。搜索上限为 80 毫秒和 45000 个状态，同时服从请求总时限。流水不可靠或搜索到期时保留已有决策。`--phase2 off` 保留原来不含红桃 2、各至多 10 张、25 毫秒的判定。
   搭档已经拿到头客、三人仍在场且自己剩 2～12 张时，合并两名对手的未知牌，保守检查能否在两手内稳拿第二，避开搭档尚未完成接风的情形。改选记为 `secure_second`，最多分配 18 毫秒。
   头客产生前，若普通牌会拆散手中最强的同花顺或五张以上炸弹，先寻找同型、跟牌不减力、拆牌代价不增加且 Q 差不超过 0.08 的候选。手里还有 13 张及以上时，保炸改选不额外消耗 10 及以上的高牌，主牌最多提高两个点位。余牌更少时保护 Q 及以上的牌。三带二所带对子也参与比较。已由战术搜索改选的动作优先。

   先扣除候选实际用牌，再扣掉一组可用的最强炸弹。优先选择保留整炸后手数、散单均不增加的方案。手数相同时检查同一拆分中的顺子、同花顺、三连对和钢板数量，并核对能否在对方压牌后用更大的同型普通牌接回来。同强度跟牌只换花色或省下红桃 2、且原选余牌还需 4 手以上时，允许比较以后拆炸的路线。主牌更低且能省下高牌的首出，如原选余牌还需 3 手以上，也可比较允许拆炸的路线。保炸检查上限 8 毫秒，分解最多缓存 2400 个状态，超时保留原选。

   仅在特定长手跟牌局面允许过牌保留反炸手段。上家还剩 6～10 张、搭档余牌不多于上家、没有未定位的红桃 2，按公开余牌均匀分配估算的上家一手出完概率不超过 0.1%。原选有短收尾、同型反压或者两组可连续打出的组合时不主动改过。强制拦截、搭档协作和已证明的走完路线优先。`decision.reserve_guard.plan` 记录原选、保炸路线、可拆炸路线和放弃候选的原因。手数按连续拥有首出权计算，不能据此保证控权。
   上家刚出炸并剩一张时，若我方有合法反炸且公开牌史完整，按剩余实体牌均匀分配计算搭档可反炸的概率上界。上界不超过 5% 时排除过牌，日志记入 `decision.last_bomb`。该上界只适用于均匀分牌假设。估算超过 3 毫秒、流水不完整或缺少可用反炸时，仍沿用普通决策。
5. 首出保底为合法最小单张；跟牌保底为主动 pass。独立于策略执行最终响应校验。禁止靠官方降级试错。

## 对手统计与炸弹决策

每个实例只在自己的进程内累计已确认的对手动作。观察按首出、跟对手、跟队友分开，记录出牌前的剩余张数、桌面牌型与强度、持有牌权者的余牌以及头客是否已产生。估计的是实际过牌、普通跟牌或炸牌的概率，其中包含没有合法压牌时的过牌。模型用分层平滑缓解细分场景样本少的问题。

调试赛使用启动时载入的 `models/debug_opponents.json`，回放第 k 局只读编号早于 k 的历史。服务进程另保留至多 32 局未同步的调试行为统计，同局优先使用已导入的完整统计。实例换局后清空手牌、牌权和逐手记录。正式比赛只使用当局观察，体检不参与统计。服务重启会丢失未导入的临时统计。

**反炸概率 = 至少一名对手能反炸的概率 × 有人能反炸时实际反炸的条件概率。** 先扣除本座手牌和公开出牌，按各家余牌数无放回分配实体牌。新策略用同一组加权暗牌估计反炸能力、炸后续控和主搜索的结果。两家同时有能力时只计一次。调试局的保炸修正只合入一次。独立压力复核保留未做该修正的分布。

反炸日志中的 `uniform_capacity` 是均匀发牌下的参考值，能精确计数时用容斥法，否则用独立保留的 128 组均匀分配。`method=joint` 时，`capacity` 是带公开行为证据的加权比例，`willingness` 是两家回应合并后的条件概率，`counter_risk` 是两者乘积。有限样本中的零命中仍可能漏掉稀有反炸。关闭开关后沿用原策略的均匀先验和历史似然修正。

第二阶段只使用已结束的固定基线调试局里确有合法反炸选择的回应。按我方出炸后还剩 1～12 张、13 张及以上分组，各加一次反炸和一次过牌作平滑。只有调试局使用这份统计，正式赛及无样本时单座位自愿反炸使用 0.5 的中性先验。两名对手都能接时，按第一位放弃后第二位再选择的方式估计。新策略假设对手能反炸直接走完时一定会走，续控估计会排除这些无法拿回牌权的分配。参见[合并验证](review/p0_upgrade.md)和[原策略验证](review/p0_review.md)。

头客产生前，首出或跟对手时，仅当最高分炸牌与最佳其他动作的 Q 差不超过 0.10 才允许炸弹收益改选。分差较大且炸后余牌至多 14 张时，也计算最高分炸牌供复盘。反炸和连出搜索共用 90 毫秒局部预算。跟搭档、下家至多 3 张、历史不完整或生成评分被截断时跳过这项调整。仍优先处理直接走完、必须拦截和能确保我方头客的路线。

### 出牌权与连续走牌

从最近 40 步公开流水提取证据。对手面对我方单、对、三张或炸弹时过牌，会略微降低其持有对应压牌的权重。若后来亮出的牌已能解释当时的选择，便不重复扣权。对手让自己搭档持牌、普通跟牌时没用炸弹，都不能直接认定其没有炸弹。普通出牌也会降低需要拆同点牌组的分配权重。每种分配保留至少 0.2 的相对权重。先按均匀分配得到基础概率，再用抽样修正双方都不能、仅一方能、双方都能反炸这四种情形的相对概率。即使基础概率精确计数，历史修正仍为近似估计。

调试赛另用 `models/reserve.json` 比较对手实际持炸频率和均匀分配下的持炸频率。每局每名对手在 4～6、7～12、13～18、19～27 张各取首次观测。按 12 个基准样本做平滑，赔率修正倍数限定在 1/3 到 3。每次出牌只使用早于本局的调试数据，正式赛与无历史时使用中性先验。高牌集中在完整四张时，不把保留该组牌的过牌当作缺少高单张的证据。历史记录能证实对手有炸未用，不能直接证明其意图。

炸后至多剩 14 张时，搜索一到三手走法。同一组暗牌中先检查对手能否压原炸，再判断能否压住下一手。对手只有炸可跟、也能普通跟牌、只有普通跟牌时分别计算回应意愿，优先考虑可以直接出完的情况。按座位顺序计算第一个对手回应的类型。这里假定搭档让牌，复盘时把搭档接手单独归类。`continuation` 表示炸后能继续两次首出或首次首出即清空的估计。`uncontested_exit` 还要求余牌路线中间各手均未被压。找不到短路线时留空。实际夺回首出后会用新观察重算，避免重复计算对手已过牌的证据。

最高分炸牌满足比较条件且余牌可分两到三手，或仅剩一手且获得低风险夺权加分时，用 20 组带权抽取的暗牌成对推演。每组在相同发牌和随机数下尝试出炸和最佳其他动作，后续采用轻量规则策略，对手根据已学到的跟牌及反炸意愿回应，直到任一座位走完。至少 10 组不同分配且净头客差至少 3 次才给出方向性调分建议，幅度最多 0.07 个 Q 单位。另计被反炸后本队仍拿头客的收益，减轻过度保炸倾向，同向风险不重复扣分。推演仍受保炸和紧急防守限制，上限 175 毫秒，超时丢弃未完成的票数，保留已完成的基础评估。重新首出时还会比较分数相近的出法，必要时用同样方法检查改选会不会牺牲搭档的头客机会。所有计算服从单次决策总预算。

搭档仍在场时考虑让牌和拦截下家走完。搭档出完后先判断剩余对手能否压牌，再选择接风或直接压住走完。若搭档已经走完且仍在桌面占优，原有过牌选择会跳过蒙特卡洛改选，避免为对手重新打开跟牌机会。对方先拿头客时，还要争第二和第三，保留自己先走大组合、最后用小单张送搭档的路线。协作改选依据见 `decision.cooperation`。

### DanLM 与多候选蒙特卡洛搜索

本地默认在 DanLM 完整评分之后执行限时团队搜索。神经网络权重不变。`DanLMPolicy(optimize_team=False)` 使用上一版蒙特卡洛搜索，`DanLMPolicy(optimize_mc=False)` 关闭整个搜索层。分别见[团队搜索验证](review/team_review.md)和[早期搜索对照](review/mc_review.md)。

1. **选出候选。** 保留已有策略选中的合法动作作为对照。按 Q 分数、组合完整性和牌型差异选取其余动作。优先搜索残局、自己炸后拿回首出和任一对手仅剩一张的局面。通常比较 3～5 个动作，只有两个不同出法时比较两个，只有一个时直接保留。可直接走完、必须拦截、搭档协作和能够证明走完的路线优先。体检、历史缺失和评分中断时跳过。
2. **推断未知牌。** 对 128 组分配按历史出牌、过牌和留炸倾向加权。调试统计只用编号早于本局的记录。新策略在对手余 5 张时尝试用 96 组分配构造一手出完的牌，三带二、顺子和五张炸弹按 80、12、8 的权重在可行牌型间归一化。逢人配可补缺，王对可以带出。两家都剩五张时各先分配 48 次。无可行组合则回到随机分牌。该比例是抽样假设，实际能否出完还取决于牌权和目标牌型。
3. **模拟到队分确定。** 从加权分配中系统抽样，所有候选使用相同的 8、12、16、24 或 32 组暗牌和随机序列。桌上余牌越少，通常样本越多。后续各座位用自己的模拟手牌、公开牌面与剩余张数决策。模拟到一队两人完赛或已有三人走完。每个座位余 8 张及以下时完整枚举，牌多时限制同一牌型的花色组合以控制耗时。
4. **选择与复核。** 抢头客时优先比较本队先走概率，同时比较包揽前二、被对方包揽前二、双方预期队分和控权。已有头客时改为比较名次带来的分差。对同一组暗牌上发生胜负或积分变化的样本做配对比较。主搜索有至少 8 组样本、不同暗牌占比至少 62.5%、单侧符号检验尾概率不超过 0.05，且满足净分、风险和票差条件时，降低 Q 差惩罚。改选前重新抽样，用双方更倾向保炸的打法复核。配对指标用于筛选，模拟样本间可能相关，不能解读为真实胜率。

如果新排序和原搜索各选出一个不同的合格候选，将两者和原动作一起复核。原搜索候选通过复核时，新候选必须在主评估与复核中都不降低头客数、本队得分和净分，且主评估至少改善头客或净分。普通牌反压若原先因续控不足而被拒绝，抢头客阶段还须在复核中增加头客数。出炸同时损失当圈和第二圈控权时，保留原 Q 差惩罚。两种对手打法下的对比保存在 `decision.monte_carlo.confirmation.comparison`。

为避免每四组取一组时总取到同类暗牌，加入末五张或保炸分配后，先按公开局面种子打乱，再按两家最强炸弹排序。对任一反炸门槛，可反炸的分配在加权区间里连续，主搜索等距抽样时，命中次数与其加权期望相差不到一次。定向送牌重新加权和独立压力复核另行计算。`decision.five_card_samples` 记录本次决策中真正启用末五张构造的模型次数，缺省表示零。

炸后高风险首出会跨牌型搜索，不再只限于原先很小的 Q 差。新增的连续领炸选项必须留下可以一手走完的余牌。对手只剩一张时，优先评估对子、三张、三带二、顺子、钢板等多张组合，避免新改选送出可能被最后一张直接压住的单牌。保留原策略作为搜索超时或证据不足时的返回动作。

默认决策预算仍是 850 毫秒。桌面余牌至多 24 张、25～42 张、超过 42 张时，主搜索与复核共用的局部时限依次为 280、360、420 毫秒。旧版固定 225 毫秒。还要为后续决策预留 55 毫秒，可用时间不足 45 毫秒时跳过。首批 8 或 12 组覆盖整个加权分布，依据已耗时间和候选数决定是否加倍。只有所有候选跑完同一批才可提前收尾。中途超时或复核不完整均放弃改选。`decision.monte_carlo.adaptive` 记录实际时限、各批累计样本数、是否缩批和复核数量。

`server.py` 对推理等待另设上限，默认约 950 毫秒，且最迟在处理 POST 请求开始后 1.30 秒停止等待。迟到时跟牌返回过牌，首出返回最小合法单张。迟到任务完成前保持实例锁，避免并发修改牌局历史。公网往返、操作系统调度及平台排队仍会影响端到端时间。

日志 `decision.monte_carlo` 包含模式、样本量、候选、复核、耗时与是否最终采纳。`head` 为本队头客率，`sweep` 为本队包揽前二的概率，`swept` 为本队被双下的概率，`points` 和 `against` 为两队预期积分。`bomb_cut`、`plain_cut` 只归因于根动作后的直接回应，过牌不会记作遭压。复核中的 `outcomes` 按原选和备选顺序给出次数和累计队分。日志不记录抽样的暗牌。

### 模拟对手、普通牌反压与搭档协作

第 11～13 局使用的调试版启用[出炸概率校准](review/bomb_calibration_review.md)。主推演在原有 128 组加权分配之外，对持炸可能被低估的短手座位补充完整分配。先以最小成炸组合的实体牌数和可补足手牌的方式加权，再按公开证据修正。只有合法回应限于炸弹时才调整出炸意愿，普通牌和炸弹都能接时维持原概率。独立保炸复核仍用原始分配。正式阶段沿用通用先验。对照实验在运行前将 `agent.model.rollout_opponent.calibrate_bombs` 设为 `False` 即可关闭这两项校准。

本地开启[第 12～13 局复盘后的优化](review/support_review.md)。设置 `DanLMPolicy(optimize_support=False)` 可切回第 11～13 局的策略。网络权重和历史统计文件均未更新。

- 调试局中的对手若能用普通牌和炸弹跟牌，但普通牌必须消耗红桃 2 或拆掉天然同点炸弹，模拟时降低其普通跟牌意愿。同级同张数有天然炸弹可用时，优先保留两张红桃 2。用炸弹压普通牌时，平滑出牌方余 11～12 张时的概率。反炸和正式赛保持原有概率模型。
- 抢头客阶段新增 `cover` 和 `save_joker`。搭档临近走完时，自己手牌较多也可比较反炸掩护与过牌。唯一应对是用最高单王夺权时，在对手还较远且有暴露风险的情况下比较保王。原有 `relay` 接应场景保留原策略。桌面余牌超过 60 张且没有对手只剩一张时，炸后首出和普通牌反压最多比较 3 个候选、8 组暗牌。以上战术也适用于正式赛。
- 完整追踪中的 `decision.support` 记录模式、搭档余牌、比较结论、耗时和是否采纳。各候选的模拟结果见 `decision.monte_carlo.candidates`。复核未通过、模拟未完成或超出局部预算时保留原选。

固定基线的历史统计只在 DEBUG 阶段按局号向前读取。正式赛、缺少统计或数据校验失败时使用通用先验。模拟时每家只看自己的模拟手牌、当前桌面和公开张数。先检查能否直接走完，再根据合法菜单抽取过牌、普通跟牌或出炸。普通跟牌优先保留组合，短搭档可接应时考虑让牌和小牌引出。下家剩余牌数刚好等于桌面牌型张数时，保护已有的拦截选择。

`return_lead` 覆盖普通牌反压及夺回首出，`relay` 覆盖让牌和掩护。这些条件也可能和残局等原有模式重叠。`after_retake` 表示本次已经拿回首出。候选中的 `plain_retake` 表示本圈本队用普通牌压过对方、全圈未出炸且控权或先走。`continuation` 表示本队先拿回首出并在下一圈继续控权或先走，`plain_chain` 还要求第一圈为上述普通反压。三项分母均为全部模拟样本。若第一圈就走完，不再计续控。`control_gained`、`control_lost` 以相同暗牌下的原选为对照，记录夺回和丢失牌权的样本数。

### 反压后首出与搭档剩一张时的送牌

本地默认比较[反压后续控和送牌](review/continuation_review.md)。`DanLMPolicy(optimize_continuation=False)` 关闭普通反压后首出、搭档末张送牌和受阻后反压模块。`optimize_support=False` 同时关闭上一轮搭档掩护调整。

头客出现前，自己普通跟牌压住对手、其余三家过牌后，最多带着 26 张手牌进入首出比较。搭档要有 4 张以上，两家对手都要有 2 张以上。比较原选和至多 3 种其他出法，例如保留炸弹和高对后手的三带二、顺子。原选可以留下整手出完的余牌时跳过。主搜索、普通反压续控和搭档送牌共用最多 420 毫秒，保留 55 毫秒给后续逻辑。

搭档剩一张时，先看自己的天然单张，避免为了喂牌拆对、拆三张或动用红桃 2。参考搭档剩一张之后对单牌过牌的记录，缩小值得比较的范围。一个对手也只剩一张时，只比较能避免继续领危险单张的组合。完整追踪中 `decision.continuation` 的 `intent` 为 `retake`、`feed` 或 `deny`，分别表示续控、送牌或防止对手先走。候选统计按次数记录，需与对应的 `samples` 一起解读。

### 搭档末张分布、拦截概率和送牌失败后的反压

[末张搜索 V3](handoff.py) 默认在头客未产生、搭档只剩一张且历史完整时启用。它在[上一版](delivery.py)的余牌、过牌和直接清手证据上，区分搭档倒数第二张牌是主动领单还是被动跟单。7 个点数修正系数来自本地自对弈，见[拟合结果](review/fit_handoff.json)。推断按未见实体牌计数，再按点数分层构造对手手牌。对局中只用本座手牌和公开信息。

首出时比较单张和延后送牌的组合。中间家能否拦截与实际愿不愿拦截分别估算。搭档过牌且对手接管后，重算普通反压、保留原选和出炸的收益，检查回手后能否再控一圈，以及余牌能否分一两手走完。主推演与另一套打法复核共享剩余搜索预算，超时保留原选。`DanLMPolicy(optimize_handoff=False)` 回到 V2，`optimize_delivery=False` 同时关闭两版，保留前置的搭档协作逻辑。详见[本地验证](review/handoff_review.md)。

完整日志的 `decision.handoff.mode` 区分首出 `offer` 和受阻后反压 `recover`。`last_rank` 是修正后的搭档末张点数先验，`posterior` 还结合了两名对手的持牌证据。首出单张的 `candidates[].forecast` 记录加权概率，`reachable` 为搭档原本可接，`answered` 为中间家跟牌，`can_block` 为可接且能截，`blocked` 为实际拦截，`delivered` 为直接送达。满足 `reachable = blocked + delivered`，允许舍入误差。

候选最外层同名字段是模拟次数，分母为该轮 `samples`。反压看 `attempted_return`、`returned`、`ordinary_return` 和 `used_reserve`，依次为尝试、本人夺回、其中未用炸弹夺回和反压动用炸弹的次数。反压也可能发生在搭档原本接不到或第四家跟牌时，只有真正被中间家截断后夺回才计入 `reclaimed`。条件概率分母为零时记为空。改选和最终采纳分别看 `changed` 和 `applied`。旧日志 `decision.delivery` 仍可用 `analyze_game.py` 解读。

### 送牌被截后的团队头客评估

本地 V4 只修改搭档剩一张、我方领单后搭档过牌、对手接管又轮到我方的决策。首出仍用 V3。新增的 [recovery.py](recovery.py) 和其余运行时文件一起使用。`DanLMPolicy(optimize_recovery=False)` 单独切回 V3 的反压策略。关掉 `optimize_handoff` 时也会关闭这一层。

每个候选和原选在相同暗牌上推演至终局。跟牌或过牌的主要依据是本队头客得失。对手用 K 或更大单牌接管且剩 2、3 或 5 张时，按未见实体牌及历史样本修正其下一手清牌的概率。若反压后余牌能分两手，先比较两手的次序，再在不同对手打法下复核同一路线。新一轮真正拿到首出时会按更新后的公开信息重新决策。

查看 `decision.handoff.recovery_policy` 为 `paired_head` 的记录。候选中的 `head_gained` 和 `head_lost` 是相对原选多抢和丢掉头客的模拟次数。`control_head_gained`、`control_head_lost`、`control_no_head` 仅统计比原选多赢当圈的样本，分别表示本队多拿、丢掉或没有改变头客归属。三项之和等于 `control_gained`。完整说明及复现命令见[反压专项报告](review/recovery_review.md)。

### 普通牌连续压制与诱炸

抢头客时，若自己有 4～21 张牌，另外三家都超过 3 张，历史、候选和评分完整，才比较相近出法。搭档持牌权、已有紧急防守或其他策略改选时跳过。对普通牌首出和跟牌，先检查当前牌能否保住出牌权，再从余牌中找同牌型高牌。预留炸弹的牌不能同时当作普通后手。改成小组合必须有额外的头客收益。刚用炸弹拿回首出时禁止主动诱炸，新改选要同时通过直接遭炸和整圈遭炸检查。

主动诱炸只考虑打出后余 4～16 张、两家对手各至少 7 张且自己保留更大炸弹的局面。成对推演用同样的 20 组暗牌比较原选和备选。诱炸还额外模拟本队本圈不跟对手的炸弹，能直接清手时例外。若保炸分支丢失头客优势，或对手用炸后本队接回不足一半，保留原选。对手真的用炸后，以新的公开信息重新决策。超时丢弃整组推演。

完整决策日志的 `decision.pressure` 记录首出或跟牌、原选、提案、普通后手、留炸、截断风险、推演和采纳原因。`plain_cover` 和 `bomb_cover` 是截断且有对应后手的联合概率。`intent` 表示尝试，最终动作以 `decision.override` 和实际返回为准。`pressure`、`draw_bomb`、`reclaim_bomb` 分别表示普通牌压制、主动诱炸、对手出炸后改过牌为反炸。日志仅用于本地分析。

构造 `DanLMPolicy` 时设置 `optimize_pressure=False` 会一并停用多候选搜索并回到[此前的连续走牌策略](review/chain_review.md)。`optimize_chain=False` 恢复[上一阶段牌权策略](review/control_review.md)。`optimize_control=False` 恢复此前 P0。详见[普通牌与诱炸验证](review/pressure_review.md)。

追踪日志中的 `decision.bomb_timing` 包含候选牌、估计方法、反炸能力 `capacity`、条件意愿 `willingness`、反炸概率 `counter_risk`、是否额外保护留炸 `reserve_guard` 和 Q 调整量。能力为零时意愿无定义，风险记为零。改选原因 `hold_bomb`、`play_bomb`、`choose_bomb` 分别表示留炸、主动炸或调整炸弹。过牌后的假想风险不能计为对手未反炸的实际样本。

## 无炸弹时的组合搜索

实例只判断自己当前的手牌。确认没有普通炸弹、同花顺和四王炸后，按点数及红桃 2 的独立数量做拆牌。每步选定一个仍在手中的点数，遍历包含它的合法组合，缓存每种余牌的最优拆分。先最小化出完所需手数，再最小化单张数。只在 DanLM 候选 Q 差不超过 0.06、至少能少出一手、单张不增加且不额外花费高牌时考虑改选。只省一手且单张没减少时，Q 差必须在 0.01 内。手数不包含对手可能打断的回合。

原选过牌、跟搭档、任一对手至多 6 张或搭档至多 3 张时不改选。搜索限 1,600 个局面、6 毫秒，未算完不使用局部结果。日志 `decision.hand_plan` 记录完成状态、节点数、前后手数和散单数。在本地构造 DanLMPolicy 时可用 `two_stage=False` 和 `optimize_plan=False` 独立关闭两项改动。

## 使用平台调试和导出

[比赛平台](https://111.170.16.180) 的管理接口使用 HTTPS，保留证书校验并拒绝重定向。按提示输入本队账号和密码。脚本只在当前进程使用登录令牌。以下命令仅查询当日已用次数、上限与体检状态，并将本队全部比赛和逐手流水保存到 `export/`。导入时核对队伍、文件清单、大小与 SHA-256。

```powershell
python review/arena.py
```

正常导出或离线导入后，脚本自动重建本地普通对手统计、条件反炸统计、保炸统计和模拟对手统计。只纳入固定基线的完整正常调试局，跳过判负、降级或违规对局。导出工作站和 ECS 各自使用本机文件。后续发布时同步 `models/debug_opponents.json`、`models/counter_choices.json`、`models/reserve.json` 和 `models/rollout_opponent.json`，比赛空档依次重启实例。日常比赛期间两个进程各自继续更新内存中的普通行为统计，反炸能力标签只能赛后核实。

以下命令只处理本地文件。前四条重建统计，随后按时间顺序评估预测误差、比较策略并单独测试无炸弹规划。早期换边对照固定使用前 9 局统计，最新团队版的对照设置见[团队搜索验证](review/team_review.md)。

```powershell
python review/build_opponents.py
python review/build_counter_choices.py
python review/build_reserve.py
python review/build_rollout_opponent.py --exports export
python review/audit_chain.py export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947 --output review/local_chain_audit.json
python review/audit_pressure.py export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947 --output review/local_pressure_audit.json
python review/evaluate_counters.py export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-072947 --output review/local_counter_audit.json
$env:PYTHONHASHSEED = '0'
python review/compare_chain.py --seed 2461000 --pairs 512 --workers 4 --output review/local_chain.json
python review/compare_pressure.py --seed 2841000 --pairs 512 --workers 4 --output review/local_pressure.json
python review/probe_draw.py --input review/local_pressure.json --workers 4 --output review/local_draw_probe.json
python review/compare_p0.py --mode both --seed 9188000 --pairs 192 --workers 4 --output review/local_p0.json
python review/compare_p0.py --mode plan --no-bomb --seed 9500000 --pairs 128 --workers 4 --output review/local_plan.json
```

**下列命令会使用平台调试额度。** 脚本先核对额度、注册地址和两个实例的健康响应，再提交一次 POST。请求体为 `{}`，省略局数以采用平台默认的同牌换边两局。当前只做了模拟接口和本地导入验证，实际响应以平台为准。

```powershell
python review/arena.py --play-one
```

脚本核实同一 `debugId` 下恰有两个不同的已完赛 DEBUG 对局，逐座位对比初始 108 张牌，检查我方从南北换到东西或反向换边，并重建每一步和最终积分。含回退或违规的完整双局可以复盘，但整副跳过建模。历史单局不计入配对成绩。

提交前会写入本地回执 `review/.arena-pending.json`，只保存已用次数和调试编号。提交结果不明时不会自动重试。存在待核实回执时，即使重复指定 `--play-one` 也只同步。缺局或核验失败的压缩包内容保存在 `export/.unverified/`，不刷新模型。按下列方式只同步已有调试或查看本地双局汇总，替换尖括号及其中的内容。

```powershell
python review/arena.py --debug-id "<平台调试编号>"
python review/sparring/pairs.py "<导出目录>"
```

平台已下载的 ZIP 也可以用 `python review/arena.py --zip "文件路径"` 离线导入。汇总只统计调试局，每局队分只计一次。头客率只统计有真实出完记录的正常完赛局，另列违规、超时、降级与中止。体检请求使用独立记牌状态，复用同进程已加载的模型。

赛后先用 `review/replay_export.py` 逐手比较实战和当前策略。观察固定基线能直接走完时的选择，以及头客出现前面对我方出牌时主动过牌的比例。分析时按同一份公开流水比较不同动作，再按剩余张数抽样重新分配看不见的牌，检查结论是否依赖已知底牌。正式首轮以 100 局总分排名，换边评估时同时看头客率和每局队分。

## 复现本地测试

```bash
python -m unittest discover -s tests -v
python review/p0_compare.py --start 9460000 --deals 64 --workers 2 --output review/local_ablation.json
python review/audit_chain.py "<导出目录>" --joint --output review/local_joint_audit.json
python simulate.py --games 100 --budget 0.15 --seed 2026 --output new_report.json
```

双进程 HTTP 冒烟测试：Linux/macOS `PYTHONPATH=. python tests/http_smoke.py`；Windows PowerShell `$env:PYTHONPATH='.'; python tests/http_smoke.py`。模拟器内部的四个 Agent 对象分别拥有独立状态，但为了快速测试运行在一个 Python 进程；正式比赛服务必须按上述双进程方式运行。固定随机种子控制发牌，限时搜索和 Python 哈希顺序可能造成轻微结果变化。百局报告生成时设置了 `PYTHONHASHSEED=0`。

## 赛后日志与模型调优

对于勾选了逐步流水的 `arena-match-export/1.0` 导出，可用下列命令校验清单、初始发牌、出牌和名次，按每局的 `mySeats` 重算我方决策。将路径替换为实际导出目录；添加 `--game-id` 可只分析某一局，`--output` 可保存逐步选择与评分。

```powershell
python review/replay_export.py export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533
```

下面的头客率评估从每副牌的第一手开始，新旧策略在相同发牌上交换南北、东西座位。任一座位出完即记下头客所属队伍，然后开始下一局。每个种子保存两局结果、改选步数与原因，最终按牌副统计双胜、各胜一局、双负。对照组使用同一权重并关闭本次新增的抢头客逻辑。

```powershell
$env:PYTHONHASHSEED = '0'
python review/evaluate_head.py --seed 4103000 --pairs 128 --output review/head_local.json
```

评估拿到头客后的积分变化时，双方使用相同 DanLM 权重和抢头客策略，对照方关闭 `optimize_points`。脚本默认从头核对前 6 副，后续复用头客产生前的相同流水。传入与 `--pairs` 相等的 `--verify-openings` 可逐副从第一手重算。以下评估只在本地运行，详见[第 5～7 局复盘](review/batch_5_7_review.md)。

```powershell
$env:PYTHONHASHSEED = '0'
python review/compare_points.py --seed 6313000 --pairs 192 --output review/points_local_192.json
python review/compare_points.py --seed 6319000 --pairs 128 --output review/points_local_128.json
```

在 ECS 上先导出比赛时间段的日志。如果实例注册为 `guandan-A` 和 `guandan-B` 两个 systemd 服务，以下示例读取两个服务当天的 journal。若使用 `start_agents.sh`，直接读取 `logs/agent_a.log` 和 `logs/agent_b.log`。

```bash
umask 077
sudo journalctl -u guandan-A -u guandan-B --since today -o cat --no-pager > ~/guandan-match.log
python3 analyze_game.py ~/guandan-match.log --game-no 1 --stage R1
```

将 `R1` 换成平台显示的实际阶段。在命令末尾加 `--seq 37` 可展开第 37 手的实际出牌、保炸原因、候选收益和裁判回执。若同一局号对应多场比赛，可按输出中的 `--game-id` 进一步筛选。对现有本地回放，用下面的命令查看第 9 局第 61 步。离线重算沿用当时已发生的流水，不能据此改变已完赛的得分。

```powershell
python -X utf8 analyze_game.py review/chain_replay.json --replay --game-no 9 --seq 61
python -X utf8 analyze_game.py review/chain_replay.json --replay --game-no 9 --seq 79
python -X utf8 analyze_game.py review/chain_replay.json --replay --game-no 9 --seq 83
python -X utf8 analyze_game.py review/pressure_replay.json --replay --game-no 8 --seq 47
python -X utf8 analyze_game.py review/debug10_team.json --replay --game-no 10 --seq 33
python -X utf8 analyze_game.py review/debug13_after.json --replay --game-no 13 --seq 63
python -X utf8 analyze_game.py review/continuation_replay.json --replay --game-no 9 --seq 51
```

历史版本只保存动作类别、手牌张数、服务端用时和失败回执告警。当时未记录的手牌与模型分数无法从这些日志补算。旧告警可能缺少阶段或座位，需要用比赛时间与平台对局详情核对。平台终局状态和队伍得分以赛事平台为准。

本地新版在默认 INFO 级别记录简版 `GUANDAN_TRACE` 和回执，使用 WARNING 会隐藏简版记录。每次有炸可选时，`decision.bomb_decision` 记录结果、原因、最佳非炸动作和至多 8 种炸力的代表动作。`gain` 是相对最佳非炸动作的 Q 差，含 `adjustment` 时已计入调整。只有做过深入评估的候选才有反炸和连出字段。默认省略完整请求和原始前五名，但候选、预计下一手及返回动作都可能透露私牌，请限制日志访问范围。

看 `decision.head_trial` 可以核对成对推演中本队拿头客次数、被反炸后仍拿头客次数和实际计入的调整量。看 `decision.post_bomb` 可以核对拿回首出后的重算结果。风险中的 `bomb_capacity` 是对手有能力用炸压住该首出的概率，`bomb_cut` 和 `plain_cut` 分别表示第一个对手回应为炸弹和普通牌的估计概率，`survive` 是两名对手均未跟牌的估计概率。

完整观测追踪由 `GUANDAN_TRACE=1` 或服务参数 `--trace-decisions` 启用，默认关闭。部署时同步项目根目录中的全部运行时 Python 文件，包括 `reserve_model.py`、`chain_risk.py`、`head_rollout.py`、`pressure.py`、`mc_search.py`、`mc_rollout.py`、`mc_team.py`、`support_play.py`、`continuation.py`、`delivery.py`、`handoff.py`、`recovery.py`、`bomb_belief.py` 和 `rollout_opponent.py`，以及 `models/debug_opponents.json`、`models/counter_choices.json`、`models/reserve.json`、`models/rollout_opponent.json`，并保留对应的模型权重和 `vendor/danlm`。使用同版本的 `analyze_game.py` 解读日志。在**赛事空档**执行以下命令启用两个已部署的 systemd 服务的完整日志。

```bash
for unit in guandan-A guandan-B; do
    sudo mkdir -p "/etc/systemd/system/$unit.service.d"
    printf '[Service]\nEnvironment=GUANDAN_TRACE=1\n' | sudo tee "/etc/systemd/system/$unit.service.d/trace.conf" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl restart guandan-A guandan-B
sudo journalctl -u guandan-A -u guandan-B -f -o cat
```

日志中 `GUANDAN_TRACE` 后的每条 JSON 对应一次出牌请求或裁判回执。通过 `round`、`stage`、`game_no`、`seat`、`seq` 关联，平台给出 `X-Game-Id` 时也会保留它。完整追踪还保留本座位手牌、本圈动作和 `decision.top_candidates`。跟牌时可与 `decision.pass_q` 比较。Q 值用于比较同一局面的候选，不能直接换算成胜率。直接走完、重复请求等分支不会生成模型分数。

先排查裁判拒绝、本地回退和耗时，再调整策略。旧回执的 `TIMEOUT` 表示平台观测到超时，本地 `elapsed_ms` 只计服务端准备响应的时间。若多次出现 `decision.truncated=true`，可在离线环境中比较两个预算下的总积分、违规和延迟。此示例使用同一份模型和 50 副牌，每副换边再打一局，合计 100 局。

```bash
PYTHONHASHSEED=0 python simulate.py --games 100 --paired --seed 2026 \
  --profile danlm --budget 0.70 --opponent danlm --opponent-budget 0.85 \
  --output budget-comparison.json
```

## 已知限制

- 本地模拟器根据手册构造。线上成绩和判罚以平台导出结果为准，逐局通过 `mySeats` 识别己方座位。
- 候选生成保留有限花色变体。平台仅提供本圈快照，漏失的历史可能影响模型排序。本场固定打 2、无进贡，DanLM 在上游规则上的评测成绩不能直接用于本场。
- 混合自然 H2 与替代 H2 时按出现次序映射，H2 原样可声明 H2；该边界需官方调试验证。尚无官方裁判反馈可证明所有排列及野牌边界完全一致。
- 2 秒是网络端到端要求，内部搜索与 HTTP 等待分别限时。部署后以平台实际延迟与回执为准。正式提交前优先用平台体检、调试、全牌型边界及 100 局正式预算压力测试验证。
