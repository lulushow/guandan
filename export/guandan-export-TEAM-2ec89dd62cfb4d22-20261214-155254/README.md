# 比赛对局导出说明

结构版本：**arena-match-export/1.0**　　生成时间：2026-12-14T15:52:54Z（UTC）

本包由赛事平台生成，包含队伍「chenlu」（`TEAM-2ec89dd62cfb4d22`）在赛事「不完全信息博弈 AI 对抗赛」
下选中的 22 场比赛、22 局对局，其中调试场次 22 场。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 导出元信息：赛事、队伍、选择范围、计数、每个文件的 sha256 |
| `matches.json` | 完整数据（推荐用它做二次开发）：`matches[] → games[] → steps[]` |
| `matches.csv` | 每场一行：轮次、对手、比分、胜负、头客数、总耗时、场次类型 |
| `games.csv` | 每局一行：seed、发牌顺序、我方名次与得分、步数、违规/超时 |
| `steps.csv` | 每一步一行：座位、动作、牌型、牌面、耗时、违规原因（未勾选时不存在） |

CSV 均为 UTF-8 带 BOM，Excel 双击可直接打开；`matches.json` 为 UTF-8 无 BOM。

## 正式比赛与调试场次

每场、每局都有 `kind` 字段：

| `kind` | 含义 |
| --- | --- |
| `MATCH` | 赛程里的正式对阵，计入赛果与排名 |
| `DEBUG` | 调试对局：本队两个端点 vs 平台内置基线 AI，**不计入赛果** |

调试场次的差异只有这几点，其余字段与正式局完全同构（牌面、seed、逐步流水都能直接用）：

- `stage = "DEBUG"`、`stageLabel = "调试"`、`round = 0`；
- 对手一侧的 `teams.WE`（或 `teams.SN`）为 `{"teamId": null, "name": "内置基线 AI"}`；
- `result.official = false`；`result.myOutcome` 仍按本局得分算出，方便统计调试胜率；
- `debugId` 是「调试记录」里的编号，可与平台上的调试记录一一对上。

要排除调试局做正式统计，按 `kind === "MATCH"` 或 `result.official === true` 过滤即可。

## 关键口径

- **座位与队伍**：`SN` 侧坐 S、N，`WE` 侧坐 W、E。系列赛后半程两队互换座位，
  因此每局都用 `game.mySide` / `game.mySeats` 判断哪两把椅子是本队，
  不要用整场的 `mySide` 推每一局。
- **复现一局**：`seed` + `initialHands` + `firstSeat` 即可还原发牌与起手；
  其中 `initialHands` 是四家起手牌（按座位给全量），不依赖随机数实现。
- **得分**：升级制。每局头客所在队为胜方，按搭档名次得 3 / 2 / 1 分，负方 0 分；
  判负局（连续 3 次传输失败、违规累计 5 次）对手直接 3 分。
  `scores[]` 里同队两行记的是**同一个「本队本局得分」**，求和无意义，取其一。
- **名次**：`ranks[]` 是四家出完的先后（1 = 头客）。中止局按剩余牌数升序补名次。
- **违规与超时**：`steps[].violation` / `violationReason` 是单步违规；
  `games.csv` 的 `myViolations` / `myTimeouts` 是本局累计。
- **耗时**：`latencyMs` 是平台调用选手 `/act` 的决策耗时，`transportMs` 是含网络往返的
  总耗时；`durationMs` 是整局时长（上限 900 秒）。
- **diagnostics**：只保留 HTTP 状态码 / 是否重试 / Content-Type 三个诊断码，
  不含双方原始报文与实例地址。
- **`endReason`**：`FINISHED` 一类是正常打完，`ABORTED_DEADLINE` 是撞单局时限，
  `FORFEIT_*` 是判负（原因见后缀）。

## 校验完整性

`manifest.json` 的 `files[]` 给出每个文件的字节数与 sha256：

```bash
python - <<'PY'
import hashlib, json, zipfile
z = zipfile.ZipFile("本文件.zip")
m = json.loads(z.read([n for n in z.namelist() if n.endswith("manifest.json")][0]))
root = [n for n in z.namelist() if n.endswith("manifest.json")][0].rsplit("/", 1)[0]
for item in m["files"]:
    data = z.read(f"{root}/{item['path']}")
    assert hashlib.sha256(data).hexdigest() == item["sha256"], item["path"]
print("ok", len(m["files"]), "files")
PY
```

## 注意

- 导出只包含**本队参与**的场次：正式对阵 +（勾选时）本队自己的调试对局，
  不含其他队伍的数据。
- 本包是选手侧视图：对手的手牌只在其出牌后按 `steps[].cards` 可见，
  `initialHands` 里的对手起手牌是平台发牌快照（赛后可查，赛后数据不涉及实时优势）。
