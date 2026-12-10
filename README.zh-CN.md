# 迷雾国际象棋机器人（队名 Preface）

这是为 MIT 6.7980 课程 2026 年秋季天梯写的迷雾国际象棋（Fog-of-War chess）机器人，以及它的完整研究记录，
包括没有成功的方向。[English](README.md)

迷雾国际象棋里，棋手只能看到自己棋子能走到的格子；没有人提示"将军"；一方走完自己这步棋后王仍能被吃掉，就立刻输棋。
这个机器人维护一组"对手真实局面"的带权候选，在候选局面上搜索，再让几个小网络和一个国际象棋引擎提供建议。

## 它怎么下棋

1. **信念。** 最多 40000 个候选局面。每次观察后删掉与观察矛盾的候选，其余按对手可能走的着法展开。
2. **学出来的对手模型。** 一个小网络给出对手在某个局面下走每步棋的概率，用来给候选加权，取代了手写的猜测。
3. **搜索。** 在权重最大的候选上各做一次普通的 alpha-beta 搜索，叶子用在天梯对局上拟合的线性评估。
4. **迷雾下的选择。** 各候选上的值按风险厌恶方式汇总而不是取平均，并修正两点：对手看不到我这步棋时会怎么应，
   以及网络估计的丢王概率。
5. **顾问。** FogNet 网络提供先验：对手的子大概在哪、我的王此刻是否被攻击、强队通常怎么走。
   Stockfish 在信念的抽样局面上给意见，搜索的着法明显更差时可以被它否决。
6. **开局。** 执黑有固定阵型，对后和马各有一条保护规则，另有一张很小的备战表，
   用来对付一个每局走法完全重复的对手。

各部分的原理和对应代码见 `docs/METHOD.md`（英文）。

## 研究记录里有什么

从 2026-11-20 到 2026-12-08，机器人一共出了十六个版本。每个版本的依据、上线后的读数，
以及所有被关闭的方向，都在 `docs/RESEARCH_LOG.md`（英文）里。

几条主要结论：

- 单项收益最大的是最朴素的做法：用天梯自己的对局做逻辑回归，拟合出线性评估（对没有它的版本得 73%）。
- 对局由谁先赢第一个子决定，而子几乎都丢给走棋时没看见的攻击者；最后丢王只是结果。
- 自己打自己的本地对局一再高估棋力。一项改动要在专门"惩罚失误"的陪练上也成立才算数，最终以天梯为准。
- 大多数想法没有通过事先定下的标准：更大的网络、更多时间或更深的搜索、风险头和丢子头、评估的网络修正、
  不带搜索的自对弈强化学习、小规模的信息集求解、用真实局面训练的第二意见。数字都在研究记录里。

## 快速开始

需要 Python 3.12、支持 C++17 的编译器、约 2 GB 磁盘。代码在 macOS (arm64) 和 Linux（x86-64，即比赛机和训练机）上运行过。

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

python tools/fetch_deps.py all        # 课程起步包和 Stockfish 16，逐个校验 SHA-256
bash sprint/search/build.sh           # 编译 C++ 搜索库

# 自检：加载网络和搜索库后退出
python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json \
    --opponent-net models/v16/opp.bin --self-test

# 与课程的基线机器人下两局短棋，互换先后手
python -m sprint.arena.local \
    --a "python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json --opponent-net models/v16/opp.bin --variety 6 --seed {seed}" \
    --b "python starter/baseline.py" --pairs 1 --base 20 --increment 0.2 --out runs/arena/demo

# 测试（约六分钟）
PYTHONDONTWRITEBYTECODE=1 python -m pytest sprint/tests tools -q -p no:cacheprovider
```

课程起步包是课程方的材料，由脚本从课程网站下载，不随本仓库分发。如果下载地址失效，
可以用 `tools/fetch_deps.py starter --from-file starter.zip` 读取你手里已有的副本。

## 天梯提交包

```sh
tools/package_v16.sh dist/preface-v16.zip          # 加 --check 会在干净目录里构建并下两局
```

这会生成第 16 版的提交包。包里 120 个文件中有 115 个与实际上榜的包逐字节相同；另外 5 个 Python 文件在本仓库里
多了一段默认关闭的实验代码，以及一个未上榜候选版本用到的时间窗判断。数据、各模型的训练和打包步骤见 `docs/REPRODUCE.md`（英文）。

## 目录

| 路径 | 内容 |
|---|---|
| `sprint/engine/` | C++ 实现的规则和视野，与课程裁判程序逐局核对过 |
| `sprint/search/` | 信念、对手模型、评估、搜索；C 接口和 Python 封装 |
| `sprint/bot/` | 比赛协议和三种机器人：纯网络、纯搜索、实际上榜的混合版 |
| `sprint/data/`、`sprint/train/` | 回放下载、数据集构建、网络和评估的训练 |
| `sprint/arena/` | 本地成对对局、失误统计、读取我们的天梯对局 |
| `sprint/box/` | 打包器和租用训练机的辅助脚本 |
| `sprint/rl/` | 自对弈强化学习实验（已关闭） |
| `sprint/tests/` | 测试 |
| `models/` | 上榜版本的权重和备战表，以及一个没有上过榜的候选版本 |
| `tools/` | 下载起步包和 Stockfish；打包 |
| `analysis/` | 研究记录中各项数字背后的一次性脚本存档 |
| `docs/` | `METHOD.md`、`RESEARCH_LOG.md`、`REPRODUCE.md` |

Python 包名叫 `sprint`，因为它起初是一次四天的冲刺；为了与上榜的包保持一致，名字没有改。

## 局限

- 一切都是针对这一个天梯拟合的：它的规则、时限（180 秒加每步 2 秒）、硬件限制（2 核、4 GiB、无 GPU）
  以及 2026 年秋季各队的习惯。没有在别处验证过。
- 模型用课程公开接口上的对局记录拟合。这些记录不在本仓库里；下载脚本只在该接口可用时有效。
- 实时天梯上的对手一直在变：一个版本的战绩既反映它自己，也反映那一周的对手。

## 许可证与致谢

代码和模型文件采用 MIT 许可证（`LICENSE`）。使用但不包含的第三方内容见 `THIRD_PARTY.md`：
课程起步包、Stockfish (GPL-3.0)、python-chess (GPL-3.0)、PyTorch、NumPy。

感谢 MIT 6.7980 的教学团队提供这个游戏、天梯和公开的对局记录，也感谢其他队伍：模型正是在他们的对局上拟合的。

本项目的大部分代码、实验和文档是在作者的指导和审查下，由 AI 编程代理（Claude Code）完成的。
