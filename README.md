# 复现包：SafetyPPO 安全滤波器 vs GCBF+（多智能体）

自包含的复现材料。`ma_safety_filter/` **单独不足以运行** —— 它 import `gcbfplus`（环境、
nominal 控制器、GCBF+ 基线）和 `safety_sb3`（`SafetyPPO1P` 学习器），两者都不在 PyPI 上，
所以一并打进来了。

## 目录

```
ma_safety_filter/            本项目（代码 + 测试 + README + RESULTS.md）
├── RESULTS.md               ← 全部实验结果与结论
├── requirements.txt         精确版本
└── pyproject.toml
gcbfplus/                    MIT-REALM/gcbfplus @ fb44990（未改动）
├── gcbfplus/                环境、GCBF+ 算法、CBF-QP 基线
└── pretrained/DoubleIntegrator/gcbf+/   GCBF+ 预训练权重（对比基线用，无需重训）
safety-stable-baselines/     SafeRoboticsLab @ c574ff3（未改动，v0.4.0 API）
└── safety_sb3/              SafetyPPO1P + Bellman backup
runs/                        14 次训练全部保留，每个目录含：
│                              model.zip（最终权重）· scenario.json（观测/动作契约，
│                              评估端据此重建滤波器）· train_args.json ·
│                              checkpoints/（每 2M 步）· tb/（TensorBoard）
├── safety_ppo_a20_cap01_res_g2/   ★ 最优模型（seed 0）
├── safety_ppo_a20_cap01_res_g2_seed1/  ★ seed 1  ← 种子方差，见 RESULTS.md §1
├── safety_ppo_a20_cap01_res_g2_seed2/  ★ seed 2  ←
├── safety_ppo_a20_cap01_res_g2_padrec/ padding receding_ego（负结果 §4.7）
├── safety_ppo_a20_cap01_res_g2_sense10/ 感知半径 1.0（负结果 §4.8）
├── safety_ppo_a20_cap02_res_g2_sense10/ 感知半径 1.0 + d_safe 0.2（§4.8）
├── safety_ppo_a40_cap01_res_g2/   残差 gain 2 @ area 4
├── safety_ppo_di8_a4_cap01_res/   残差 gain 1
├── safety_ppo_di8_a4_cap01_res_allnb/  全距离邻居（失败对照）
├── safety_ppo_di8_dense_cap01/    d_safe 0.1，无残差
├── safety_ppo_di8_dense_cap02/    d_safe 0.2
├── safety_ppo_di8_dense/          d_safe 0.5，area 2
├── safety_ppo_di8_aligned/        d_safe 0.5，area 4（GCBF+ 预算对齐版）
├── safety_ppo_di8/                首次探索运行（仅 4M 步）
├── *.csv                    全部评估结果
├── ckpt_eval/               aligned 版各 checkpoint 的对比
└── eval_*.log / train_*.log 完整 stdout（含被排除方法的失败原因）
```

**十四个模型与配置、结果文件的完整对应关系见
[`ma_safety_filter/RESULTS.md` 第 10 节](ma_safety_filter/RESULTS.md)**，
那里也给出了单变量对照链（哪两个目录相比隔离出哪个变量）。

任何一个模型都可以直接评估，把 `--ppo-path` 指向对应目录即可；
中间 checkpoint 用 `--ppo-path <目录>/checkpoints/safety_ppo_<N>_steps.zip`
（`scenario.json` 会自动从上级目录找到）。

两个第三方仓库均为原始未改动状态（`git status` 干净），为控制体积去掉了 `.git`、
`gcbfplus/media`（33 MB 演示 gif）、其它环境的预训练权重、`safety-stable-baselines/integrations`
（20 MB vendored rl_baselines3_zoo）和 `docs/assets`。要完整版就按上面的 commit 从上游 clone。

## 安装

```bash
cd ma_safety_repro_full
conda create -y -n masafety python=3.12 && conda activate masafety   # venv 也可以
pip install -r ma_safety_filter/requirements.txt
pip install --no-deps -e gcbfplus -e safety-stable-baselines -e ma_safety_filter
```

`--no-deps` 是刻意的：gcbfplus 没给 jax 设上界，让 pip 重新解析会把 jax 升坏。

**运行时不要把工作目录设在本仓库根目录（或任何含 `gcbfplus/` 子目录的目录）下**——
cwd 在 `sys.path` 最前面，会把已安装的 `gcbfplus` 遮蔽成空的 namespace package，
表现为 `default_gcbf_path()` 抛 `TypeError`。换个目录跑，`--ppo-path` 用绝对路径。

`--jax-platform gpu`（只有 n≥1024 的 CBF-QP 基线才划算）需要换成 `jax[cuda12]==0.4.38`；
PyTorch 无论如何都用 GPU。

## 验证安装

```bash
cd ma_safety_filter && JAX_PLATFORMS=cpu python -m pytest tests/ -q     # 21 项，约 38 秒
```

这 21 项测试钉住了让对比成立的全部契约：裕度 `g<0` 与 gcbfplus `collision_mask` 等价、
nominal 与 `env.u_ref` 逐位相同（**包括不被 `--sense-radius` 影响**）、观测维度与队伍
规模无关、单步预测器精确性、SB3 安全契约、残差施加公式、空槽 padding 只影响无效槽位。

## 直接复现结果（无需重训）

```bash
cd ma_safety_repro

# n=8/16/32，约 10 分钟
python -m ma_safety_filter.evaluate \
    --ppo-path runs/safety_ppo_a20_cap01_res_g2 \
    --methods nominal gcbf+ gcbf+_qp dec_share_cbf safety_ppo \
    -n 8 16 32 --area-size 4 --obs 8 --epi 10 --max-step 256 \
    --eps-engage 0.2 0.4 0.6 0.8 --eps-release auto \
    --device cpu --jax-platform cpu --jobs 12 --out out_small.csv

# n=1024，约 15 分钟（需要 jax[cuda12] 与约 20 GB 显存）
python -m ma_safety_filter.evaluate \
    --ppo-path runs/safety_ppo_a20_cap01_res_g2 \
    --methods nominal gcbf+ safety_ppo \
    -n 1024 --area-size 32 --obs 8 --epi 3 --max-step 2048 \
    --eps-engage 0.6 0.8 0.9 --eps-release auto \
    --device cuda --jax-platform gpu --jobs 5 --out out_n1024.csv
```

GCBF+ 的预训练权重路径会从已安装的 `gcbfplus` 包自动解析，不需要手动指定
（可用 `GCBFPLUS_PRETRAINED` 或 `--gcbf-path` 覆盖）。

预期结果（n=1024，ε=0.8，**seed 0**）：safe 98.70% / finish 62.24% / success 61.75%，
对照 GCBF+ 的 99.93% / 62.27% / 62.21%。

**注意这是单种子。** 补了 seed 1/2 后，同一工作点的 safe 为 98.70 / 96.06 / 69.14%
（极差 29.6 点），success 为 61.75 / 57.85 / 59.08%（极差 3.9 点）——即 n=1024 的
**安全率不可跨种子复现**，success 可以。要复现整体结论请跑 `--seed 0 1 2` 三次
（`runs/safety_ppo_a20_cap01_res_g2_seed{1,2}/` 已附带）。完整数字与讨论见
`ma_safety_filter/RESULTS.md` §1、§4.6、§7.1。

## 硬件需求（实测）

训练是 **CPU 受限**的（JAX 模拟器），PyTorch 只跑 PPO 更新，显存占用很小。
以下为本机实测值：

| 任务 | 显存 | 内存 | 备注 |
| --- | --- | --- | --- |
| 训练（16.384M 步） | **~0.4 GB** | 少量 | CPU 受限；8 核 12.5k fps、16 核 9.6k fps、256 核 6.6k fps |
| 评估 n=8/16/32 | 0（`--device cpu`） | 少量 | 按核数调 `--jobs` |
| 评估 n=1024，`safety_ppo` | **0.6 GB** | 少量 | `--jax-platform gpu` |
| 评估 n=1024，`gcbf+` 基线 | **17 GB** | — | 放不下就用 `--jax-platform cpu`，改吃 **12.4 GB 内存** |
| 评估 n=1024，`gcbf+_qp` | — | — | 不可行（需对 GNN 做 1024 次反传） |
| 评估 n=1024，`dec_share_cbf` | ~35 GB | — | OOM |

**核数越多不一定越快**：XLA 的 CPU 线程池按可见核数分配，256 核上过度订阅反而比 8 核慢
（6.6k vs 12.5k fps）。少核机器跑这个负载没有劣势。

**8 GB 显卡完全够用**，唯一放不下的是 n=1024 的 `gcbf+` 基线（17 GB）——那一项改用
`--jax-platform cpu`（需 ~16 GB 以上内存），或直接引用 RESULTS.md 里已有的数字。

## 从头重训（约 50 分钟，单卡 RTX 3090）

```bash
python -m ma_safety_filter.train \
    --env DoubleIntegrator -n 8 --n-ego 4 --n-worlds 32 \
    --area-size 2.0 --obs 8 --n-rays 32 --max-step 256 \
    --k-neighbors 7 --k-lidar 8 --margin-cap 0.1 \
    --residual-action --residual-gain 2.0 \
    --steps 16384000 --lr 3e-4 --n-steps 64 --batch-size 1024 --n-epochs 10 \
    --gamma 0.99 --gae-lambda 0.95 --net-arch 256 256 --background nominal \
    --device cuda --jax-platform cpu \
    --eval-freq 2000000 --eval-agents 16 --eval-area-size 4.0 --eval-obs 8 \
    --eval-epi 3 --eval-max-step 256 --save-freq 2000000 --seed 0 \
    --logdir runs/retrain
```

## 许可

`gcbfplus` 与 `safety-stable-baselines` 分别属于 MIT-REALM 和 Princeton Safe Robotics Lab，
各自 LICENSE 随包附带。本项目代码在 `ma_safety_filter/` 下。
