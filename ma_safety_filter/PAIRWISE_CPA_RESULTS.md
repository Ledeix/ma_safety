# 部署端 pairwise-CPA 邻居选择实验

不修改训练或 checkpoint。候选集仍严格限制在训练时的 `comm_radius=0.5 m`
内，只把原来的“按当前距离取最近 7 个”改为“按未来 1 秒内的两两最小安全裕度取最低
7 个”：

\[
t^*_{ij}=\operatorname{clip}\left(
-\frac{\Delta p_{ij}^{\mathsf T}\Delta v_{ij}}
{\|\Delta v_{ij}\|^2+10^{-8}},0,1\text{ s}\right),
\qquad
g^{\mathrm{CPA}}_{ij}=\|\Delta p_{ij}+t^*_{ij}\Delta v_{ij}\|-2r.
\]

值越低，邻居越危险。选中之后送入旧策略的仍是原始 5 维特征
`[rel_pos(2), rel_vel(2), valid(1)]`，网络结构和权重不变。

## 每个规模的最佳 success

| n | 旧 nearest | ε | CPA 排序 | ε | 变化 |
|---:|---:|---:|---:|---:|---:|
| 8 | 77.50% | 0.4 | **78.75%** | 0.4 | +1.25 pp |
| 16 | 63.75% | 0.2/0.4 | **65.00%** | 0.4 | +1.25 pp |
| 32 | 48.12% | 0.4 | **50.31%** | 0.4 | +2.19 pp |
| 1024 | 61.75% | 0.8 | **66.93%** | 0.6 | +5.18 pp |

注意：n=1024 的最佳 ε 从 0.8 移到 0.6，不能把 +5.18 pp 解读为“同一安全水平下的
无条件提升”。CPA@0.6 的 safe 为 77.44%，旧最佳 nearest@0.8 的 safe 为 98.70%。

## n=1024：相同 ε 的公平对照

| ε | 排序 | safe | finish | success | intervention |
|---:|---|---:|---:|---:|---:|
| 0.6 | nearest | 82.94% | 68.52% | 59.80% | 31.87% |
| 0.6 | CPA | 77.44% | 76.60% | **66.93%** | 25.07% |
| 0.8 | nearest | **98.70%** | **62.24%** | **61.75%** | 35.11% |
| 0.8 | CPA | 98.24% | 61.13% | 60.32% | 36.23% |
| 0.9 | nearest | 99.58% | 25.13% | 25.00% | 61.20% |
| 0.9 | CPA | **99.67%** | 22.23% | 22.23% | 63.52% |

结论：CPA 排序在小规模上稳定提高最佳 success；在 n=1024、ε=0.6 时明显提高活性并减少
介入，但安全率下降。在接近 99% safe 的 ε=0.8 工作点，它没有超过原 nearest 排序。
建议下一步扫描 ε=0.65/0.70/0.75，寻找 66.93% success 与 98% safe 之间的折中点。

## 复现命令

小规模：

```bash
python -m ma_safety_filter.evaluate \
  --ppo-path runs/safety_ppo_a20_cap01_res_g2 --methods safety_ppo \
  -n 8 16 32 --area-size 4 --obs 8 --epi 10 --max-step 256 \
  --eps-engage 0.2 0.4 0.6 0.8 --eps-release auto \
  --neighbor-selection pairwise_cpa --neighbor-risk-horizon 1.0 \
  --device cpu --jax-platform cpu --jobs 3 \
  --out runs/results_pairwise_cpa_small.csv
```

1024 agents：

```bash
python -m ma_safety_filter.evaluate \
  --ppo-path runs/safety_ppo_a20_cap01_res_g2 --methods safety_ppo \
  -n 1024 --area-size 32 --obs 8 --epi 3 --max-step 2048 \
  --eps-engage 0.6 0.8 0.9 --eps-release auto \
  --neighbor-selection pairwise_cpa --neighbor-risk-horizon 1.0 \
  --device cuda --jax-platform gpu --jobs 3 \
  --out runs/results_pairwise_cpa_n1024.csv
```
