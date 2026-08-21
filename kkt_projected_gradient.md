# KKT 投影梯度安全干预 — 原理、实现地图、Deploy 迁移规划

写于 2026-08-19。仿真侧已实现并验证；deploy（C++ 机器人栈）仍是 line search。本文档三件事：
(1) 讲清楚这个方法是什么；(2) 把每一块代码在哪里全部梳理成表，方便后续开发定位；
(3) 迁移到 deploy 栈的批判性规划。原理出处：`Meeting/8th_meeting/rcbf_gradient_method(1).md`。

除特殊说明，代码路径均相对 repo 根 `/home/ray/Disk_ext/Go2/Project/unitree_rl_mjlab`。

---

## 0. 状态速览

| 层 | 求解器 | 状态 |
|---|---|---|
| 仿真训练/评测（Python, `BatchedQcbfFilter`） | **projected_gradient**（按 bundle/preset 选择） | 已实现，`tests/check_projected_gradient.py` 全绿（2026-08-19 CPU 实测 6.1 s 通过） |
| sym 系（sym_game / sym_game_cpo / sym_game_lagrangian） | projected_gradient（preset 显式默认） | 已随 9224b4c 提交，但引擎依赖未提交的父文件（见 §0.1） |
| A-axis 官方 pool / panel 评测 | projected_gradient（走 `_pg` bundle） | F 系全部 cell 在 PG 下测得 |
| **Deploy C++（`safety_filter.h`，单机 + go2_go2 双机）** | **line_search** | 未动；`_pg` yaml 的四个 key 被 C++ 静默忽略 |

### 0.1 ⚠ 核心实现尚未 commit

`git status`（2026-08-19，HEAD = 9224b4c）：

```
 M src/tasks/game/mdp/filtered_action.py      <- PG 求解器本体（+188/-4，未提交）
 M src/tasks/game/mdp/game_qcbf_action.py     <- yaml/cfg 解析（未提交）
 M src/tasks/safety_field/rl/exit_driver.py   <- make_inmemory_shield 穿参（未提交）
?? tests/check_projected_gradient.py          <- 验证脚本（untracked）
```

- 本文所有 `filtered_action.py:NNN` 行号指向的是工作区 blob `361d5a1`（`git hash-object` 值），不是任何 commit。**先 commit 再继续开发**，否则行号锚点会漂、untracked 的测试脚本可能随工作区丢失。
- 已提交的 sym 系（9224b4c）通过 `exit_driver.py:53` `from src.tasks.game.mdp.filtered_action import ...` 引用**父包**的引擎——即已提交的代码依赖未提交的文件才能跑 PG。各 fork 目录里的 `filtered_action.py` 字节副本只服务 parity 测试和 fork 内 import，shield 引擎永远来自父包。
- 原理文档 `rcbf_gradient_method(1).md` 在 repo 外（`Meeting/8th_meeting/`，文件名带 `(1)` 是浏览器下载重名），而 `filtered_action.py:180,692` 的注释直接引用它。建议 vendor 一份进 `docs/`。

---

## 1. 原理（`Meeting/8th_meeting/rcbf_gradient_method(1).md`，105 行）

### 1.1 问题

给定任务动作 $u^{\text{task}}$，求满足 robust Q-CBF 约束的最近动作：

$$u^*(x) = \arg\min_{u \in \mathcal{U}} \| u^{\text{task}} - u \|^2 \quad \text{s.t.} \quad \min_{d \in \mathcal{D}} \mathcal{Q}(x, u, d) \geq \beta(V(x))$$

运行时取线性 barrier $\beta(r)=\kappa r$，并用三张网做 plug-in 近似（spec 第 13–31 行）：

- critic $\mathcal{Q}_\omega(x,u,d)$（Isaacs 方程 Bellman 残差训练）
- disturbance actor $\pi^d_\psi(x,u)$——**以 u 为条件**的对手最优响应
- ctrl actor $\pi^u_\theta(x)$——安全 fallback

$$\hat{\mathcal{Q}}(x,u) \triangleq \mathcal{Q}_\omega(x, u, \pi^d_\psi(x,u)), \qquad \hat V(x) = \hat{\mathcal{Q}}(x, \pi^u_\theta(x))$$

$$u^*(x) = \arg\min_{u} \| u^{\text{task}} - u \|^2 \quad \text{s.t.} \quad \hat{\mathcal{Q}}(x, u) \geq \kappa \hat V(x)$$

### 1.2 KKT：为什么修正方向是梯度方向

Lagrangian 驻点条件（spec 第 37–43 行）：

$$\nabla_u \mathcal{L} = 2(u - u^{\text{task}}) - \lambda \nabla_u \hat{\mathcal{Q}}(x,u) = 0 \implies u^* = u^{\text{task}} + \tfrac{\lambda}{2} \nabla_u \hat{\mathcal{Q}}(x, u^*)$$

即最优滤波动作 = 任务动作 + 沿 $\nabla_u \hat{\mathcal{Q}}$ 的修正；$\lambda \ge 0$ 由互补松弛定
（约束不激活则 $\lambda=0$，$u^*=u^{\text{task}}$）。而旧 line search 把搜索限制在
$[u^{\text{task}}, \pi^u_\theta(x)]$ 这条 1-D 线段上，方向与梯度无关——除非碰巧对齐（generic
情况下不对齐），它走得比必要更远、在线段够不到安全集时 α 饱和到 1。Spec 的保证
（第 95–105 行）：$\| u^*_{\text{grad}} - u^{\text{task}} \| \leq \| u^*_{\text{1D}} - u^{\text{task}} \|$，generic 情况下严格。

### 1.3 全导数：对手响应项不能 detach

$$\nabla_u \hat{\mathcal{Q}}(x,u) = \frac{\partial \mathcal{Q}_\omega}{\partial u} + \frac{\partial \mathcal{Q}_\omega}{\partial d}\frac{\partial \pi^d_\psi}{\partial u}$$

第二项是"改 u 会改对手最优响应，从而改 Q"的链式项。实现上对复合函数
`robust_q` 整体做 autograd 即两项全有——**不要 detach d，不要手推链式法则**。
`tests/check_projected_gradient.py:94-108` 专门断言全导数与 d-detach 偏导数有可测差
（实测 median relative gap 0.176）。

### 1.4 算法（两阶段）

1. $\hat V \leftarrow \hat{\mathcal{Q}}(x, \pi^u_\theta(x))$，阈值 $\tau \leftarrow \kappa \hat V$；
2. 若 $\hat{\mathcal{Q}}(x, u^{\text{task}}) \ge \tau$：直接返回 $u^{\text{task}}$；
3. **归一化梯度上升**找可行点：$u \leftarrow \mathrm{Proj}_{\mathcal U}\!\big(u + \eta\, g/\|g\|\big)$，最多 $N$ 步，一到 $\hat{\mathcal Q}\ge\tau$ 即停（η 是动作空间里的步长，不是学习率）；
4. **二分回退**：在弦 $[u^{\text{task}}, u^{\text{feas}}]$ 上二分 $M$ 次，返回可行侧端点——这一步找回 argmin 里的"最近"。

### 1.5 Spec 没写、实现必须自己定的（实现的处理见 §2）

- η/N/M/κ 全部没给数值；上游 reference 的 0.05/10 在本项目不可用（§2.3）。
- 上升 N 步仍不可行时怎么办——spec 没有 fallback 分支。
- $\mathcal U$ 与投影算子没定义（实现定为 $[-1,1]^{12}$，有依据，§2.2）。
- $\hat V < 0$ 时 $\kappa \hat V$ 的语义（class-$\mathcal K$ 只对 $r\ge0$ 定义）——实现里这类行走 `fallback` mask，PG 根本不碰（§2.5）。
- "Proposition 2 in the paper" 引用的论文未具名（血统：`safe_adaptation_dev` → Duy 的 robot-safety-sandbox → 本 repo vendored copy）。

---

## 2. 仿真侧实现（`src/tasks/game/mdp/filtered_action.py`，1029 行，blob `361d5a1`）

### 2.1 接线：一个 dispatch，其余全不动

RUN 态的三个 mask（`:556-560`）：

```python
task_pass = run_mask & (q_task >= thr)            # 不干预
fallback  = run_mask & ~task_pass & (V < thr)     # 连 fallback 都不达标 -> u_safe @ alpha 1
need_ls   = run_mask & ~task_pass & ~fallback     # 需要求解的行 <- 唯一被换的部分
```

dispatch（`:567-574`，注释原话 "The ONE swapped step"）：

```python
if p.intervention == INTERVENTION_PROJECTED_GRADIENT:
  u_ls, alpha_ls = self._projected_gradient(obs, u_task, u_safe, thr, need_ls)
else:
  u_ls, alpha_ls = self._line_search(obs, u_task, u_safe, q_task, V, thr, need_ls)
```

两个求解器返回同一 `(u, alpha)` 合同，上下游 cascade（`:585-596`）零改动。
遥测：base decision code 按求解器取 `DECISION_QP = 5`（`:70`，"the C++ never emits it"）或
`DECISION_LINE_SEARCH = 2`（`:598-603`）。

### 2.2 `_projected_gradient`（`:677-785`）关键实现点

| 点 | 实现 | 锚点 |
|---|---|---|
| inference-mode 逃逸 | `eval_fall_forensics` 的 rollout 在 `torch.inference_mode()` 里，inference tensor 禁止 autograd，`enable_grad` 救不了；必须 `with torch.inference_mode(False):` + clone 输入拿到可微 leaf | `:720-731` |
| 全导数 | 每步 `u_g = u.detach().requires_grad_(True)`，对 `nets.robust_q(obs, u_g)` 整体求导（dstb 以 u 为条件，链式项自动包含）；一个 forward 同时服务可行性测试和梯度 | `:740-749` |
| 归一化步 + stall 保护 | `step = pg_step * grad / gnorm.clamp_min(1e-8)`；`gnorm < 1e-8` 的行冻结（梯度消失则上升帮不了，落到 u_safe 默认值） | `:750-754` |
| 投影盒 $[-1,1]^{12}$ | ctrl actor 用 `(-ones, +ones)` 建、`task_increment` clamp 同区间——**已验证不是继承来的**。线段搜索不需要盒（凸组合不出盒），梯度步会出，所以这个 clamp 是承重的；盒错了会被 `apply_increment` 静默再 clip，执行的动作 ≠ 证书打分的动作 | `:700-706, :755-757` |
| 逐 env 提前停 + 末迭代补测 | 一到 `q >= thr` 记录首个可行点；循环先测后步进，最后一个迭代还没测过，循环外补一次 | `:743-748, :759-763` |
| 回退用二分而非 secant | Q̂ 是 sin-MLP，沿弦不单调，secant 没有可靠 bracket；二分永远返回**可行侧**（secant 停在 ±cbf_tol 内可偏不安全侧） | `:765-778` |
| 不收敛出口 | N 步后仍不可行的行返回 `u_safe` @ alpha 1（与 secant 用尽预算的行为一致），**计入 `pg_infeasible`**——非零意味着 η/N 失调，必须可见而不是静默降级 | `:707-716, :783-784` |
| 出口 detach | `return u_res.detach(), alpha.detach()`；计数器在 inference_mode(False) 块外更新 | `:780-785` |

### 2.3 关键调参：travel budget（`:192-209` 注释，实测依据）

**唯一要紧的数是 η·N（上升能离开 u_task 的最大距离）**。在 safety/v5、256 个 case
（16 个被干预行；line search 位移 median 2.54 / max 4.22；动作盒直径 $2\sqrt{12}=6.93$）上实测：

| budget = η·N | 解出率 | 位移 median（相对 LS） |
|---|---|---|
| 0.5（= 上游 reference 的 0.05×10） | 1/16 | 3.14（**1.24×，更差**） |
| 2.0 | 12/16 | 1.13（0.44×） |
| ≥ 4.0 | 16/16 | 1.13（0.44×，4~10 饱和） |

默认取 **η=0.2, N=25（budget 5.0）, M=12**：与 η=0.1/N=50 答案相同但梯度求值减半；
过冲交给回退，二分只花 forward。上游 vendored reference 的 lr=0.05/n_iter=10
（`src/tasks/safety_GP/filters/intervention.py:273`）budget 0.5，在这里**不可用**。
⚠ 这组实测只存在于代码注释里，没有脚本/产物/种子可复现；deploy 重调 η/N 时需要重做实验。

### 2.4 α 的语义变了

`_compute_alpha`（`:832-840`）= u_filt 向 $[u_{\text{task}}, u_{\text{safe}}]$ 线段的投影系数。
LS 的解在段上，α 精确；**PG 的解在段外**（这正是方法的意义），α 只是 clamp 过的投影系数，
保留作遥测刻度但跨机制不可比。两个后果：

- harness 的 `intervention_rate = alpha > 0.05`（`harness.py:387-394`）：PG 系统性缩小同等干预的 α，换求解器前后的 pool 表 intervention rate **不可直接对比**。
- Lagrangian 系通过 `filter_alpha` property（`:925-935`，注释 "Lagrangian reads intervention here"）读干预量喂 λ——**L 系在 PG 下的 λ 动力学没有专门复核过**，是坑。
- 跨机制真正可比的量是 $\|u_{\text{out}} - u^{\text{task}}\|$（spec 保证针对的量）；文件内不记录，只有 `check_projected_gradient.py:161-166` 打印。

### 2.5 PG 不碰什么（边界必须记清）

- **`fallback` 行（V < thr）**：PG 只属于 `need_ls`，两 mask 按构造不相交。实测的摔倒机制
  （`:137-156` 注释：u_task ±1 clamp vs u_safe ≈0.086 的 93/7 混合产生 12× 方波，fall 0.70）
  在 fallback 行上——**PG 按构造不修这个 cliff**。PG 买到的是更小的 $\|u^*-u^{\text{task}}\|$ 和
  更少的 α 饱和，不承诺降 fall；目前也没有任何把 fall/win-rate 差异归因于换求解器的前后对比数据。
- `fallback_line_search`（`_best_effort`，`:787-829`，段上稠密 argmax）管的也是 fallback 行，与 PG 各管各的行，不冲突不互斥（`:184-188` 注释解释了为什么不进互斥 assert）。
- `full_takeover=True` 时 `need_ls` 被清零，**intervention 成死代码**——启动 banner 会打印 "IS DEAD under full_takeover"（`game_qcbf_action.py:198-202`），不报错。

---

## 3. 文件地图

### 3.1 核心

| 文件 | 角色 | 关键行 |
|---|---|---|
| `src/tasks/game/mdp/filtered_action.py` ⚠未提交 | 求解器本体 + 常量 + 参数 | `:70` DECISION_QP；`:72-74` 机制名常量；`:189` `intervention` 字段；`:210-212` `pg_step/pg_max_iters/pg_backtrack_iters`；`:363-374` assert + `pg_solved/pg_infeasible` 计数器；`:567-574` dispatch；`:629-675` `_line_search`；`:677-785` `_projected_gradient`；`:832-840` `_compute_alpha` |
| `src/tasks/game/mdp/game_qcbf_action.py` ⚠未提交 | bundle yaml + cfg 解析、shield 构建、启动 banner | `:117-118` intervention 解析（cfg 覆盖 yaml）；`:119-131` pg 三参解析；`:175-196` `make_inmemory_shield(...)` 调用；`:198-214` banner（PG 打印 eta×N=budget）；`:360-376` `GameQcbfShieldActionCfg` 的 intervention/pg 字段 |
| `src/tasks/safety_field/rl/exit_driver.py` ⚠未提交 | `make_inmemory_shield` 签名与穿参 | `:648-674` 签名（`intervention="line_search"`, pg 三参默认 None=用 dataclass 默认）；`:735-748` 穿参（注释：与硬编码的 cbf_max_iters/cbf_tol 不同，pg 参数必须从 bundle 可达）；`:53` 从**父包**导入引擎 |
| `src/tasks/game/players.py` | player 级配置字段 | `:269-276` `CollisionFilteredDeploy.intervention` + pg 三参；`:311-313` 传入 action cfg |
| `src/tasks/game/runcfg.py` | run-record 记录求解器 | `:298` `_PG_DEFAULTS`；`:318-341` preset→yaml→default 三级解析，PG 时记录 `travel_budget` |
| `src/tasks/safety_GP/filters/intervention.py` | vendored 参考实现（Duy sandbox，字节锁定，**本项目不运行它**） | `:218-351` `QCBFIntervention`；`:272-279` 默认 lr 0.05 / n_iter 10 / backtrack 10 / 盒 ±1；`PROVENANCE.md` 声明 byte-identical、upstream b051197 |

### 3.2 配置解析链（sim）

优先级：**action cfg（preset）> bundle `deploy.yaml` 的 `filter:` 块 > `QcbfParams` dataclass 默认**。
空 cfg 且 yaml 无 key ⇒ `"line_search"`，所有旧 bundle 字节不变。

| 位置 | 值 |
|---|---|
| `QcbfParams` 默认（`filtered_action.py:189,210-212`） | line_search；0.2 / 25 / 12 |
| `_pg` bundle yaml（见 §3.5） | projected_gradient；0.2 / 25 / 12（显式钉死） |
| `sym_preset.py:117-128`（sym 三包同行号） | **PG 是 sym 系的默认**，且首次显式给 `field_size=(5.6,3.0)`/`field_center=(0,0)`（否则证书信 bundle 的 4.8×3.0 场地，提前 0.5 m 收税） |
| `presets.py:3959,3962`（game + 各 fork 同名文件） | 派生 preset `...-PgSymGate` 双席 PG；**父包基础 Filtered preset 仍默认 line_search** |

⚠ 三个解析陷阱：
1. **`load_qcbf_params()`（`filtered_action.py:222-285`）不解析 intervention/pg_*/fallback_line_search/full_takeover**——走这个 loader 的工具（如 `tests/check_game_filter.py`）指着 `_pg` bundle 也照跑 line search。想测 PG 必须 `dataclasses.replace`（`check_projected_gradient.py:133` 的做法）。
2. `pessimistic` 在 `game_qcbf_action.py:168` 从 yaml **顶层**读，而实际 bundle 都放 `filter:` 下 ⇒ 永远落默认 "max"（`:108-111` 注释自曝；今日无害因为值恰好也是 max，且 shield 的 reduce 实际来自 `FrozenShieldNets` 硬编码默认 "max"，`exit_driver.py:628`）。**别再添同病的 key**。
3. C++ 构造器对未知 yaml key 静默忽略——`_pg` bundle 拿去 deploy 会**无警告地跑 line search**（§6）。

### 3.3 Forks

| fork | `mdp/filtered_action.py` vs 父包 | 说明 |
|---|---|---|
| sym_game / sym_game_cpo / sym_game_lagrangian / game_lagrangian | **字节相同** | 但 shield 引擎经 `exit_driver.py:53` 永远 import 父包；fork 副本只喂 parity 测试与 fork 内 `QcbfNets`/`resolve_bundle_dir` import |
| game_cpo | **差 213 行 = 父文件减去整个 PG 特性** | 符合 "CPO fork out of scope，永不回移修复" 的既定决策；`test_cpo_fork_parity.py` 无 xfail 标记，跑必红 |
| game_cat | 目录不存在于本 tree | `test_cat_fork_parity.py:32` 指向不存在的包，跑必红 |

### 3.4 CLI 覆盖（sim 评测）

| 脚本 | 能力 | 锚点 |
|---|---|---|
| `scripts/eval_fall_forensics.py` | `--intervention` / `--pg_step` / `--pg_max_iters`（无 backtrack 旋钮）：build 后 `shield.p = dataclasses.replace(shield.p, **over)`；另有独立的 `--filter_bundle`（`:89, :278-279`）整体换 bundle。求解器与计数器写进 `summary.json → fleet.solver.{seat}`（intervention、pg 三参、pg_solved、pg_infeasible、pg_infeasible_frac）——**全 repo 唯一的机器可读求解器记录** | `:96-107, :401-429, :607-633` |
| `scripts/diag_touchdown_shield.py` | 同 replace 模式但只覆盖 fallback_ls / kappa，不覆盖 intervention | `:116-122` |
| `scripts/eval_matchup.py` / `eval_subset.py` / `render_game_checkpoint.py` | **零 intervention 旋钮**——求解器完全由各系统 `bundle` 字段决定（spec → `rebundle_seats`，`harness.py:956-985` 在建 env 前改 `ckpt_dir`） | — |

### 3.5 Bundle 与消费者

- **`deploy/robots/go2_go2/config/policy/safety_game/collision_v5prox_15k_62d_game_pg/`**：与母本
  `collision_v5prox_15k_62d_game` 逐字节同网（四个网文件一致），**只差 `params/deploy.yaml` 的
  `filter:` 末尾四行**：`intervention: projected_gradient / pg_step: 0.2 / pg_max_iters: 25 / pg_backtrack_iters: 12`。
  yaml 是手改的——`export_safety_onnx.py` 的 `_write_deploy_yaml`（`:796-896`）不会生成这四个 key。
- 消费者：
  - `configs/eval/a_axis_pool_v4.json`（LOCKED 官方 A-axis pool）：F1–F5 五个系统 `bundle` 全指 `_pg`；rule_note 明写 "F behind v5prox with intervention=projected_gradient"。
  - 5080 上的 `/home/ray/panel_rank.py` 与 `/home/ray/v130_pool.py`（本机 grep 不到，在训练机上）：`BUNDLE = ".../collision_v5prox_15k_62d_game_pg"` ⇒ **当前 9th-meeting 全套 pool 表 / seed sweep 的 F 系 cell 都在 PG 下测得**。
  - `evalck_local/` 一批 spec/log 工件。
- ⚠ 场地口径注：locked v4 spec 的 rule_note 是 5.2×4.0（宽 4.0 已弃用）；现行 cells_pool4 口径 5.2×3.0；而 bundle yaml 的 `field:` 是 4.8×3.0——凡 preset/cfg 不显式给 `field_size` 的 run，**证书内部信的是 4.8×3.0**（sym preset 是第一个显式改正的，见其 docstring）。评估结论时记住这层。
- 血统记录（写在 `sym_preset.py:23-27` docstring）：v113→v123→v129 冠军链全程跑 PG。此说法只有 bundle yaml + rule_note 佐证——`MatchupResult` 不记录求解器/bundle（`harness.py:363-411`），建议后续把 solver 名写进 matchup 元数据。

### 3.6 测试

| 文件 | 管什么 | 状态 |
|---|---|---|
| `tests/check_projected_gradient.py` ⚠untracked，非 pytest（直接 `python tests/check_projected_gradient.py`，CPU，~6 s） | ① autograd vs 中心差分（eps 1e-2，median<5e-3、max<5e-2；sin-MLP 的 FD 误差分析在 `:66-80`，最优 eps≈5e-3）② 全导数 vs d-detach 偏导必须有差（>1e-3）③ 无 graph 泄漏（target/prev_ctrl/u_out/alpha 的 grad_fn 全 None）④ 行归属一致 + **硬 assert `d_pg.median() < d_ls.median()`** | **2026-08-19 实测全绿**：6/128 行进求解器，位移 median PG 1.11 vs LS 1.88，α 饱和 0，infeasible 0，严格可行 PG 100% vs LS 50%（LS 合法地吃 cbf_tol 松弛） |
| `tests/check_game_filter.py` | 批处理训练滤波器 ↔ Python/ONNX oracle 的 parity（间接钉到 C++）；容差 5e-4/5e-3/5e-3；`--sequences` 模式机 7 景 | 旧 16 参调用 TypeError 的"哑火期"已修（`:82-93`，现 9 参与 `check_deploy_mirror.py:536-539` 同形）；**默认路径逐位不变的证据来自它** |
| `tests/check_safety_filter.py` | `line_search`（`:70-71`，9 参）= 全链唯一 oracle；C++ binary parity 需 `deploy/robots/go2/build/test_safety_filter` | 是 check_game_filter / check_deploy_mirror 共同的 spec 源 |
| `tests/check_deploy_mirror.py` | `BatchedDeployFilter`（`src/tasks/safety_field/mdp/deploy_filter.py`，现役无状态 C++ 滤波器的 torch 镜像）↔ oracle；`--sequence` 移植 C++ 12 景 | 该镜像**只认 48/54-D**（`load_deploy_params` assert），无 `_projected_gradient` |
| `tests/test_sym_fork_parity.py` | 字节 parity + `test_cert_wiring_is_explicit_true_field`（`:252-268`）钉死 sym preset 双席 `intervention == "projected_gradient"` + (5.6,3.0) 场地 | 现绿 |
| 验证链 | `safety_filter.h`(C++) ⇐ `check_safety_filter::line_search`(oracle) ⇐ {check_game_filter, check_deploy_mirror}；`check_projected_gradient` 在其上一层，纯 torch-vs-torch | — |
| **覆盖洞** | ① 测试走 `QcbfNets`（filter_nets.pt 重建），训练现场走 `FrozenShieldNets`（`exit_driver.py:621-628` 深拷贝活网）——后者的 `robust_q` 全导数/`cond=u` 接线无测试钉。② **62-D game bundle 没有任何 C++ parity 覆盖**（oracle/mirror 都是 48/54-D）。③ PG 无 `--bench` 数字，训练/评测吞吐代价未量化。④ known-red：test_cpo_fork_parity、test_cat_fork_parity（与本工作无关的既有红） | — |

---

## 4. Deploy 栈现状（C++，为迁移打底）

### 4.1 结构

- **滤波器**：`deploy/include/safety/safety_filter.h`（header-only 998 行，类 `safety::SafetyFilter`）。
  推理后端 ONNX Runtime **纯 forward**（`:8-10` 注释原话 "No autograd"）；三网
  `ctrl_/dstb_/critic_` 为 `OrtRunner`（`deploy/include/isaaclab/algorithms/algorithms.h:29-107`）：
  静态 batch=1、按名匹配输入、**每次 Run 只取 1 个输出**（`:86`）、无梯度无多输出。
- **调用点**：单机 `deploy/robots/go2/src/State_Safety.cpp`（bundle `safety_field/soft_s2_v8_25k_54d`）；
  双机 `deploy/robots/go2_go2/src/State_Touchdown.cpp`（bundle `safety_game/collision_v5prox_15k_62d_game`
  ——注意是**非 `_pg`** 母本，`config.yaml:50`）。策略/滤波线程 50 Hz（`step_dt 0.02`），
  FSM 1 kHz 只搬运最新目标（`CtrlFSM.h:80`）。双机侧 `filter(..., q_walk=nullptr)` ⇒ 无 slew cap/handback gate。
- **线搜索本体**：`safety_filter.h:711-747`——task pass / V<thr 直接 u_safe / 否则段上 secant
  （`cbf_max_iters=20`，`cbf_tol=0.01`，bracket 不变式与 Python `_line_search` 同）。
- **输出通路**：`safety_filter.h:814-817` `u[i] = (1-α)·u_task_c[i] + α·u_safe[i]` —— **执行动作永远由标量 α 在段上重构**；α 上升瞬时、下降被 `handback_ramp_/descent_quiet_gated_` 限速（`:774-791`）。
- **每 tick 网络求值预算**：固定 5 次（ctrl 1 + V 2 + q_task 2）+ 每次 secant 迭代 2 次，最坏 45 次 forward；典型 task-pass tick 6–7 次 session run。
- **Bundle 工件**（`collision_v5prox_15k_62d_game/exported/`）：`ctrl.onnx`（obs[1,62]→ctrl[1,12]，tanh 均值头）、`dstb.onnx`（obs+ctrl→dstb[1,6]）、`critic.onnx`（twin-Q 的 pessimistic reduce **烧进图里**，输出 q[1,1]）、`filter_nets.pt`（torch state-dict pickle，仅 Python 用）。导出器 `scripts/export_safety_onnx.py`（静态 batch=1、opset 17、torch↔ONNX 1e-5 全链 parity 校验）。
- **网络架构**（对梯度移植关键）：全部 Linear+**sin** 激活 MLP + tanh 输出头，拼接条件输入
  （`src/tasks/safety/rl/networks.py:42-143`；ctrl 512³ / dstb 256³ / critic 256³，`cfg.py:140-147`）。
  解析导数是闭式的（cos、1−tanh²）。

### 4.2 C++ 缺什么（事实清单）

1. **任何形式的梯度能力**：无 autograd、无梯度图导出、无 FD 代码、OrtRunner 单输出。
2. **LibTorch / ORT-training**：`deploy/thirdparty/` 只有 cnpy + onnxruntime x64/aarch64。
3. dstb.onnx **在机上已有**且 `robust_q` 每个候选 u 都重算 d（`:907-912`）——复合 Q̂ 的 forward 今天就能算，缺的只是 ∇ᵤQ̂。
4. `intervention`/`pg_*`/`pessimistic` 四 key C++ 构造器**不读**（`:151-383` 全部 key 清单里没有），未知 key 静默忽略。
5. `DECISION_QP`、`pg_solved/pg_infeasible`、‖u−u_task‖ 遥测：C++ 的 `FilterDiagnostics`（`:97-146`）与日志行没有任何槽位。
6. 目标板算力未知——repo 里没有任何机上延迟测量（aarch64 ORT 的存在只证明是 ARM）。

---

## 5. Deploy 迁移规划

### 5.0 不动点（迁移中保持不变）

mask 语义（task_pass / fallback / need 三分）、阈值 $\tau=\kappa\hat V$、V<thr ⇒ u_safe、
不收敛 ⇒ u_safe（永不发未认证动作）、`(u, α)` 遥测合同、母本 bundle 网文件逐字节复用。

### 5.1 第一个真问题：C++ 输出通路只认标量 α

这是整个迁移里**最大、最容易被低估的手术**。`safety_filter.h:814-817` 的执行动作是
从 α 在段上重构的；PG 的解在段外，投影回 α 再重构会**恰好丢掉 PG 买来的那个分量**——
等于白移植。而且 α 下降限速器（`:774-791`）是对 α 这个标量做时序动力学的。

结论：移植必须让 `filter()` **携带完整 12-D u\*** 走到 `apply_increment`，α 降级为纯遥测。
好消息：**双机 game bundle 的 α 动力学本来就是无状态的**
（yaml：`handback_ramp_steps: 1`、`handback_gate_rad: 0.0`、`descent_quiet_gated: false`，
且 `q_walk=nullptr` 无 slew cap）——所以先做 go2_go2 路径，输出手术几乎只是把 blend 行
换成透传 u\*；单机 safety_field 路径有真实的 α 时序动力学，PG 下这些动力学定义在什么量上
需要重新设计，**留到二期**。

### 5.2 梯度获取：三个选项，推荐 (b)

| 选项 | 做法 | 代价/风险 |
|---|---|---|
| (a) C++/Eigen 手写解析反传 | 网是纯 Linear+sin+tanh，∂ 闭式；权重经 cnpy（已链接）导出 npz | 第二套网实现 = 永久 parity 负担；改架构（如 twin-head）就要重写 |
| **(b) 导出"梯度图" ONNX（推荐）** | 在 torch 里写一个**解析反传模块**（不是 autograd 节点，是用 cos/1−tanh² 显式写出的 backward），输出 `(Q̂, ∇ᵤQ̂)`，经 `torch.onnx` 导出单图；Python 侧先对 autograd 断言 1e-5 级 parity（`check_projected_gradient` 的 FD 框架现成） | 需给 OrtRunner 加多输出支持（现 `algorithms.h:86` 硬编码 1）；每次 grad-step ≈ 2–3× 一次 robust_q forward |
| (c) 中心差分 | 12-D u ⇒ 每个梯度步 24 次 robust_q（48 次 session run），N=25 最坏 ~600+ run/tick | 不可行的量级；且 sin-MLP 的 FD 噪声实测 median ~6e-4（eps 1e-2）在阈值附近可翻行 |

(b) 的优点：单一事实源（导出图与训练网同权重、同图优化路径）、确定性、
与现有 exporter/parity 基建同构。落点：`export_safety_onnx.py` 新增 `qgrad.onnx` 头
（输入 obs+u，输出 q 与 dq_du，dstb 子图内联以拿全导数），`_validate` 加 grad parity。

### 5.3 实时预算：先测，再定 N

- 账面：PG 最坏 ≈ 25 grad 图求值 + 1 补测 + 12 次二分 robust_q + 固定 5 次 ≈ **38 次 robust_q 当量 forward + 25 次 backward 当量**，约为最坏 line search（45 forward）的 2–3 倍，全部要塞进 20 ms tick，且 OrtRunner 有 mutex、同核还跑 actor 推理 + dstb UDP publisher。
- 行动顺序：**先在目标板上量一次 robust_q 与 qgrad 图的单次延迟**（板子型号 repo 里查不到，第一步就是确认它），再反推机上 N。
- 设计成 **anytime**：给 `filter()` 一个 deadline（如 tick 的 60%），到点返回当前最优可行点，没找到就 u_safe@α1 并计数——正好是 sim 版 `pg_infeasible` 语义的时限化。η/N 的机上重调要重做 §2.3 的 travel-budget 实验（sim 里的 25 是按解质量调的，不是按 deadline 调的）。

### 5.4 配置与握手

- C++ 构造器显式解析 `filter.intervention`/`pg_*`；启动 banner 打印解析结果（对齐 `game_qcbf_action.py:198-214`）。
- **握手**：bundle 声明 `intervention: projected_gradient` 而二进制不支持时必须**拒跑**，不能像今天这样静默降级（§3.2 陷阱 3 是现行事故预备役）。
- `_write_deploy_yaml` 开始生成这四个 key（今天 `_pg` yaml 是手改的）；`_pg` bundle 继续做配置载体。

### 5.5 遥测

`FilterDiagnostics` 增槽：solver id（对齐 Python 的 DECISION_QP=5）、本 tick 迭代数、
‖u\*−u_task‖、累计 pg_infeasible；State_Touchdown 日志行加列。没有这些，机上 rollout
对 η/N 失调是盲的——sim 侧计数器就是为此而建的。

### 5.6 Parity/测试路径（现有验证链的 PG 缺口）

现有链条（oracle→C++/镜像）**只钉 line search**；`check_projected_gradient` 是 torch-vs-torch。
补齐顺序：

1. Python 侧写 **ONNX-forward PG oracle**：用与 C++ 完全相同的机制（qgrad.onnx 求梯度、同样的循环次序），进 `check_safety_filter.py` 同款 case 格式。
2. 扩 `test_safety_filter.cpp` 的 case 驱动到 PG 分支；容差从 sin-MLP 的分析取（近阈值行允许翻行的处理：按各自合同打分，参考 `check_projected_gradient.py:176-187` 的双标准）。
3. **先补 62-D game bundle 的 parity 覆盖**——今天被移植的这个 bundle 在 C++ 侧零 parity 测试（oracle/mirror 都是 48/54-D）。
4. 浮点口径：ORT ORT_ENABLE_EXTENDED 图优化后的 float32 与 torch autograd 在近阈值行会给不同 u\*；容差要按行为等价（可行性、位移分布）定，不追逐位相等。

### 5.7 分阶段上线

1. **Shadow 模式**（零行为改变）：每 tick 同时算 PG 与 LS，**执行 LS**，把两者的 u\*、位移、可行性、耗时都写日志——一次性拿到机上延迟分布与解质量对比，风险为零。
2. 台架（吊起）→ 牵引绳 → 自由，每级用 `filter.intervention` 这个 yaml key 当 kill switch（回滚 = 换回母本 bundle）。
3. 首个执行目标：go2_go2 State_Touchdown（§5.1 的理由）。
4. **不移植**：`_best_effort`/`fallback_line_search`（fallback 行的段上搜索，sim 侧 opt-in，另案）、value_guard 模式机（C++ 已退役该机制）、`full_takeover`。

### 5.8 留给 Ray 的开放决策

1. 梯度获取选 (b)（解析反传 ONNX 图）还是 (a)（Eigen 手写）？——影响 exporter 与 parity 设计。
2. 机上 deadline 定多少（tick 的百分比）？超时行为除 u_safe@α1 外要不要保留"最优可行点"缓存？
3. 单机 safety_field 路径的 α 时序动力学在 PG 下重定义成什么（作用在 ‖u−u_task‖ 上？），还是单机永久留 LS？
4. 要不要顺手把 solver 名写进 `MatchupResult`/matchup 元数据（§3.5 的血统佐证缺口）？
5. `pg_backtrack_iters` 的 CLI 旋钮（forensics 缺这一个）要不要补齐？

---

## 6. 已知问题与待办（按优先级）

1. **Commit**：`filtered_action.py`、`game_qcbf_action.py`、`exit_driver.py`、`tests/check_projected_gradient.py` 四件套落库；测试改名/包一层 `test_` 进 pytest，否则没人自动跑它。
2. **Vendor spec**：把 `rcbf_gradient_method(1).md` 复制进 repo `docs/`，改掉代码注释里的 repo 外引用。
3. travel-budget 调参证据（§2.3）无法复现——补一个脚本或在注释里标注 unreproducible-as-recorded。
4. L 系 λ 在 PG α 语义下未复核（§2.4）；跨求解器 intervention_rate 不可比要在图表口径里记住。
5. `FrozenShieldNets` 路径的全导数无测试钉（§3.6 覆盖洞①）。
6. 证书场地信念（bundle 4.8×3.0 vs 实际 5.2×3.0）在非 sym preset 上仍未显式改正（§3.5）。
7. PG 的 sim 吞吐代价没量过（`check_game_filter --bench` 加 PG 一档即可）。
8. PG 评测的跨设备/跨运行确定性未验证——pool cell 有缓存复用法则，值得抽查一次同 spec 双跑 diff。
