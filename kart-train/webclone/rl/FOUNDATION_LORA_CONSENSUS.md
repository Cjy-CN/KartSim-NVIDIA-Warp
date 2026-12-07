# KartSim 底模（Foundation Model）与 LoRA 架构联合审阅及最终共识定稿

> **审阅与定稿方**：`Antigravity` × `GPT-6.2-Astra (Max Reasoning)`（Codex CLI 两轮定量审阅与收敛，Thread ID: `01a25172-dc99-7f52-b71c-a3523f67bd1b`）  
> **基准草稿**：`kart_foundation_lora_design.md`  
> **生产实现**：`webclone/rl/foundation_model.py` · `webclone/rl/lora.py` · `webclone/rl/model_registry.py` · `webclone/rl/train_unified.py`

---

## 一、对原设计草稿的八项核心审阅结论与定量反例

在结合 `Warp` GPU 物理内核（`warp_env/`）与权威 `Node V8` 引擎（`bench/`）逐行核对后，双方对原草稿识别出 **8 项关键缺陷/偏差** 并达成一致改进：

### 1. 双引擎观测契约对齐与 `pro137_bridge_v1` 无损过渡
- **草稿问题**：原草稿仅按 `Warp` 端假定多模态特征，忽略了官方权威 `.ksv` 回放与标准指法 `.json` 必须在 `Node V8`（`env-server.mjs`）闭环每步最新状态下推理生成。若特征在 `Warp` 与 `Node` 语义不一致，合并后的 `best.pt` 无法在权威评测中跑出有效成绩。
- **共识决议**：
  - 定义统一结构化输入契约 **`FoundationObs` (`foundation_obs_v1`)**，所有模态显式携带字段级 `known` 与槽位级 `valid` 布尔位。
  - 同时发布零虚构信息的无损桥接器 **`pro137_bridge_v1`**：将现有 `137` 维观测无损映射至 `FoundationObs`（近 5 门 `100/100/30 m` 与远 7 门 `250/250/50 m` 先统一到同一米制尺度后再进共享 `Route` 投影；16 帧旧窗口右对齐至 32 帧因果窗口，左侧补首帧且 `history_valid_frame=False`；缺失的 BEV / 备选路线 / 机关显式标 `valid=False`，**严禁从 11 条边界 LiDAR 射线臆造地面材质**）。

### 2. 84 维完整成车物理向量（含 126 只实装物理飞宠与双几何尺度）
- **草稿问题**：
  1. 原草稿的 64 维 `veh_phys` 遗漏了已实装的 **126 只物理飞宠（Category 52）** 及 `VehicleTuning` 中实际参与物理积分的其余 **20 个字段**（如 7 段变形动画时长 `clip_ms_0..6`、`speed_slot_capacity`、`wall_coll_min_vel_bound`、`grip_race_mode` 等）。
  2. 原草稿试图合并车体尺寸与缩放，但在 `kernels_substep.py` 中，悬架轮点偏移与车体碰撞 OBB 对 `raw_half_width/length` 和 `scale_x/y` 的缩放路径不同，合并会导致物理条件有损。
  3. 126 只飞宠按 6 项个人竞速物理增量去重后仅有 **20 种独立物理签名**，若按 `pet_id` 随机划分验证集会产生数据泄漏。
- **共识决议**：
  - 固定采用 `warp_env/state.py:VehicleTuning` 的全部 **84 维成车最终物理参数**（`core[64] + extra[20]`），包含基础车型 + 车库部件/强化/魔方 + 速度档位 + 飞宠叠加后的真实数值。
  - 统一单位（毫秒转秒，负动画哨兵归零；角度转弧度；双喷窗口转比例），在**按有效物理签名去重**后的训练集上拟合稳健归一化 `clip(asinh((x - median) / max(IQR / 1.349, 1e-3)), -5, 5)`，并将字段名、单位、哨兵规则与归一化常数写入 SHA-256 `schema_digest`。无车参输入时回退至独立可学习向量 `unknown_z [z]`。

### 3. 立交桥 / 双层路面 BEV 穿层反例（`mine_R01` 实测反例）
- **草稿问题**：原草稿从 `p_y + 18 m` 向下单次射线采样单层 10 通道 BEV，且把 `CMD_JM`（附加速度）与 `CMD_DJ`（三维目标速度直接覆写）压成 `1.0 / 0.7` 标量。
- **定量反例**：在 `mine_R01` 第 24 路段（`x = 1191.069, z = -1142.400`），下层主路为三角面 `2877`（`y = 128.942 m`），正上方立交桥面为朝上三角面 `1613`（`y = 136.738 m`，高差 `+7.796 m < 18 m`）。从 `p_y + 18 m` 向下打射线会全部命中上层桥面，导致下层行驶时看到完全错误的路面与护栏！
- **共识决议**：
  - BEV 升级为 **双层 × 32 通道 × `24×13`**（`[B, 2, 32, 24, 13]`，合并为 64 通道进卷积）：**Layer 0 为当前连通承载面**，**Layer 1 为跨断桥/飞跃候选落点面**。
  - 每层 32 维 = 连续量 12 维（相对高度 1、局部法向 3、局部辅助方向 3、路面阻力 1、按命令解释的 4 维物理参数）+ 材质 one-hot 8 维 + 命令 one-hot 6 维 + 状态位 6 维（`rail_present, query_known, face_valid, clearance_blocked, reach_known, reach_score`）。
  - **深渊保留定理**：BEV patch 的注意力有效掩码必须按感受野内是否有 **`query_known`** 池化，而非 `face_valid`——已探明的断桥深渊（`query_known=1, face_valid=0`）是关键驾驶信号，按 `face_valid` 掩码会把悬崖缺口抹平。

### 4. 捷径分叉口的测地线悬崖陷阱（`-15.77 m` / `-8.62 m` 折扣偏差）与匹配双头 PBRS
- **草稿问题**：原草稿直接用最短测地线距离差 $-\Delta d_{\text{geo}}$ 作为密集进度奖励，且两头 Critic（$\gamma_S=0.995, \gamma_L=0.9992$）共用单一固定折扣势函数。
- **定量反例**：设分叉点 $F$ 到汇合点 $M$ 捷径长 $60\,\text{m}$、主路长 $100\,\text{m}$。在 $F$ 点两分支连续，但进入主路首步 $d_{\text{geo}}$ 从 $60\,\text{m}$ 跳变至 $100\,\text{m}$，瞬时惩罚 $-40\,\text{m}$；即便 100 步后在 $M$ 点追回，在 $\gamma_S = 0.995$ 下仍产生 **$-40 + 40 \times 0.995^{100} = -15.77\,\text{m}$**（步均恢复亦达 **$-8.62\,\text{m}$**）的净负偏差，迫使低速原装车盲目冲高危断桥捷径坠崖。
- **共识决议**：
  - 分叉至汇合区间采用**共享拓扑节点进度** $P_i(s) = P_F + (P_M - P_F)\cdot (s / \ell_i)$，入口跳变为 **0**；真实测地线距离与捷径省时里程 $\Delta L_{\text{saved}}$ 作为观测特征交给 Actor 结合车速/氮气自主决策。
  - 双头各自计算匹配折扣的 PBRS：$r_t^{(i)} = r_{\text{task}} + \gamma_i \Phi(s_{t+1}) - \Phi(s_t)$，所有**真终止状态**（完赛与坠崖/卡死）统一规定 $\Phi(s_{\text{terminal}}) = 0$；时间截断（`done == 2`）使用重置前瞬态窗口 `final_obs + f_win` bootstrap。Actor 首版纯粹使用标准化后的 **Long-Head GAE**（$\gamma_L = 0.9992, \lambda_L = 0.98$）。

### 5. 参数量核算纠偏、单帧历史缓冲（`25.8×` 省显存）与非对称池化 Critic
- **草稿问题**：
  - 原草稿声称 `6×512, ffn=1536` + AdaLN 的 Actor 总参数为 `22.4M`，实算仅 6 层主干即达 `29.88M`；声称 `r=32` LoRA 为 `0.85M`，实算达 `1.38M`。
  - 原草稿在 Rollout 中存储 `[T, B, 24, 13, 10]` 与 `[T, B, 32, 64]`，单轮缓冲高达 `3.19 GB`。
- **共识决议**：
  - **64-Token 对齐**：`CLS(1) + BEV(24) + Foot(1) + MainRoute(16) + AltRoute(12) + Obstacles(6) + History(4) = 64`，完美对齐 Tensor Core 线程束。
  - **单帧历史磁带 `SingleFrameHistoryBuffer`**：仅存 `[T + 31, B, 64]` 单帧序列与回合年龄 `episode_age`，按 `(t, env)` 向量化建窗，历史缓冲缩小 **`25.8×`**，跨 rollout 保留前缀、跨 reset 零泄漏。
  - **两档精确容量（`foundation_base` `18.11M` / `foundation_xl` `56.64M`）**：将 `foundation_xl` 的 SwiGLU 隐层收敛为 `1024`，把重容量集中到训练期专用的 **8-Query Cross-Attention 池化 Critic**（池化后序列长度变为 `1`，再接 `4×1024, h_c=3584` 的深层 FiLM-ResMLP）。权威比赛推理走 `predict_actor()` 仅加载 Actor（Base `25.06 MB` / XL `50.08 MB` FP16），零 Critic 开销！

### 6. AdaLN-Zero 冷启动退化修复与受控共享 Stem 价值梯度阀门
- **草稿问题**：DiT 风格的 `AdaLN-Zero (alpha = 0)` 在无预训练的纯在线 PPO 中令首轮残差分支与回传梯度全为零，且完全切断 Critic 对高维 BEV/历史 Stem 的梯度会拖慢纯 RL 表征冷启动。
- **共识决议**：
  - 采用 **无仿射 Pre-LN (`elementwise_affine=False`) + 零中心小方差 FiLM (`(1 + \gamma)\odot\mathrm{LN}(x) + \beta`, $W \sim \mathcal{N}(0, 10^{-6}/z), b=0$) + 可学习 LayerScale (`init = 0.1`)**。
  - 引入 **`critic_input(x, scale)` 共享 Stem 价值梯度阀门**：底模阶段 1 取 `0.25`、阶段 2 降至 `0.10`、LoRA 阶段取 `0.0`（彻底冻结共享 Stem），且 Critic 从 Actor 第 1 层 Transformer **之前** 分叉，Actor 主干永远只受策略梯度驱动。

### 7. SDPA 全掩码 NaN 防护
- **共识决议**：禁止使用 `query_valid × key_valid` 外积掩码（会令缺失模态所在 query 行全 `False`，导致 softmax `0/0 = NaN` 并在反向传播污染整网）。固定使用全局 key 掩码 `attn_mask = key_valid[:, None, None, :]`（`CLS` 恒为 `True`，保证每行至少一个合法 key），并在每层残差后用 `torch.where(token_valid[..., None], x, 0)` 清零无效槽位；即便极端到**仅保留 `CLS` 一个有效 token**，前反向依然全部有限！

### 8. 统一训练器三项存量 P0 级 Bug 修复（已随本次一并落地）
1. **Warp 返回元组解包错位**：`WarpKartVecEnv.step_gpu()` 返回 `(obs, final_obs, reward, done)`，修复了原 `train_unified.py` 将 `rew` 与 `final_obs` 互换的严重缺陷。
2. **截断终局窗口推进**：`done == 2` bootstrap 时基于 `final_obs` 构建瞬态终局窗口 `f_win`，不再复用上一帧旧窗口。
3. **采样与更新精度一致 + 归一化后置**：消除 rollout FP32 与训练缓冲 FP16 的精度漂移，并将 `policy.update_norm()` 移至 PPO 各 epoch 更新**之后**，确保零步更新前 `ratio == 1.0`。

---

## 二、最终共识模型规格与精确参数表

### 1. 两档主干容量总表

| 结构参数 | `foundation_base` | `foundation_xl` |
|---|---:|---:|
| Actor 层数 $L$、隐藏宽 $d$ | `6`、`384` | `8`、`512` |
| Actor 注意力头数 × 头宽 | `6 × 64` | `8 × 64` |
| Actor SwiGLU 隐层 $h$ | `1024` | `1024` |
| 84 维车辆物理条件宽 $z$ | `128` | `192` |
| Critic 池化 Queries × 池化宽 $p$ | `8 × 256`（`4 × 64` cross-attn） | `8 × 256`（`4 × 64` cross-attn） |
| Critic 池化后序列长=1 ResMLP ($N_c, c, h_c$) | `3`、`512`、`1536` | `4`、`1024`、`3584` |
| **Actor 参数（含全部多模态推理 Stem）** | **`12,532,109`** | **`25,038,285`** |
| **Critic 独有参数** | **`5,578,498`** | **`31,604,994`** |
| **整模总参数** | **`18,110,607`** | **`56,643,279`** |
| **权威推理 Actor FP16 体积** | **`25.06 MB`** | **`50.08 MB`** |

### 2. 64-Token 多模态输入契约（`FoundationObs`）

| Token 槽位 | 模态与入口形状 | Tokenizer 结构 |
|---|---|---|
| `0` (`CLS`) | `veh_phys [B,84]`, `veh_present [B]`, `obs_source [B]` | `VehPhysNormalizer(asinh)` → `84 → z → z`（缺省取 `unknown_z[z]`）；`slots[0] + source[src] + Linear(z, d)` |
| `1..24` (`BEV`) | 双层承载面/落点面 `[B, 2, 32, 24, 13]` | 合并 64 通道 → `Conv2d(64,64,3,s2,p1) → SiLU → Conv2d(64,128,3,s2,p1) → SiLU → Conv2d(128,d,1)` → `6×4` 展平，有效性按 `query_known` 池化 |
| `25` (`Foot`) | 脚下与瞬态特征 `[B, 187]` | `Linear(187, d)`，同时在加槽位编码前直连末端 `LayerNorm(CLS_last + foot_raw) → action_head` |
| `26..41` (`MainRoute`) | 主路线 16 门 `[B, 16, 30]`（数值 12 + known 12 + 标志 3 + known 3） | 共享 `30 → 128 → d` SiLU MLP |
| `42..53` (`AltRoute`) | 备选分支 12 门 `[B, 12, 30]` | 与主路共享上述 `Route` MLP，独立槽位编码与独立 `valid` 掩码 |
| `54..59` (`Obstacles`) | 动态机关 6 槽 `[B, 6, 20]`（位置3/速度3/半轴3/年龄1 + known 10） | `20 → 128 → d` SiLU MLP |
| `60..63` (`History`) | 32 帧动力学历史 `[B, 32, 129]`（数值 64 + known 64 + valid_frame 1） | 纯左填充因果 `Conv1d(129,128,k=2)` + 4 层膨胀率 `1,2,4,8` 的残差因果 `Conv1d(128,128,k=3)`（精确感受野 = `32`），取时间步 `[7,15,23,31]` → `Linear(128, d)` |

#### 2.1 Warp CUDA 与 Node V8 对称原生传感器线包（`foundation_obs_v1`，`9464` 维 float32）

`WarpKartVecEnv(..., foundation_obs=True)`（`warp_env/foundation_sensors.py`）与 `Node V8`（`bench/foundation-sensors.ts`，`KART_FOUNDATION_OBS=1`）现已双端对称输出紧凑 `9464` 维原生协议包，直接复用 `KRL1` 二进制管道与零拷贝 CUDA 张量（同时保留 `pro137_bridge_v1` 137 维向后兼容）：

| 扁平偏移 | 维度 | 内容说明 |
|---|---:|---|
| `0..63` | `64` | 原生 64 维动力学（`car33` + `pro20` + 4 轮悬挂压缩量 + 4 轮触地 + `committed/pending` 集气槽 + 综合氮气预算） |
| `64..85` | `22` | 11 束 `RayGrid` 边界激光雷达（归一化距离 + 悬崖落差标志） |
| `86..87` | `2` | 终点上下文 `[last_lap, remaining_km]` |
| `88..119` | `32` | 车轮触地面 32 通道材质/加速带/跳台/黑洞风口/导轨语义 |
| `120..122` | `3` | 前方 180m 分叉上下文 `[fork_dist/100, (rem_alt - rem_pref)/100, fork_known]` |
| `123..207` | `85` | 84 维标准化成车+改装+飞宠物理向量 `VehicleTuning` + `veh_present=1` |
| `208..463` | `256` | 主路线 `4m..240m` 16 个等距前瞻门 × 16 维（含左右门宽、横坡倾角、曲率、导轨/跳台/分叉标志与精确跨圈终点余量） |
| `464..655` | `192` | 分叉备选近道分支 12 个前瞻门 × 16 维 |
| `656..727` | `72` | 120m 内最近 Top-6 动态机关 × 12 维（车体局部相对位置/相对速度/包围半轴/更新年龄 + 首帧安全的 `vel_known`） |
| `728..9463` | `8736` | 双层 `24×13` BEV（Layer 0 坡度跟随低窗承载甲板防立交桥穿透 + Layer 1 断桥飞跃抛物线可达落点面）× 14 维紧凑编码 |

### 3. 两档精确 LoRA 预设与两轮 Critic 暖机协议

- **`foundation_track`（单图/固定车宠冲榜预设）**：`r = 16, alpha = 32` 注入全部层 `actor.blocks.i.attn.{q_proj,k_proj,v_proj,out_proj}`、后半层（Base `3..5` / XL `4..7`）`actor.blocks.i.ffn.{w_gate,w_up,w_down}` 以及 `actor.action_head`（13 维输出自动截断为 `r_eff = 13, scaling = 32/13`）。
- **`foundation_full_adapt`（跨世代新车/新改装/新飞宠全适配预设）**：在 `foundation_track` 基础上，为全部层 `actor.blocks.i.film` 与 `actor.physics_encoder.last` 增挂 `r = 8, alpha = 16`。
- 两档均强制 `dropout = 0.0, train_norms = False, train_head_bias = False`，目标名、数量或矩阵形状不符立即抛错，彻底移除静默回退。
- **两轮 Critic 暖机（Warmup）**：进入新目标域的前 **2 个完整 rollout** 内，Actor 全部权重与 LoRA A/B 完全移出 `AdamW` 更新（确保零权重衰减漂移），仅训练最后一个 Critic ResMLP 块与 `PopArt` 价值头并校准目标域 $(\mu, m_2, \sigma, N)$；第 3 轮起开启 Actor LoRA 联合微调。
- **显式清单（Manifest）双导出**：`*_lora.pt` 按显式清单保存全部 Actor `lora_A/B`、已校准的最后一个 Critic 块与价值头、`PopArt` 统计量、车参归一化器及基座 SHA-256；`best.pt` 以 FP32 精确折叠低秩增量后导出标准权重，直通权威 Node `.ksv` 与指法 `.json` 生成。

| LoRA 适配项 | `foundation_base` | `foundation_xl` |
|---|---:|---:|
| 全层 `attn.{q,k,v,out}_proj` (`r=16`) | `294,912`（24 层） | `524,288`（32 层） |
| 后半层 `ffn.{w_gate,w_up,w_down}` (`r=16`) | `202,752`（9 层） | `294,912`（12 层） |
| `actor.action_head` (`r_eff=13`) | `5,161`（1 层） | `6,825`（1 层） |
| **`foundation_track` 合计** | **`502,825` 参数（`34` 个模块 / `1,005,650 B` FP16）** | **`826,025` 参数（`45` 个模块 / `1,652,050 B` FP16）** |
| 额外全层 `film` (`r=8`) | `+79,872`（6 层） | `+143,360`（8 层） |
| 额外 `actor.physics_encoder.last` (`r=8`) | `+2,048`（1 层） | `+3,072`（1 层） |
| **`foundation_full_adapt` 合计** | **`584,745` 参数（`41` 个模块 / `1,169,490 B` FP16）** | **`972,457` 参数（`54` 个模块 / `1,944,914 B` FP16）** |

---

## 三、CLI 快速使用示例

```powershell
# 1. 查看已注册骨干架构（含 foundation_base / foundation_xl）
python kart-train/kart_train.py catalog backbones

# 2. 训练 Foundation Base 多图跨车跨改装飞宠底模
python kart-train/kart_train.py base --name fnd_speed_v1 --arch foundation_base `
  --tracks village_R01,forest_I02,mine_R01 --karts 0,1411 --build-presets stock,full_max --pets 0,1,12

# 3. 基于底模启动赛道冲榜 LoRA（自动默认 foundation_track 预设 + 2 轮 Critic PopArt 暖机）
python kart-train/kart_train.py lora --base fnd_speed_v1 --name r01_rank `
  --track village_R01 --kart 1411 --build full_max --pet 12 --scope foundation_track

# 4. 基于底模启动新世代车型 + 飞宠全适配 LoRA（foundation_full_adapt）
python kart-train/kart_train.py lora --base fnd_speed_v1 --name newkart_pet_adapt `
  --track mine_R01 --kart 1411 --build full_max --pet 25 --scope foundation_full_adapt
```
