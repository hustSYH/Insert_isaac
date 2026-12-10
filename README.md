# `insert_plug_isaac` — 视触觉精密插拔仿真环境部署指南

基于 **Isaac Sim 4.5.0 + IsaacLab 0.41.3 + TacEx-UIPC + Franka Panda + 双 GelSight Mini** 的 `insert_plug` 视触觉精密插拔任务（0.8 mm 径向间隙），包含完整场景资产、ID / OOD-Interp / OOD-Extrap 空间泛化划分、双模式数据采集器（干净示范 + 3 类纠偏示范）、Baseline（ACT / DP-ResNet18 / DP-DINOv3 / RDP）与 45 条统一闭环评测框架。

---

## 1. 目录结构

```text
insert_plug_isaac/
├── assets/                 # 已生成的水密四面体 USD/OBJ 资产（bolt / orange source holder / green target holder）
├── configs/
│   ├── insert_plug_scene.json           # 场景物理、相机、触觉、任务判定参数
│   ├── insert_plug_positions_v2.yaml    # 100 个基础空间位置定义
│   └── insert_plug_splits_v2.json       # ID / OOD-Interp (4×4cm内盲区) / OOD-Extrap (外C形环) 严格划分
├── tools/
│   ├── insert_plug_task.py              # 核心 Isaac Sim + TacEx 视触觉任务类（可直接 import 接自己的策略！）
│   ├── layouts.py                       # 位置采样与 3 种纠偏模式定义
│   ├── collect_episode_worker.py        # 60 Hz 全模态数据采集脚本（RGB + 触觉图 + 64点marker + 关节）
│   ├── run_phase1_validate.py           # 单条物理冒烟验证脚本
│   └── build_insert_plug_assets.py      # 资产重建脚本（assets/ 缺失时自动运行）
├── baselines/              # 30 Hz 数据预处理（含静止帧裁剪）、ACT / DP / RDP 训练与 45 条闭环评测
├── casvitac/               # CasViTac (PurePI05 + T3-Large + 6+3+1 MoT) 训练与双环境闭环评测
├── scripts/                # 免 Slurm 的单机可移植启动脚本（只需改 env.sh 两行路径）
├── sbatch/                 # Slurm 集群模板脚本
├── tests/                  # 11 项离线单元测试
└── DEPLOY_README.md        # 本说明
```

---

## 2. 硬件与底层依赖要求

- **操作系统**：Ubuntu 20.04 / 22.04（x86_64，支持 Vulkan 无头渲染）
- **显卡**：NVIDIA RTX 系列（建议 ≥ 24 GiB 显存；单环境物理+触觉渲染约占 8–10 GiB）
- **底层仿真环境（`UniVTAC45-C6` + `UniVTAC-main`）**：
  - Python 3.10 + `torch 2.5.1+cu124`
  - `isaacsim 4.5.0.0` + `isaaclab 0.41.3`
  - `UniVTAC-main` 仓库及其内置 `third_party/TacEx`（UIPC 柔性体胶垫 + GelSight Mini 触觉仿真）
  - 常用依赖：`h5py`, `opencv-python`, `einops`, `pyyaml`, `trimesh`, `scipy`, `imageio[ffmpeg]`

### 两种部署方式

#### 方式 A：对方服务器已有 `UniVTAC`（Isaac Sim 4.5 + TacEx）环境（推荐，3 分钟部署）
1. 解压本压缩包到任意目录（例如 `~/insert_plug_isaac`）。
2. 编辑 `scripts/env.sh`，只需改这两行：
   ```bash
   export UNIVTAC_ROOT="/你的路径/UniVTAC-main"
   export CONDA_ENV="你的UniVTAC环境名"   # 例如 UniVTAC45-C6
   ```
3. 运行一键冒烟验收（~2 分钟）：
   ```bash
   bash scripts/run_smoke_test.sh
   ```
   看到 `status: "PASS"`、`strict_success_0p5mm: true`、`radial_error_mm ≈ 0.28–0.34 mm`，且 `runs/smoke_test/keyframes/05_final.png` 与视频正常生成，即部署完全成功！

#### 方式 B：对方服务器是全新空机器（还没装 `UniVTAC` + `TacEx`）
- **方案 B1（按官方安装）**：先 clone `UniVTAC` 官方仓库，按其 README 安装 Isaac Sim 4.5.0 + IsaacLab + TacEx-UIPC（`conda env`），完成后按方式 A 接入本包即可。
- **方案 B2（同机免编译直传，最快）**：若双方均为 Ubuntu x86_64 + CUDA 12.x，可直接从本机 `gpu5880` 打包以下两个目录传输过去解压：
  1. `UniVTAC-main` 源码目录（约几百 MB~几 GB）
  2. `conda-pack -p /public/home/sunyihan/.conda/envs/UniVTAC45-C6 -o UniVTAC45-C6.tar.gz`（完整离线环境约 15–25 GB，解压后运行 `conda-unpack` 即可免编译直接使用）。

---

## 3. 快速上手：采集数据 & 接入自己的策略

### 3.1 采集示范数据（60 Hz HDF5）
```bash
# 验证集 10 条
bash scripts/collect_split.sh val_id 0 9

# 基础干净训练集 100 条
bash scripts/collect_split.sh baseline_train_id 0 99

# 额外 100 条（30 条干净 + 70 条三类接触/错位纠偏）
bash scripts/collect_split.sh casvitac_train_id 100 199
```
> **重要避坑提示**：`UniVTAC` 保存 HDF5 JPEG 时直接把 RGB 数组传给了 `cv2.imencode('.jpg', img)`，因此用 `cv2.imdecode(buf, cv2.IMREAD_COLOR)` 读出来**已经是 True RGB**，千万不要再做 `BGR2RGB` 反转！

### 3.2 转换为 30 Hz 训练缓存（自动做静止等待帧裁剪）
```bash
source scripts/env.sh
python -u baselines/prepare_dataset.py \
  --dataset-root datasets/raw_60hz \
  --train-split baseline_train_id \
  --val-split val_id \
  --out-dir datasets/prepared_baseline_30hz_v2_trim \
  --stride 2 --img-size 256 --max-idle 1
```

### 3.3 接入任意外部 VLA / 策略跑 45 条统一闭环评测
核心观测与动作接口完全封装在 `tools/insert_plug_task.py` 与 `baselines/eval_closed_loop.py` 中：
- **观测 `obs = task._get_observations()`**：
  - `obs["observation"]["head"]["rgb"]`：头部相机 RGB 张量
  - `obs["observation"]["wrist"]["rgb"]`：腕部相机 RGB 张量
  - `obs["tactile"]["left_tactile"]["rgb_marker"]` / `["right_tactile"]["rgb_marker"]`：双指 GelSight Mini 触觉形变图
  - `obs["tactile"]["left_tactile"]["marker"]` / `["right_tactile"]["marker"]`：64 点二维 marker 位移 `(2, 64, 2)`
  - `obs["tactile"]["left_tactile"]["wrench_6d"]` / `["right_tactile"]["wrench_6d"]`：底层 libuipc 物理求解器真实双指 6D 接触力/力矩 `[Fx, Fy, Fz, Tx, Ty, Tz]`（`N / N·m`，非图像代理）
  - `obs["embodiment"]["ee_wrench_6d"]` / `["ee_wrench_world_6d"]`：合成到末端 TCP / 世界系的真实 6 维腕部末端力/力矩（夹持对称内力自动抵消，直接反映孔沿碰撞、卡滞弯矩与轴向插拔阻力）
  - `obs["embodiment"]["joint"][:8]`：Franka 7 轴关节角 + 夹爪开合（米，`0.0 ~ 0.039`）
- **控制频率**：30 Hz 控制（每控制步内插执行 4 个 120 Hz 物理子步，通过 `task.in_pre_move = (sub < 4)` 每 30 Hz 仅渲染一次，提速 ~3 倍）。
- **统一 45 条评测集**：`eval_index = 0..14`（`eval_id`）、`15..29`（`eval_ood_interp`）、`30..44`（`eval_ood_extrap`），输出四阶段漏斗指标 `Grasp → Extract → Enter-Bore → Seated (r_err < 1.0 mm)` 与 `Strict Success (0.5 mm)`。
- 如果同学的策略依赖不同版本的 PyTorch / Transformers（例如 `π0.5` / `OpenVLA` / `GR00T`），直接参考 `casvitac/serve_casvitac.py` + `casvitac/eval_casvitac_closed_loop.py` 的 **localhost TCP 双环境隔离模式**，即可零依赖冲突接入！
