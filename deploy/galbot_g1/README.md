# SwiftWAM Galbot G1 真机推理服务端 & 客户端

面向 Galbot G1（3 路 RGB + 46D state + 35D action，`move_the_packages_apart_sana_46s_35a`）的一键部署套件，采用与 `Sana` 完全兼容的 `SANAROBT` 二进制 TCP 协议（支持 JPEG 压缩与异步推帧）：

- **服务端（GPU 侧）**：`deploy/galbot_g1/server.py` + `scripts/deploy/swiftwam_g1_server.sh`
  - 完整保留 15 Hz（`video_frame_stride=2`）滚动 World Model + 3-seed Flow-IDM 推理，服务端完成 `to256(INTER_AREA)` 与训练 100% 对齐；
  - 拆分真正的 SwiftWAM-Async（`rolling_pre + IDM` 立刻返回 `next_plan`，后台线程再执行 `roll_commit`）；
  - 46D/35D 物理量直通（不做夹爪 closedness 转换），含有限值检验、夹爪 `[0, 0.1] m` 与底盘限幅、跨块余弦平滑（`blend_steps=3`）、启动 warmup + `gc.freeze()`。
- **客户端（真机侧，零 `torch` 依赖）**：`deploy/galbot_g1/{protocol,robot,client}.py` + `scripts/deploy/swiftwam_g1_client.sh`
  - 默认指令即为 `"Move the packages from the pile on the table one by one onto the right conveyor belt"`；
  - 内置与本数据集第 0 帧中位数对齐的 `move_packages` 起始位姿，默认参数针对本任务校准（`dispatch_hz=125`、`max_joint_delta_rad=0.065`、`soft/hard_tracking=0.25/0.38`、`hard_raw_force_limit_n=160`、`max_pending_pushes=8`）；
  - 启动脚本自动复用本地 `scripts/deploy/.env` 或 `/home/galbot/jiangxirui/Sana-fork/scripts/deploy/.env` 建立并清理 SSH 隧道（兼容 `SWIFTWAM_SSH_*` 与 `SANA_SSH_*`）。

## 一键启动命令

### 1. GPU 服务器侧启动服务端（推荐默认 `fast` 档，或在独立 tmux 中运行）
```bash
cd /home/jiangxirui/g1/SwiftWAM

# 档位 A（推荐首选，低延迟）：GPU 4, 端口 8000, P=6, d=4, fsteps=4, blend=3, 3-seed IDM
bash scripts/deploy/swiftwam_g1_server.sh

# 档位 B（极致平滑）：P=8, d=4, fsteps=10, blend=3 (JerkRatio ~ 1.06)
bash scripts/deploy/swiftwam_g1_server.sh --profile smooth
```

### 2. 拷贝零 `torch` 客户端到真机（仅约 20 KB，一次性操作）
```bash
cd /home/jiangxirui/g1/SwiftWAM
bash scripts/deploy/pack_robot_client.sh
# 按输出提示 scp 并解压到真机 /home/galbot/jiangxirui/SwiftWAM-client
```
> 因服务端完全兼容 `SANAROBT` 协议，也可不拷贝客户端、直接复用真机现有的 `Sana-fork/scripts/deploy/galbot_g1_client.sh`（需手动传 `--instruction` 与安全参数）。

### 3. 真机侧联调与运行（在 `/home/galbot/jiangxirui/SwiftWAM-client` 下）
```bash
# (1) 首测 Dry-run（采集真实 3 路画面 + 46D 状态发给服务端，不下发电机命令，核对首帧 diff / URDF FK / 延迟）
bash scripts/deploy/swiftwam_g1_client.sh --dry-run --control-steps 96

# (2) 正式真机运行（先只测双臂可加 --no-chassis；若已手动摆好初位可加 --no-start-pose）
bash scripts/deploy/swiftwam_g1_client.sh --no-chassis
bash scripts/deploy/swiftwam_g1_client.sh
```
