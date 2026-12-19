# g1_deploy

G1 29DOF 的 C++ 策略控制、MuJoCo 仿真入口和网页监控。当前 `main` 使用 CPU ONNX Runtime。

| 控制器 | 用途 |
| --- | --- |
| `dwaq` | DreamWaQ 行走策略 |
| `parkour` | 深度视觉越障策略 |
| `hybrid` | DWaQ 站立/后退，持续前进时切换到 Parkour |
| `claw` | 参考动作驱动的下趴、爬行与起身 |
| `jump` | 参考动作驱动的跳跃 |

Claw/Jump 的构建、专用 MuJoCo 仿真、模型来源和当前验证边界见 [爬行与跳跃部署](docs/MOTION.md)。两个应用可用 `./g1 claw check`、`./g1 jump check` 离线验证。

实机部署、三终端仿真、网页 CSV 记录和物理步审计的完整操作顺序见 [操作流程](docs/OPERATION_WORKFLOW.md)。

以下命令默认在项目根目录执行。一次只运行一个控制器；仿真与控制器须同机、同用户，DDS 域号一致。

## 1. 安装依赖与编译

### ARM64 机器人：自动安装、编译

```bash
bash scripts/setup_robot.sh
```

缺少依赖时自动下载并安装，随后编译到 `build/`、安装到 `install/`，不启动控制程序。
GitHub 依赖下载失败时会自动切换镜像，可用 `G1_GITHUB_MIRROR` 指定镜像站。
pip 联网安装默认使用清华 PyPI 镜像，可用 `G1_PIP_INDEX_URL` 指定其他源。
依赖保存在 `~/.local/share/g1-deploy/aarch64/`，下载缓存在 `~/.cache/g1-deploy/robot-arm64/`；删除整个项目后也能复用，无需保留项目 `.deps/`。

```bash
bash scripts/setup_robot.sh --deps-only      # 只安装依赖
bash scripts/setup_robot.sh --jobs 4         # 调整编译并行数
bash scripts/setup_robot.sh --offline        # 已有依赖/离线缓存时使用
bash scripts/setup_robot.sh --verify-camera  # 编译后额外检查真实相机
```

缺少系统包时需要可用软件源和 sudo 权限；`--no-system-deps` 禁止调用 apt。详细说明见 [机器人环境配置](docs/ROBOT_SETUP.md)。

### Linux 开发机：手动编译

准备 CMake ≥ 3.16、C++17 编译器、Unitree SDK2/CycloneDDS、Boost、yaml-cpp、OpenCV（core/imgproc/photo）和与本机架构匹配的 ONNX Runtime C/C++ SDK。网页功能另需 Python、NumPy、OpenCV、`unitree_sdk2py`；视频录制需支持 `libx264` 的 FFmpeg。MuJoCo 依赖由外部仿真项目提供。

把下面两处依赖路径换成本机路径；若已安装到上述固定依赖目录，可省略对应参数。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -Dunitree_sdk2_DIR=/path/to/unitree-sdk2/lib/cmake/unitree_sdk2 \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build -j4
```

实机 Parkour/Hybrid 需要 **librealsense2 C++ SDK**，配置时增加 `-DG1_REQUIRE_REALSENSE=ON`；SDK 在自定义位置时指定 `-Drealsense2_DIR=/path/to/lib/cmake/realsense2`。仅安装 `pyrealsense2` 不满足 C++ 构建要求。无原生 SDK 时可编译仿真和离线检查。

后续修改源码后：

```bash
cmake --build build -j4
# 全新编译：删除 build/ 后重新执行上述 cmake 配置与编译命令
```

### Python 环境（无需激活）

监控、相机及仿真脚本会自动选择已配置的解释器，无需 `source`。仿真会查找外部项目的 `.venv/` 或 `venv/`；其它环境可在各终端设置以下变量（替换为已有环境的路径），后续仍直接运行 `python3 apps/...`：

```bash
export G1_SIM_PYTHON=/path/to/env/bin/python3
export PYTHON_BIN=/path/to/env/bin/python3
```

当前 Claw/Jump 开发机的仿真 Python 为 `/home/lxf/miniconda3/envs/ddeploy/bin/python`。这两个应用使用项目自己的 `apps/simulation/motion_sim.py`；DWaQ/Parkour/Hybrid 的外部仿真仓库路径按实际位置填写。机器人固定依赖目录已准备好时无需设置上述变量。

### 离线检查、安装与打包

```bash
./g1 dwaq check
./g1 parkour check
./g1 hybrid check

cmake --install build            # 可选：生成 install/
(cd build && cpack -G TGZ)       # 可选：生成当前架构的安装压缩包
```

源码根目录的 `./g1` 使用 `build/`，安装目录的 `./g1` 使用 `install/bin/`。更新源码后重新编译；使用安装目录时还需重新安装。控制器更新后重启进程，网页更新后重启 monitor 并刷新浏览器。

## 2. MuJoCo 仿真与 F710

外部 `unitree_mujoco` 需包含 `simulate_python/unitree_mujoco.py` 和 G1 29DOF 场景及其依赖。

**终端一：启动仿真。** 将路径替换为实际仓库位置。

```bash
python3 apps/simulation/sim.py \
  --mujoco-root /path/to/unitree_mujoco --domain 1
```

**终端二：选择一个控制器。** F710 切到 XInput，MODE 灯熄灭；设备路径按实际情况替换。

```bash
./g1 joystick /dev/input/js0                 # 可先只读检查手柄

./g1 dwaq sim --joystick /dev/input/js0
# 或
./g1 parkour sim --joystick /dev/input/js0
# 或
./g1 hybrid sim --joystick /dev/input/js0
```

默认仿真域为 `1`、网卡为 `lo`；更换域号时，仿真、控制器和 monitor 都要同步修改，例如 `./g1 parkour sim --domain 2 --joystick /dev/input/js0`。

| F710 操作 | 功能 |
| --- | --- |
| 摇杆回中 → Start → X → 等待复位完成 → A | 使能仿真输出、复位并启动策略 |
| X → 等待复位完成 → A，不按 Start | 仅空跑计算目标，仿真机器人不跟随 |
| 左摇杆前后 / 右摇杆左右 | 速度 / 转向，无需按住 RB |
| Y | 速度清零，摇杆回中后可重新运动 |
| B | 停止并退出 |

DWaQ 还支持左摇杆左右横移。Parkour 仅支持前进和转向。

不用手柄时省略 `--joystick`：键盘 `9 → p → 等待复位完成 → r`；`w/s` 调前后速度、`q/e` 调转向、`x` 清零，DWaQ 另支持 `a/d` 横移。空格或 Ctrl+C 退出。

Parkour/Hybrid 在 MuJoCo reset 后保持策略运行和输出使能状态，刷新历史后自动继续，无需重新按 Start/X/A；仿真暂停后也可等待数据恢复。

常用仿真选项：

```bash
python3 apps/simulation/sim.py --mujoco-root /path/to/unitree_mujoco \
  --domain 1 --follow --depth-preview --terrain mixed
```

| 选项 | 功能 |
| --- | --- |
| `--follow` | 主视角跟随机器人 |
| `--depth-preview` | MuJoCo 窗口内显示深度预览 |
| `--terrain mixed` | 综合地形；也可用 `platforms`、`stones`、`gaps`、`stairs`、`hurdles` |
| `--no-depth` | 仅运行 DWaQ 时关闭深度采样；Parkour/Hybrid 不可使用 |
| `--window-backend x11\|wayland\|auto` | 窗口后端，默认 `x11` |

仿真启动器从源码运行，不包含在 `install/` 中。地形尺寸见 [terrain.json](apps/simulation/terrain.json)。

## 3. 实机运行

将示例 `eth0` 替换为连接控制板的实际网卡。实机使用 DDS 域 `0`，原配遥控器控制；F710 仅用于仿真。首次输出前按 [硬件说明](docs/HARDWARE.md) 检查模型、关节配置和现场保护。

```bash
./g1 interfaces         # 查看网卡与路由
./g1 read-only eth0     # 只读检查状态，不接管

./g1 dwaq real eth0
# 或
./g1 parkour real eth0
# 或
./g1 hybrid real eth0
```

启动时输出关闭。原配遥控器操作：

| 操作 | 功能 |
| --- | --- |
| X → 等待复位完成 → A，不按 Start | 空跑预览 |
| 摇杆回中 → Start → X → 等待复位完成 → A | 接管、复位并进入真实输出 |
| 左摇杆 / 右摇杆左右 | 速度 / 转向，无需按住 R1 |
| Select，或键盘空格/Ctrl+C | 停止并退出 |

Start 会接管并释放原运动服务；退出不会自动恢复官方运动模式。空跑后再按 Start 必须重新复位。仿真的 reset 自动恢复行为不适用于实机保护。

Parkour/Hybrid 自动在 C++ 控制器内采集 RealSense 深度，需相机及 `rt/secondary_imu` 在线。运行实机控制器前先关闭独立的相机预览服务。

## 4. 网页监控、相机预览与录制

### 关节、温度与 IMU 监控

另开终端运行。**仿真监控使用 Python 入口指定域 1；`./g1 monitor` 固定为实机域 0。**

```bash
# 仿真
PYTHON_BIN=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/monitor/joint_monitor.py \
  --domain 1 --interface lo --host 127.0.0.1 --port 8765

# 实机：同网段电脑访问时监听所有地址
./g1 monitor eth0 0.0.0.0 8765
```

打开 `http://127.0.0.1:8765/`，远程访问则将地址换成运行 monitor 的机器 IP。页面显示 29 个关节、双通道温度、实际/目标曲线和两路 IMU；勾选关节可绘图，支持暂停显示、搜索和角度单位切换。网页不发送运动命令。

监控解释器使用 `PYTHON_BIN`，仿真解释器使用 `G1_SIM_PYTHON`。本机 `.python-deps/cyclonedds` 扩展为 Python 3.12 编译，base 的 Python 3.13 无法加载它；出现 `No module named 'cyclonedds._clayer'` 时使用上面的 `ddeploy` 环境，无需重新安装依赖。机器人已配置固定依赖环境时仍由启动器自动选择解释器。

### 复用 policy 相机画面

保持 Parkour/Hybrid 控制器运行，monitor 中会出现深度画面，无需启动另一个相机进程，也无需先启动策略。默认裁剪后为 32×18，关闭裁剪为 64×36。

页面可独立开关裁剪、填洞、滤波、归一化并调整参数，支持灰度/伪彩色和像素读数；这些设置只作用于预览副本，不修改 policy 输入。默认本机 UDP 端口 `9871`。更换端口时两端保持一致：

```bash
G1_DEPTH_PREVIEW_PORT=9872 ./g1 parkour sim --joystick /dev/input/js0
G1_DEPTH_PREVIEW_PORT=9872 PYTHON_BIN=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/monitor/joint_monitor.py --domain 1 --interface lo
```

### CSV、深度数值与视频录制

| 入口 | 保存内容 |
| --- | --- |
| 页面顶部「开始新记录」 | 关节状态、双通道温度和 IMU，保存为 CSV |
| 深度区「开始深度录制」 | 当前处理结果的 float32 数值，无损压缩为 `.g1depth` |
| 勾选「同时保存 MP4」（默认开启） | 同步保存当前配色的 H.264 视频 |

深度录制可选 **5/10/15/20/25/30 FPS**，默认 5 FPS；低帧率、小裁剪区域、关闭视频可减小数据量。实际帧率受源帧率限制，页面会显示实录 FPS。录制参数在开始时固定；视频用于观看，数值分析使用 `.g1depth`。

点击停止后分别下载。默认写入运行 monitor 的机器 `~/logs/`；关闭或刷新网页仍继续录制，退出 monitor 时保存并结束。显示暂停和绘图选择不影响记录。视频需要 FFmpeg；无编码器时可关闭视频，仅录制数值。视频按所选帧率播放，真实时间以数值文件时间戳为准。

```bash
# 自定义记录目录
PYTHON_BIN=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/monitor/joint_monitor.py --domain 1 --interface lo --record-dir "$HOME/logs/test"
# 查看深度文件信息 / 导出 NumPy 数组
python3 apps/monitor/depth_recording.py /path/to/file.g1depth
python3 apps/monitor/depth_recording.py /path/to/file.g1depth --export /tmp/depth.npz
```

归一化开启时记录单位为 0～1；需要米制数据时，开始录制前关闭归一化。文件恢复、字段和格式见 [网页与录制说明](docs/WEB.md)。

### 独立 RealSense 检查与 RGB 预览

这组入口会打开相机，使用前退出实机 Parkour/Hybrid 控制器。

```bash
./build/g1_camera_check                       # C++ 相机只读检查；安装后为 ./bin/g1_camera_check
./g1 realsense --host 127.0.0.1 --port 8766    # 深度预览
./g1 realsense --host 127.0.0.1 --port 8766 --color  # 增加 RGB
./g1 realsense --mock --host 127.0.0.1 --port 8766   # 无相机的合成画面测试
```

打开 `http://127.0.0.1:8766/`。常用参数：`--serial 序列号`、`--profile 配置.json`、`--width/--height/--fps`、`--camera-mode instinct|legacy`、`--token 密码`。完整说明见 [Parkour 与相机](docs/PARKOUR.md)。

## 5. 配置与验证

模型、复位时间和硬件参数保存在各自 JSON，使用 `--config` 可选择其它配置：

| 配置 | 路径 |
| --- | --- |
| DWaQ | [g1_locomotion.json](apps/dwaq/config/g1_locomotion.json) |
| Parkour | [g1_parkour.json](apps/parkour/config/g1_parkour.json) |
| Hybrid | [g1_hybrid.json](apps/hybrid/config/g1_hybrid.json) |
| 相机预处理 | [realsense_parkour.json](apps/parkour/config/realsense_parkour.json) |

```bash
./g1 parkour sim --config /path/to/g1_parkour.json --joystick /dev/input/js0
./g1 parkour help
./g1 hybrid help
python3 apps/monitor/joint_monitor.py --help
python3 apps/realsense/realsense_web.py --help

# 无需机器人/相机；测试解释器需装有 NumPy、OpenCV，视频测试需 FFmpeg，C++ 测试需 g++
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

构建产物不跨架构通用。更多部署、硬件及实现细节见 [ROBOT_SETUP](docs/ROBOT_SETUP.md)、[HARDWARE](docs/HARDWARE.md)、[PARKOUR](docs/PARKOUR.md)、[WEB](docs/WEB.md)；模型来源见 [ORIGIN](ORIGIN.md)，历史记录见 [CHANGELOG](CHANGELOG.md)。

## 爬行指令

当前 claw 使用 V12-A99：`Mimic-Unitree-MoE-Crawl-Getup-Stand-V12`、`2026-12-16_18-49-57_g1_v12_balance_a/model_99.pt` 对应 ONNX，参考共 2355 帧，沿用保存的承重入口、动作初值及 0.32 s 动作渐入。源码和 `install` 安装包均同步为 A99，来源分别见 [源码 policy_source.json](apps/claw/models/policy_source.json) 和 `install/apps/claw/models/policy_source.json`。

源码与安装包各自读取本目录资源，可分别用 `./g1 claw check` 和 `./install/g1 claw check` 核对；只修改源码模型不会自动更新安装包。更新方法见 [MOTION.md](docs/MOTION.md)。

cd /home/lxf/code/g1_deploy
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python python3 apps/simulation/motion_sim.py --app claw --domain 1

./g1 claw sim --domain 1


## 跳跃指令

源码与安装包的 jump 均使用 C2 第 0 步校准版 `v2_c2_s42/trial/checkpoint/best_candidate/policy_motion.onnx`，配套 230 帧参考。来源见 [policy_source.json](apps/jump/models/policy_source.json)。来源元数据保留仿真候选标记，当前软件实机入口见下文「跳跃实机运行」，尚未完成真机动作验证。

**终端一** 在源码目录启动 MuJoCo。P 阶段用 MuJoCo 基座约束辅助复位。收到 R 的首个策略目标即解除约束，等待 J 和跳跃期间均无基座支撑。正常运行请省略 `--jump-hold-initial`。

```bash
cd /home/lxf/code/g1_deploy
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/simulation/motion_sim.py --app jump --domain 1
```

**终端二** 启动部署控制器。

```bash
cd /home/lxf/code/g1_deploy
./g1 jump sim --domain 1
```

自动测试可在终端一的命令末尾加 `--auto`。脚本会启动源码控制器，自动输入 9、P、R，进入第 11 帧保持 1.5 秒后输入一次 J。`--jump-wait 30` 将自动按键等待设为 30 秒，`--jump-wait 0` 在进入保持后立即输入 J。这是测试脚本的按键时间，手动控制器没有稳定等待条件。自动测试无需另开控制器。

## 运行顺序

爬行：`9 → p → 等待 Startup stability ready. → r`。默认 `startup.mode=compatible`，复位稳定后按原策略参考时钟和动作历史运行。启动甩臂和躯干动作仍需结合仿真表现评估，兼容模式本身不代表动作质量已经通过。具体说明见 [MOTION.md](docs/MOTION.md)。

跳跃在控制器终端按 **`9 → P → 等待复位完成 → R → 进入策略保持 → J`**，大小写均可。

1. `9` 使能输出，实机同时接管运动服务，`P` 做 3 秒关节复位。看到 `Target interpolation complete.` 后按 `R`。
2. C2 运行到静止段第 11 帧，持续闭环推理，显示 `Jump hold active. Press J to jump once.`。此时按 J 直接推进，或继续保持。J 不检查稳定时间、关节速度、IMU 姿态、基座线速度、足底载荷或 MuJoCo 就绪信号。
3. 在控制器终端按键盘 `J` 从第 12 帧继续，跳一次后闭环保持末帧。提前按 J 会被忽略，重复按 R 或 J 不会重播。空格退出。要从相同初姿重测，重启两端。

详见 [C2 仿真说明](docs/MOTION.md#jump-c2-部署框架-sim2sim)。

爬行启动模式和稳定门槛位于 [g1_claw.json](apps/claw/config/g1_claw.json) 的 `startup`。`takeover_seconds`、`max_takeover_seconds`、航向变换及 `command_max_*` 参数用于冻结参考实验。


## 跳跃实机运行

用 `./g1 jump read-only enp3s0 --observe-j` 可持续查看关节和 IMU 哪项未满足第 11 帧的稳定条件。把 `enp3s0` 换成实际网卡名，按 Ctrl+C 退出。此模式只读状态，不接管、不发电机指令，无法确认基座线速度或足底承重。

Jump 已取消来源资格和 P/R/J 仿真专用入口拦截，实机采用相同的人工按键流程。源码入口为 `./g1 jump real enp3s0`，安装版为 `./install/g1 jump real enp3s0`，网卡名按实际替换。程序启动时输出关闭，按 9 才接管。框架的关节限幅、状态检查、通信超时、倾角、温度及急停继续生效。来源标记保持记录用途，不阻止 Jump 启动。

机载 ARM64 电脑使用更新后的源码执行 `bash scripts/setup_robot.sh` 重新编译并安装。仿真在 P 阶段仍有基座约束，实机没有该约束。此次代码更新不代表已完成实机验证，限幅前 PD 请求超限也未因此消失。

## 更新到仓库
cd /home/lxf/code/g1_deploy

git status
git add .
git commit -m "Update G1 deployment"
git pull --rebase origin main
git push origin main
