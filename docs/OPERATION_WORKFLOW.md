这份流程按当前 README 和启动脚本整理，以 Jump 为完整示例，同时说明 Claw、DWaQ、Parkour 和 Hybrid 的差异。

示例假设机器人源码位于 `~/g1_deploy`，DDS 网卡为 `enp3s0`。这两个值须按机器人实际目录和网卡替换。开发机路径使用 `/home/lxf/code/g1_deploy`，仿真 Python 使用 `/home/lxf/miniconda3/envs/ddeploy/bin/python`。

开发机启动监控时需要用 `PYTHON_BIN` 指定 `ddeploy`，启动仿真时用 `G1_SIM_PYTHON`。当前 base 的 Python 3.13 与项目中 Python 3.12 的 CycloneDDS 扩展不匹配，会报 `No module named 'cyclonedds._clayer'`。下文的仿真监控命令已经包含正确设置，无需激活 Conda 环境。机器人安装好固定依赖后可继续由启动器自动选择解释器，机器人上不套用开发机的绝对 Python 路径。

**1. 在机器人上安装和核对版本**

将更新后的源码放到机器人，退出正在运行的控制器后，在机器人终端执行。

```bash
cd ~/g1_deploy
bash scripts/setup_robot.sh
./install/g1 jump check
./install/g1 claw check
./install/g1 interfaces
```

安装脚本准备依赖、在机器人上编译并更新 `install/`。它不会执行机器人动作。`check` 仅运行离线推理。开发机 x86 编译产物不能直接作为机器人 ARM64 可执行文件使用。

源码入口 `./g1` 使用 `build/`。安装版 `./install/g1` 使用 `install/bin/` 和安装目录中的配置、模型。后续修改源码或模型后，执行重新编译及安装，随后重启相关程序。

```bash
cmake --build build -j4
cmake --install build
```

**2. 实机先开监控，开始记录后再做动作**

机器人终端一先运行监控。这个版本显式指定保存目录。

```bash
cd ~/g1_deploy
python3 install/apps/monitor/joint_monitor.py \
  --domain 0 --interface enp3s0 \
  --host 0.0.0.0 --port 8765 --rate 50 \
  --record-dir "$HOME/logs/real_jump"
```

也可用默认保存到 `~/logs/` 的快捷入口，两种监控启动方式选一种。

```bash
./install/g1 monitor enp3s0 0.0.0.0 8765
```

在电脑浏览器打开 `http://机器人IP:8765/`。`0.0.0.0` 是监听地址，访问时填写电脑可达的机器人真实 IP。DDS 网卡负责连接机器人控制板，浏览器连接的 IP 可以属于另一张网卡。

网页出现关节状态后，点击顶部「开始新记录」，确认记录帧数增加。仅启动监控不会自动创建 CSV。

机器人终端二启动 Jump 控制器。

```bash
cd ~/g1_deploy
./install/g1 jump real enp3s0
```

在控制器终端输入按键。

```text
9 → P → 等待 Target interpolation complete.
  → R → 出现 Jump hold active. → J
```

程序启动时输出关闭，9 接管，P 复位，R 进入策略并保持第 11 帧，J 推进单次跳跃。J 只支持键盘。原配遥控器 Start、X、A 分别对应 9、P、R，Select 对应停止。空格或 Ctrl+C 退出控制器。同次复位期间重复按 R、J 不会重播。

这些命令描述当前软件操作，真机动作尚未验证。仿真在 P 阶段的基座约束不适用于实机，已记录的限幅前 PD 请求超限也仍然存在。

其他应用使用各自入口，一次选择一个控制器。

| 应用 | 当前实机入口与区别 |
| --- | --- |
| DWaQ | `./install/g1 dwaq real enp3s0`，Start 接管、X 复位、A 启动行走 |
| Parkour | `./install/g1 parkour real enp3s0`，需要 RealSense 和辅助 IMU 在线 |
| Hybrid | `./install/g1 hybrid real enp3s0`，需要 RealSense 和辅助 IMU 在线 |
| Jump | 上述 P/R/J 流程 |
| Claw | 当前配置具有仿真承重入口 `entry_profile`，没有 `hardware` 段，代码仍拒绝实机控制。`claw check` 通过仅说明离线推理可运行 |

**3. 网页怎么看、怎么保存**

勾选关节可查看角度、速度、反馈力矩和两路温度曲线。角度、速度曲线中的虚线表示目标。Pelvis IMU 与 Torso IMU 分开显示，Torso 需要 `rt/secondary_imu` 消息。

建议记录覆盖复位、启动、整个动作和结束阶段。动作完成并退出控制器后，点击网页「停止记录」，等待保存完成，从文件下拉框选中记录，再点击「下载 CSV」。可以用 Excel 打开 CSV 查看全部时间序列。

点击「开始新记录」后，后端会立即创建本地 CSV 并持续写入。「停止记录」会排空队列并同步磁盘。即使不点击「下载 CSV」，本地文件也已经存在。保存目录不存在时会在开始记录时自动创建。

本地指运行 monitor 的机器。以上实机示例保存到机器人 `~/logs/real_jump/`，浏览器下载后电脑上另有一份。浏览器副本保存到浏览器选择的下载目录，不会自动写入开发机项目目录。

按本文命令执行时，文件位置如下。开发机的 `$HOME` 为 `/home/lxf`，机器人上的 `$HOME` 取实际登录用户的主目录。

| 记录内容 | 文件保存位置 |
| --- | --- |
| 开发机 Jump 仿真 CSV | `/home/lxf/logs/sim_jump/g1-monitor-*.csv` |
| 开发机 Claw 仿真 CSV，按下文改用 sim_claw 目录 | `/home/lxf/logs/sim_claw/g1-monitor-*.csv` |
| 开发机 Jump 仿真汇总 | `/home/lxf/logs/sim_jump/run_summary.json` |
| 机器人 Jump 实验 CSV | 机器人上的 `$HOME/logs/real_jump/g1-monitor-*.csv` |
| 未指定 `--record-dir` 时的 CSV | monitor 所在机器的 `$HOME/logs/g1-monitor-*.csv`，开发机对应 `/home/lxf/logs/g1-monitor-*.csv` |
| 浏览器下载的 CSV 副本 | 浏览器下载设置指定的目录 |

CSV 文件名形如 `g1-monitor-20261219T080000Z-a1b2c3d4.csv`，其中时间使用 UTC，每次开始新记录都会创建新文件。上表中的 `*` 表示各次记录的时间和编号。

```bash
ls -lh "$HOME/logs/real_jump"
```

开发机查看仿真 CSV 时使用以下命令。

```bash
ls -lht /home/lxf/logs/sim_jump/g1-monitor-*.csv
```

还可以在 monitor 正在运行时查询实际保存目录、当前文件名、已写入行数和历史文件列表。

```bash
curl --fail --silent http://127.0.0.1:8765/api/recordings | python3 -m json.tool
```

返回的 `directory` 是后端绝对保存目录，`filename` 是本次文件名，`rows` 是已写入行数。只有开始过记录后才会有文件，启动网页本身不会产生实验数据。

网页暂停显示、切换角度单位、取消勾选关节均不影响记录，CSV 始终包含全部 29 个关节。关闭或刷新浏览器也不会停止后台记录。正常 Ctrl+C 退出 monitor 会停止并保存记录，但不会停止另一个终端的控制器。

CSV 默认最高采样频率为 50 Hz，包含以下数据。

| 内容 | 含义 |
| --- | --- |
| q、dq | 实测角度和速度，单位 rad、rad/s |
| tau | `LowState.tau_est` 反馈力矩，单位 Nm |
| temperature 0/1 | 电机两路温度，单位 ℃ |
| q_target、dq_target、error | 部署目标及跟踪误差，目标不可用时留空 |
| kp、kd | 目标携带的 PD 增益 |
| output_enabled、dry_run | 本部署控制器的输出和空跑状态 |
| Pelvis/Torso IMU | 可用的姿态、角速度、加速度及辅助 IMU 新鲜度 |

`q_target` 是部署处理后的目标，不能当成未限幅的网络 action。网页切成度数时，CSV 仍保存 rad。`monitor_time_s` 是监控程序运行的墙钟时长，不能当 MuJoCo 物理时间。Enable 也不能用来判断机器人电源或官方服务状态。

**4. 开发机仿真同时记录 CSV**

Claw/Jump 使用项目自己的 `motion_sim.py`。以下三个终端均在开发机源码根目录运行，域号统一为 1。

终端一启动 Jump MuJoCo，并指定运行汇总文件。

```bash
cd /home/lxf/code/g1_deploy
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/simulation/motion_sim.py \
  --app jump --domain 1 \
  --output "$HOME/logs/sim_jump/run_summary.json"
```

终端二启动监控。保留下面的 `PYTHON_BIN`，避免使用 base 的 Python 3.13 加载 Python 3.12 扩展。

```bash
cd /home/lxf/code/g1_deploy
PYTHON_BIN=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/monitor/joint_monitor.py \
  --domain 1 --interface lo \
  --host 127.0.0.1 --port 8765 --rate 50 \
  --record-dir "$HOME/logs/sim_jump"
```

打开 `http://127.0.0.1:8765/`，点击「开始新记录」，再在终端三启动控制器。

```bash
cd /home/lxf/code/g1_deploy
./g1 jump sim --domain 1
```

按 `9 → P → 等待复位完成 → R → 出现 Jump hold active. → J`。记录操作与实机网页相同，CSV 此时保存在开发机 `~/logs/sim_jump/`。

本机完整路径为 `/home/lxf/logs/sim_jump/`。使用这条命令后，记录文件保存在项目目录之外；在 `/home/lxf/code/g1_deploy/` 中寻找 CSV 不会找到这份记录。

动作结束后，退出控制器并停止网页记录，最后关闭 MuJoCo 窗口，让仿真正常结束并写出 `run_summary.json`。这个 JSON 是运行汇总，逐时刻曲线保存在网页 CSV。重复试验应更换汇总文件名或保存目录，避免覆盖汇总。

爬行仿真将终端一的 `--app jump` 改成 `--app claw`，终端三改成 `./g1 claw sim --domain 1`。建议目录改成 `~/logs/sim_claw/`。Claw 按 `9 → P → 等待 Startup stability ready. → R`，没有 J。

不要用 `./g1 monitor lo` 监控域 1 仿真，该快捷入口固定域 0。手动仿真需要单独开控制器，添加 `--auto` 的仿真则自行启动控制器，二者选一种。

**5. 仿真力矩和关节限幅审计**

当前 Claw/Jump 桥接器只发布关节 q/dq、Pelvis 四元数和角速度，没有填入仿真 `tau_est`、温度、线加速度，也未发布 Torso IMU。CSV 中对应字段可能为默认零或空值，不能用这些零值判断仿真执行力矩、温升或加速度。

需要统计关节目标、实测位置和力矩范围时，单独运行物理步审计。

```bash
cd /home/lxf/code/g1_deploy
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 scripts/audit_motion_limits.py \
  --app jump --domain 101 \
  --output diagnostics/jump_limits_run01.json
```

Claw 将 `--app jump` 改成 `--app claw`，输出名改成 `diagnostics/claw_limits_run01.json`。脚本会自行启动无窗口仿真和源码控制器、完成自动操作，不需要另外打开控制器或按键。同一个域不能再开另一组控制程序。

审计按配置的物理周期采样，分别统计目标位置、实测位置、限幅前 PD 请求、MuJoCo 实际施加力矩，以及超限累计时间与最长连续时间。它生成统计报告，没有保存每个物理步的完整时间序列。

| 示例输出 | 用途 |
| --- | --- |
| `diagnostics/jump_limits_run01.json` | 分阶段逐关节范围和力矩统计 |
| `diagnostics/jump_limits_run01_dds.json` | 仿真运行汇总 |
| `diagnostics/jump_limits_run01_dds.controller.log` | 自动控制器日志 |

普通 50 Hz 网页 CSV 无法保证捕获跳跃中的毫秒级峰值，限幅统计以物理步审计为准。

**6. 没有浏览器时也能控制记录**

先启动 monitor，再在同一机器的另一终端执行以下命令。它们只控制 CSV 记录，不启动机器人动作。

```bash
# 开始记录
curl -X POST http://127.0.0.1:8765/api/recordings/start \
  -H 'Content-Type: application/json' -d '{}'

# 停止并保存
curl -X POST http://127.0.0.1:8765/api/recordings/stop \
  -H 'Content-Type: application/json' -d '{}'

# 查看保存目录、记录帧数、错误和文件列表
curl http://127.0.0.1:8765/api/recordings
```

**7. 深度画面的记录范围**

Parkour/Hybrid 的 monitor 可以复用控制器提供的深度画面。在深度区点击「开始深度录制」，可选择同时保存 MP4。数值文件为 `.g1depth`，保存在同一记录目录。需要米制深度时，在开始记录前关闭归一化。当前 Claw/Jump 流程没有相机输入，关节 CSV 也不会生成 MuJoCo 场景视频。

详细字段和深度文件格式见 [WEB.md](WEB.md)，参考动作入口见 [MOTION.md](MOTION.md)。
