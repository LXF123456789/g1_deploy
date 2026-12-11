# Claw 爬行与 Jump 跳跃部署

`apps/claw`、`apps/jump` 与 `apps/dwaq` 一样提供 `include/`、`src/`、`config/`、`models/` 和启动脚本。`claw` 沿用需求中的命名，实际运行 crawl 策略。共同的 DDS、键盘/手柄、异步推理、复位、预览、指令发布与停止流程在 `common/src/g1_motion_controller.cpp` 中，策略输入和动作转换分别在两个应用自己的 policy 头文件中。

## 模型与输入约定

| 应用 | 模型来源 | 推理约定 |
| --- | --- | --- |
| claw | `rl_sim_env/logs/mimic/Unitree_g1_29dof_crawl_support_v8/2026-12-05_16-05-12_g1_support_v8/exported/policy.onnx`，对应 `model_9999.pt` | 50 Hz，5×166 时间排列观测；参考关节角 + 每关节有界 tanh 残差；参考速度前馈 |
| jump | `supermimic/logs/jump_pipeline/jump_1m_v2_pad_guarded_v1/checkpoint/policy_motion.onnx` | 50 Hz，4 帧按观测项排列的传感器历史 + 10 个未来帧；`obs[1,1012]`、`time_step[1,1]`；缩放为 `0.25 * effort_limit / stiffness` |

爬行按训练时的 float32 时钟预先采样完整“站立→下趴→爬行→起身→站立保持”，共 2279 帧。跳跃共 233 帧，从第 1 帧开始，未来帧和 `time_step` 在末帧钳制。动作结束后继续用末帧参考闭环推理；需要再次 `p → 等待 → r` 才会重播。摇杆不改变这两种动作的速度或方向。

两种 rot6d 排列不同：爬行按列拼接，跳跃将前两列按行展平。LowState 需要 pelvis 的 WXYZ 四元数和机体坐标角速度。PD、默认姿态、策略关节顺序、DDS 映射、残差限制和参考数据均来自指定训练产物。爬行的 reset 姿态取参考首帧，观测偏置仍取训练 default pose，二者不能混用。

模型和控制参考已复制到本项目，C++ 推理不需要训练仓库。`models/provenance.json` 记录来源与 SHA-256。`reference.bin` 为小端：8 字节 `G1REF001`、uint32 帧数、uint32 列数 72、逐帧 float32 数据。列顺序是 `q29, dq29, quat4, root_linear_velocity3, root_angular_velocity3, root_position3, phase1`。

## 编译与离线验证

已有完整依赖时按项目原有方法编译即可。无 OpenCV/RealSense 的开发机可关闭视觉应用：

```bash
cmake -S . -B build -DG1_BUILD_VISION=OFF \
  -DONNXRUNTIME_ROOT=/path/to/native/onnxruntime \
  -Dunitree_sdk2_DIR=/path/to/unitree-sdk2/lib/cmake/unitree_sdk2 \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build -j4
./g1 claw check
./g1 jump check
./g1 claw check --check-steps 2300
./g1 jump check --check-steps 250
```

当前开发机的构建已配置为 `G1_BUILD_VISION=OFF`，SDK 和 yaml-cpp 安装在项目 `.deps/`，使用本机 ONNX Runtime 1.22。后续直接 `cmake --build build -j4`。`G1_BUILD_VISION` 默认仍为 ON，不影响原项目完整构建方式。

```bash
# 当前机器使用已有 ddeploy Python 的 NumPy/ONNX Runtime
/home/lxf/miniconda3/envs/ddeploy/bin/python -m unittest discover \
  -s tests -p test_motion_policies.py
```

测试独立构造 NumPy 观测、执行 Python ONNX Runtime，与两个 C++ 控制器逐步对比全部阶段和最终保持的观测、动作、位置目标与速度目标。离线检查不初始化 DDS。

需要重新导入模型时，在带 NumPy、PyYAML、PyTorch 的训练环境中执行：

```bash
/home/lxf/code/supermimic/.venv/bin/python scripts/import_motion_policies.py
# 可用 --crawl-repo、--crawl-run、--jump-pipeline 指定其他位置。
```

## MuJoCo 与 DDS 闭环

这两个策略的训练机器人、碰撞几何、armature 和 PD 与默认 DWaQ 场景不同，使用专用仿真入口。场景机器人从配置中的 `simulation_model` 加载；训练仓库移动后用 `--model` 指定对应 URDF/MJCF（保留旁边的 meshes）。仿真依赖 NumPy、MuJoCo（需 MjSpec）、`cyclonedds` 和 `unitree_sdk2py`，解释器可由 `G1_SIM_PYTHON` 指定。MuJoCo 模型只在仿真使用，C++ 控制器不读这些绝对路径。

```bash
export G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python

# 终端一，爬行；跳跃将 --app 改为 jump
python3 apps/simulation/motion_sim.py --app claw

# 终端二
./g1 claw sim
# claw：9 → p → 等待 Startup stability ready. → r；空格/Ctrl+C 退出。
# 手柄：Start → X → 等待 → A；B 退出。
./g1 claw sim --joystick /dev/input/js0
```

只需要 MuJoCo 窗口和控制器终端，不需要额外开启监控或其他界面。按键必须在控制器终端输入：`9` 只使能输出；`p` 开始复位。claw 等待 `Startup stability ready.` 后按 `r`；jump 仍等待 `Target interpolation complete` 后按 `r`。claw 提前按 R 会被拒绝，需要稳定后再按一次。

仿真在等待指令时不推进物理；复位和等待 `r` 期间用 world–pelvis weld 提供机身支撑。默认 claw 兼容模式和 jump 均在首份有效策略结果到达后进入 Running，解除支撑。claw 的显式实验模式才使用 TakingOver，在参考首帧冻结期间保留 weld。weld 只有开关，不做支撑比例插值；Running 全程辅助力为零。这项仿真支撑不能代表真机承重下的接管表现。

### Claw 启动模式

`apps/claw/config/g1_claw.json` 的 `startup` 保存部署参数。默认 `enabled=true, mode=compatible`，流程：

```text
P：从实测关节角复位
→ 位置误差/关节速度/躯干角速度连续稳定 0.5 s
→ Startup stability ready.；按 R
→ 原 v8 Step 推理、参考正常推进；首份有效结果切入 Running
```

兼容模式保留原始 ONNX 观测和动作历史、参考推进及参考速度前馈，不冻结参考，也不要求运动策略输出后再次静止收敛。稳定门槛只在 R 前检查。兼容模式恢复原来的执行链路，并不证明甩臂、下趴或长期站立质量已经改善。

恢复后的完整运行记录为 `diagnostics/claw_compatible_restored.json`：仿真 51.08 s、控制器正常退出、9514 个 Running 物理步、TakingOver 步数为 0、指令超时为 0，策略与参考 SHA-256 均未改变。末段基座高度约 0.076 m，说明长期站立质量仍未通过；不能把参考执行完成当作动作质量通过。DDS 正常启动/退出和 jump 断连回归记录在 `diagnostics/claw_compatible_entry_dds_test.log`。

`mode` 缺省时按 `compatible` 处理；`enabled=false` 可用于原始无额外稳定等待的入口对照。以下描述仅适用于显式选择 `mode=frozen_reference` 的实验路径，当前策略未通过该实验的动作质量验收，不用于默认运行。

冻结参考实验中，v8 在 1 s 渐入候选参数下未通过接管末端检查；会保持参考暂停、最多等待 6 s，随后报告 `Claw takeover rejected` 并停止。这正是此前默认入口无法执行的原因。该流程现在必须显式选择，兼容模式不会触发此检查。

```text
P：从实测关节角复位
→ 进入保持，位置误差/关节速度/躯干角速度连续满足门槛
→ Startup stability ready.；按 R
→ TakingOver：固定参考首帧，持续闭环推理，渐入策略
→ 渐入完成，发布命令追上目标，且实测姿态/速度再次连续稳定
→ 下一份推理确认参考推进；Running，释放仿真支撑
```

仿真候选值：渐入 1.0 s、连续稳定 0.5 s、每关节最大位置误差 0.10 rad、每关节最大速度 0.20 rad/s、躯干角速度模长 0.20 rad/s。复位后的检查比较实测姿态与复位目标；接管末端检查比较实测姿态与实际发布的策略目标，继续采用上述速度门槛与稳定时间。任一门槛不满足即清零。`max_takeover_seconds=6.0` 限制等待时间，从首份策略结果到达开始计时；超时停止且不会推进参考。输出关闭的 dry preview 允许跳过实测稳定门槛，因为预览不会驱动机器人到复位姿态。

渐入采用五次曲线，首尾一阶/二阶导数为零。参考冻结时不发送参考运动速度，渐入位置的导数计入速度前馈；复位也提供插值速度。位置步长触发限速时，按实际执行的步长比例缩小已有速度前馈，再限制前馈变化率；不能把策略残差的位置跳变直接除以控制步长作为速度前馈，否则会额外注入大幅 PD 力矩。历史只在每次 R 激活时清理一次，随后连续更新。上一动作通过 claw 的 tanh 残差逆映射从上一周期实际发布的位置目标恢复，覆盖渐入、命令限速与硬件目标裁剪的影响；若发布目标滞后到参考残差包络之外，反馈会饱和到动作范围，无法精确重构超出包络的目标。航向对齐只在该次激活首帧计算固定 yaw 坐标变换，保留实测 roll/pitch 与机体系角速度，不命令机器人旋转到参考世界航向。

`command_max_velocity_rad_s` 和 `command_max_acceleration_rad_s2` 均为 **29 项 DDS 电机顺序**，作用于复位、接管及后续运动。当前候选：位置命令变化速度通常 3 rad/s，膝关节 4 rad/s、腰部 2 rad/s；速度前馈变化率通常 15 rad/s²，膝关节 20、腰部 10。前者限制相邻发布目标的位置增量；后者限制 `LowCmd.dq` 的增量，并不承诺位置命令有限差分的加速度受同一上限约束。限速采用控制周期上限计时，控制线程偶发迟到不会允许更大位置跳变。这些参数尚未实机标定，限速对整段动作的影响也须在零辅助力 Running 段评估。

重新导入 claw 模型时，导入脚本会保留已有 `startup` 部署参数。只需重启进程即可读取 JSON；修改 C++ 后需重新编译。对照旧入口时可复制一份 JSON，将副本的 `startup.enabled` 设为 false，并将模型和参考路径设为绝对路径，然后使用 `--config` 指定副本；不要覆盖原始轨迹。

同版本 MuJoCo 对照工具：

```bash
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 scripts/compare_claw_startup.py --domain 113 \
  --output diagnostics/claw_startup_comparison_final/comparison.json
```

该工具记录原/新入口的策略与参考哈希、MuJoCo 版本、首包位置跳变、首秒手臂速度及解除支撑后的指标；控制器拒绝接管时保留拒绝结果。`running_started=false` 表示没有进入零辅助力的运动验收阶段。此前未加末端稳定检查的试验（`claw_startup_comparison_v2`）显示首包跳变从约 0.438 rad 降至 0，但释放后失稳，因此不能作为成功案例。1.0、0.25、0.1 s 承重接管的临时对照也未通过，报告在 `diagnostics/claw_startup_ablation/`。完整约 52 s 旧候选闭环记录 `diagnostics/claw_takeover_limits.json` 同样未通过末段站立；这些失败报告用于定位退化，不改变 v8 原始数据。

最终对照 `diagnostics/claw_startup_comparison_final/comparison.json` 使用相同策略/参考哈希、MuJoCo 3.3.2 和 0.005 s 物理步长：旧入口首包最大目标跳变 0.4380 rad；新入口为 0，接管持续 1200 个物理步后被实测稳定门槛拒绝，未出现 Running。`diagnostics/claw_takeover_gated_test.log` 记录实际 DDS 回归，确认拒绝后控制器停止、仿真暂停且没有释放支撑。

LowCmd 的仿真专用 reserve 字段携带应用标识、Preparing/Running/Stopped 状态与会话编号；仿真会忽略其他应用或旧版本控制器的无标识指令，因此修改后必须重新编译并重启控制器。指令中的 `dq` 用于爬行前馈；按各训练关节力矩上限限幅，并对 jump 加入配置中的 3 个物理步指令延迟。

指令超过 500 ms 未更新或控制器停止时，仿真冻结当前物理状态、清除旧指令延迟队列，并继续显示窗口和发布 LowState，不再抛出 `LowCmd stale for over 500 ms` 后退出。恢复时重新启动控制器（若已退出），然后 `9 → p → 等待 → r`；同一旧会话的 Running 指令不能直接恢复执行。已经倒地时建议重启仿真，重新获得初始站立位置，`p` 只复位关节角。

`lo is not multicast-capable: disabling multicast` 是回环网卡的提示。`NV-GLX missing` 是图形环境提示；如果窗口已打开，需结合是否还有 GLFW/OpenGL 致命错误判断，不能据此将 LowCmd 超时归因于缺少其他界面。

自动启动同一个 C++ 控制器并通过标准输入完成 `9/p/r`，无需窗口或手柄：

```bash
python3 apps/simulation/motion_sim.py --app claw --headless --auto \
  --output diagnostics/claw_dds.json
python3 apps/simulation/motion_sim.py --app jump --headless --auto \
  --output diagnostics/jump_dds.json
```

`--duration N` 限制物理秒数；自动模式默认覆盖完整参考与保持。`--domain` 默认 1，必须大于 0，控制器与仿真须同域。输出记录收到的指令数、策略是否启动、退出码、状态有限性、根节点高度与位移；这是部署集成检查，不能代替训练仓库的动作质量验收。

## 实机与打包边界

当前完成仿真/离线部署框架。默认 JSON 未填入已标定的 `hardware` 参数，`real` 会在创建 DDS 连接和接管运动服务前报错。只读接口可用 `./g1 claw read-only 网卡` / `./g1 jump read-only 网卡`。后续接实机需要标定初始姿态、关节边界、PD/力矩约束和动作期间姿态保护；现有 DWaQ 的站立倾角阈值不适合直接用于完整下趴动作。

指定 jump 训练目录的 `checkpoint/selection.json` 中 `best_accepted_checkpoint` 为空，已有 native 评估未通过稳定落地验收。本部署使用 `checkpoint/policy_motion.onnx`，不擅自替换为 `best_candidate`。框架和推理链路通过，不代表已经稳定完成 1 米跳跃或可直接实机执行。

修正准备阶段提前释放机身的问题后，跳跃约 9.66 秒的无窗口 DDS 闭环正常退出；准备阶段机身高度约 0.78797–0.78817 m，未提前倒下，首帧策略到达后解除支撑。策略执行后的稳定落地仍未通过验收。此前 claw 约 50.58 秒和 jump 约 9.66 秒的旧诊断包含启动准备问题，不能仅凭这些倒地结果判定模型本身的效果。

另用原爬行仓库的 Python/PyTorch runner、同一 `model_9999.pt`、关闭传感器/执行器延迟运行完整参考，原框架报告 `roundtrip_stability_passed=false`、`long_hold_quality_passed=false`，约 33.68 秒触发 `hold_height_drift`。该原框架结果说明长期保持也有问题，但不能认定部署物理结果与训练完全等价。

本机诊断保存在 `diagnostics/claw_dds.json`、`diagnostics/jump_dds.json`、`diagnostics/claw_source_baseline/summary.json`，该目录不纳入 Git。

启动修复后的完整闭环诊断为 `diagnostics/jump_startup_fixed.json`（约 9.66 秒）、`diagnostics/claw_startup_fixed.json`（约 50.58 秒），均正常退出且没有指令超时。`diagnostics/jump_window_startup_fixed.json` 记录 DISPLAY=:1 下有窗口启动验证。手动等待、控制器断连和重启恢复的 DDS 回归记录为 `diagnostics/motion_manual_lifecycle_test.log`。回归测试命令：

```bash
/home/lxf/miniconda3/envs/ddeploy/bin/python -m unittest discover \
  -s tests -p test_motion_sim_startup.py

# 实际使用 lo 网卡，需允许 DDS 网络访问；使用专用测试域 95。
G1_TEST_DDS=1 /home/lxf/miniconda3/envs/ddeploy/bin/python -m unittest discover \
  -s tests -p test_motion_dds_lifecycle.py
```

```bash
cmake --install build
./install/g1 claw check
./install/g1 jump check
```

安装包包含两个可执行程序、模型、参考、配置和启动器；与现有设计一致，仿真入口从源码运行。
