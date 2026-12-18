# Claw 爬行与 Jump 跳跃部署

`apps/claw`、`apps/jump` 与 `apps/dwaq` 一样提供 `include/`、`src/`、`config/`、`models/` 和启动脚本。`claw` 沿用需求中的命名，实际运行 crawl 策略。共同的 DDS、键盘/手柄、异步推理、复位、预览、指令发布与停止流程在 `common/src/g1_motion_controller.cpp` 中，策略输入和动作转换分别在两个应用自己的 policy 头文件中。

## 模型与输入约定

| 应用 | 模型来源 | 推理约定 |
| --- | --- | --- |
| claw | V12-A99：`rl_sim_env/logs/mimic/Unitree_g1_29dof_crawl_stand_v12/2026-12-16_18-49-57_g1_v12_balance_a/exported/policy.onnx`，对应 `model_99.pt`，任务 `Mimic-Unitree-MoE-Crawl-Getup-Stand-V12` | 50 Hz，5×166 时间排列观测；参考关节角 + 每关节有界 tanh 残差；参考速度前馈；沿用保存的 V11 entry_profile |
| jump | C2 第 0 步校准版 `supermimic/logs/jump_pipeline/v2_c2_s42/trial/checkpoint/best_candidate/policy_motion.onnx` | 50 Hz，4 帧按观测项排列的传感器历史 + 10 个未来帧，`obs[1,1012]`、`time_step[1,1]`，合同目标范围和变化率限制、canonical action 历史 |

爬行按训练时的 float32 时钟预先采样完整“站立→下趴→爬行→起身→站立保持”，当前 V12-A99 共 2355 帧，约 47.1 s，参考与 V10/V11 相同。跳跃共 230 帧，从第 1 帧开始，未来帧和 `time_step` 在末帧钳制。动作结束后继续用末帧参考闭环推理。当前 C2 的 R 进入起始段，J 才启动跳跃，尚未开放连续跳跃。摇杆不改变这两种动作的速度或方向。

两种 rot6d 排列不同：爬行按列拼接，跳跃将前两列按行展平。LowState 需要 pelvis 的 WXYZ 四元数和机体坐标角速度。PD、默认姿态、策略关节顺序、DDS 映射、残差限制和参考数据均来自指定训练产物。爬行的 reset 姿态取参考首帧，观测偏置仍取训练 default pose，二者不能混用。

模型和控制参考已复制到本项目，C++ 推理不需要训练仓库。`models/provenance.json` 记录来源与 SHA-256；claw 的 `models/policy_source.json` 保存对应 ONNX 的导出元数据和任务名。`reference.bin` 为小端：8 字节 `G1REF001`、uint32 帧数、uint32 列数 72、逐帧 float32 数据。列顺序是 `q29, dq29, quat4, root_linear_velocity3, root_angular_velocity3, root_position3, phase1`。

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
./g1 claw check --check-steps 2363
./g1 jump check --check-steps 238
```

当前开发机的构建已配置为 `G1_BUILD_VISION=OFF`，SDK 和 yaml-cpp 安装在项目 `.deps/`，使用本机 ONNX Runtime 1.22。后续直接 `cmake --build build -j4`。`G1_BUILD_VISION` 默认仍为 ON，不影响原项目完整构建方式。

```bash
# 当前机器使用已有 ddeploy Python 的 NumPy/ONNX Runtime
/home/lxf/miniconda3/envs/ddeploy/bin/python -m unittest discover \
  -s tests -p test_motion_policies.py
```

测试独立构造 NumPy 观测、执行 Python ONNX Runtime，与两个 C++ 控制器逐步对比全部阶段和最终保持的观测、动作、位置目标与速度目标。离线检查不初始化 DDS。

需要单独重新导入 claw 模型时，在带 NumPy、PyYAML、PyTorch 的训练环境中执行：

```bash
/home/lxf/code/supermimic/.venv/bin/python scripts/import_motion_policies.py \
  --only-claw \
  --crawl-repo /home/lxf/code/rl_sim_env \
  --crawl-run /home/lxf/code/rl_sim_env/logs/mimic/Unitree_g1_29dof_crawl_stand_v12/2026-12-16_18-49-57_g1_v12_balance_a
```

`--only-claw` 会同时更新 ONNX、参考、控制参数和模型来源，保留当前 `startup` 参数。V11/V12 使用 `startup.mode=compatible`，并导入 checkpoint 保存的 `env.yaml.entry_profile`；其 PD 保持目标取 `profile.target`，实测稳定姿态取 `profile.pose`。`--only-jump --jump-pipeline ...` 用于单独更新 jump，两种单独导入选项互斥。

当前 jump 的独立导入命令如下。`--jump-pipeline` 同时支持 pipeline 根目录和精确的 checkpoint/snapshot 目录；下面会选择指定 best_candidate 自己的模型与配置，而不是其父目录的最新检查点。

```bash
/home/lxf/miniconda3/envs/ddeploy/bin/python scripts/import_motion_policies.py \
  --only-jump \
  --jump-pipeline /home/lxf/code/supermimic/logs/jump_pipeline/v2_c2_s42/trial/checkpoint/best_candidate
```

本次导入会同步参考、位置执行合同、3 ms 指令延迟，以及 `g1_rubber_hands_v1` 掌部碰撞配置和对应原生 MuJoCo 求解器设置。配置和来源记录保留 `diagnostic_training=true`、`training_mode=candidate_simulation_trial`、`hardware_ready=false`，控制器会在进入 DDS 实机接管前拒绝该候选的 real 输出。

导入命令只写入源码目录。本机已将 C2 同步至 `install/apps/jump`。两处 ONNX 与 `best_candidate` 的 SHA-256 均为 `102e532be5a6c658006529f515fbc2bcd4d2865e6ebd3d4de15b968921dcc2f1`，源码与安装版 238 步离线推理记录逐字节一致。独立 NumPy 对照中目标位置最大误差约 1.19e-7 rad。此前 B1 的结果保存在 `diagnostics/jump_b1_deployment.json`。

源码入口 `./g1 claw ...` 使用 `build/g1_claw` 和 `apps/claw`；安装入口 `./install/g1 claw ...` 使用 `install/bin/g1_claw` 和 `install/apps/claw`。模型导入仅更新源码资源，安装包需要另行同步模型、配置、来源记录及对应二进制。当前两套都已同步为 A99，其 ONNX SHA-256 为 `b5a189b208285c47aba76c611d1751ac2ad8a85bb66b8e6a998943ae80bfbe23`。分别运行两个入口的 `claw check --check-steps 2363` 可检查本地包；安装模拟器可使用源码 `motion_sim.py --config install/apps/claw/config/g1_claw.json` 搭配 `./install/g1 claw sim`。`--auto` 默认启动源码控制器，不能据此证明安装二进制已更新。

V10 接入检查：C++ 与 Python ONNX 对照覆盖 2363 步，目标位置最大绝对误差约 4.83e-7 rad；`diagnostics/claw_v10_deploy_dds.json` 记录完整 52.6 s 的 MuJoCo 3.3.2 DDS 闭环，控制器退出码 0、指令超时 0、TakingOver 步数 0，最终基座高度约 0.775 m。该记录确认部署流程跑通；动作质量与持续站立仍需按源任务的验收指标评估。

V11 接入检查：2363 步独立推理对照的目标位置最大误差约 4.62e-7 rad；动作初值、混合后的历史、P/R 复位重放及损坏 profile 拒绝回归通过。`diagnostics/claw_v11_deploy_dds.json` 记录修复后完整 52.6 s 的 DDS 仿真：自由双足承重检查和初始 HOLD 验收通过，控制器退出码 0，指令超时 0，初始最大目标单步变化约 0.0374 rad。但是最终基座高度约 0.119 m，末段站立未通过；不能将部署流程完成当作整段动作质量通过。汇总与备份位置见 `diagnostics/claw_v11_deployment.json`。

当前 V12-A99 检查：源码和安装版 2363 步推理轨迹逐字节一致，独立 NumPy 对照的目标位置最大误差约 4.49e-7 rad，损坏 profile 及复位回归通过。安装版控制器使用安装目录的配置和 A99 模型，在源码 MuJoCo 桥接器中完成 52.6 s DDS 仿真；退出码 0、指令超时 0、自由承重和初始 HOLD 检查通过，初始最大目标单步变化约 0.0258 rad，最终基座高度约 0.757 m。该检查确认模型版本和部署执行，尚未运行源任务的完整动作质量验收。记录见 `diagnostics/claw_a99_deployment.json`、`claw_a99_installed_dds.json`；实际安装资源路径见 `claw_a99_install_paths.log`。

## MuJoCo 与 DDS 闭环

这两个策略的训练机器人、碰撞几何、armature 和 PD 与默认 DWaQ 场景不同，使用专用仿真入口。场景机器人从配置中的 `simulation_model` 加载；训练仓库移动后用 `--model` 指定对应 URDF/MJCF（保留旁边的 meshes）。仿真依赖 NumPy、MuJoCo（需 MjSpec）、`cyclonedds` 和 `unitree_sdk2py`，解释器可由 `G1_SIM_PYTHON` 指定。MuJoCo 模型只在仿真使用，C++ 控制器不读这些绝对路径。

```bash
export G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python

# 终端一，爬行。C2 跳跃请使用下方专用指令。
python3 apps/simulation/motion_sim.py --app claw

# 终端二
./g1 claw sim
# claw：9 → p → 等待 Startup stability ready. → r；空格/Ctrl+C 退出。
# 手柄：Start → X → 等待 → A；B 退出。
./g1 claw sim --joystick /dev/input/js0
```

在控制器终端输入按键，`9` 使能输出，`p` 开始复位。claw 等待 `Startup stability ready.`，C2 jump 等待 `Target interpolation complete.`。提前按 R 会被拒绝，需就绪后再按一次。

仿真在首次收到复位指令前等待。当前 C2、旧版 jump 和没有 `entry_profile` 的 claw 在复位时使用 world–pelvis weld。V11 及后续使用承重入口的 claw 采用专用复位辅助，R 请求 0.5 秒辅助渐退，进入 `LoadedHold` 后检查自由双足稳定性。Running 全程辅助力为零。

### Jump C2 部署框架 sim2sim

终端一在源码目录运行 MuJoCo 桥接程序。

```bash
cd /home/lxf/code/g1_deploy
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 apps/simulation/motion_sim.py --app jump --domain 1
```

终端二在同一 DDS 域运行控制器。

```bash
cd /home/lxf/code/g1_deploy
./g1 jump sim --domain 1
```

**手动操作顺序为 `9 → P → 等待复位完成 → R → 进入策略保持 → J`**。所有按键都在控制器终端输入，字母大小写均可。

| 事件 | 实际动作 | 进入下一阶段的条件 |
| --- | --- | --- |
| 9、P | 从实测关节角插值复位，持续约 3 秒。仿真使用 world–pelvis weld，物理时钟继续走 | 出现 `Target interpolation complete.` 后按 R |
| R | 第一份策略结果到达时解除 weld。C2 每 20 ms 运行一次，第 1 到 11 帧用时约 0.20 秒，之后持续跟踪第 11 帧 | 出现 `Jump hold active. Press J to jump once.` 后可继续保持或按键盘 J |
| J | 下一次策略推理从第 12 帧继续，完成下蹲、起跳、落地和恢复 | 末帧持续闭环保持。R 和 J 均不会自动重播，按空格或 Ctrl+C 退出 |

提早输入的 R、J 不排队。J 只要求已进入第 11 帧保持且本次尚未跳跃，按键时不检查稳定性、摇杆中立或仿真就绪信号。手柄 A 对应 R，J 只用键盘。未按 9 时是无输出预览，预览无法验证双脚承重。按 9 后原预览失效，须从 P 重新开始。使用安装版时，终端一加 `--config install/apps/jump/config/g1_jump.json`，终端二用 `./install/g1 jump sim --domain 1`。同一域只运行一组仿真和控制器。要从标称初姿重测，请重启两端。

#### 为什么停在第 11 帧

C2 从索引 1 推理。索引 0 到 25 的参考姿态相同，策略还从十个间隔五帧的目标识别运动阶段。第 1 帧属于短暂启动过程，重复执行会前倒。把未来目标全替换成同一帧，动作会趋向末段姿态。为保留 C2 自身的反馈，等待时只固定参考窗口起点和 `time_step`。观测历史、IMU、关节状态、实际限幅后的上一动作、3 ms 指令延迟队列都连续更新。J 不重置策略。原始 C2 ONNX、参考、PD 参数、目标变化率、角度界限和执行器力矩上限保持不变。

`jump_policy_hold` 位于 `apps/jump/config/g1_jump.json`。导入脚本只对当前 C2 模型及配套动作哈希写入这套参数。换策略需重新验证静止段、反馈和落地。旧配置中的 `jump_sim_stance` 不再支持。其他未配置保持段的历史策略可能在 R 后直接运行，操作前请核对控制器显示的按键流程。

#### J 按键与保持诊断

仿真和实机均由键盘 J 推进保持中的策略。控制器不再将稳定时间、关节误差/速度、IMU 姿态/角速度、足底承重或基座线速度用作 J 的启动条件。MuJoCo 接收端也不再根据稳定性拒绝首个跳跃指令。程序仍按 P、R、J 顺序执行，同次复位只跳一次，提前按键不会排队。

`jump_policy_hold` 中的阈值继续用于仿真诊断和可选的 `--observe-j` 只读观测，诊断不改变电机目标，也不影响 J。报告中的 `stability_required_for_J=false` 表示已采用人工触发。

仿真记录关节误差、关节速度、骨盆姿态、角速度、线速度、双脚载荷及连续稳定时间。当前参考阈值仍为一般关节 0.02 rad、肩 roll 0.04 rad、关节与骨盆角速度 0.25 rad/s、姿态误差 0.02 rad、基座线速度 0.05 m/s、连续稳定 1 秒。`min_foot_load_n=null` 表示足底载荷仅记录，历史配置的正数阈值也只影响诊断结果。

P 阶段仍使用仿真基座约束，R 后基座自由运动。额外站立补偿保持关闭。实机没有这个仿真复位约束，两者的按键逻辑一致并不代表复位承重条件相同。`--jump-hold-initial` 保留为仿真对照选项。

#### 验证和复跳边界

运行下列检查可复核跳跃质量。需要同级 `supermimic/src` 中的评分函数，可用 `--supermimic` 指定仓库位置，`--viewer` 显示窗口。普通仿真无需加载评分函数。

```bash
G1_SIM_PYTHON=/home/lxf/miniconda3/envs/ddeploy/bin/python \
python3 scripts/verify_jump_stance.py --domain 1 --jump-wait 30 --output diagnostics/jump_wait30.json
```

原双脚承重判据下，MuJoCo 3.3.2 无窗口 DDS 的三次单跳均通过 19 项动作检查。源码版分别在就绪后立即触发和额外等待 30 秒，安装版额外等待 5 秒。另一次分阶段审计中，复位、进入策略和等待期间均无 PD 请求超限。J 后有 7 个关节出现限幅前 PD 请求超限，仿真实际执行器力矩均受限，`local_checks_passed=false`。记录在 `diagnostics/jump_rj/`。

复跳只做了离线探索，部署程序没有自动回切。末帧和第 11 帧的参考髋 pitch 相差约 19.6°，膝关节相差约 16.2°。直接回切会造成双脚短暂失载。后续应单独验证受限速的返回段、双脚承重和航向基准，保留策略历史和实际执行动作。沿途不能重置仿真状态或重新固定基座。只有回切后稳定且方向满足要求，才允许新的 J。

### Claw 启动模式

`apps/claw/config/g1_claw.json` 的 `startup` 保存部署参数。默认 `enabled=true, mode=compatible`，流程：

V11 另外要求保存的 `entry_profile`：P 后在复位辅助下等待操作者，报告 `Startup stability ready.`；R 请求辅助渐退，随后在零辅助的 `LoadedHold` 中验证双脚承重、基座与关节速度、实测姿态及航向，连续通过 0.1 s 后立即自动启动闭环策略，无需再按 R。不能要求操作者在被动承重的短暂窗口内手动启动，也不在自由承重后再等待 0.5 s。实测姿态与加载 PD 目标存在正常的负载误差，不能将二者混作同一稳定目标。推理以 `profile.action` 初始化上一动作，初始 HOLD 的前 16 个策略步按训练五次曲线从该动作渐入网络输出，历史记录实际混合动作；参考正常推进。该动作处理随 V11 一起训练，先前撤销的位置目标插值函数未恢复。V11 不支持冻结首帧实验；当前自由承重确认依赖仿真状态，硬件输出须另行标定，控制器会拒绝直接 real 控制。

```text
P：从实测关节角复位
→ 位置误差/关节速度/躯干角速度连续稳定 0.5 s
→ Startup stability ready.；按 R
→ 原策略 Step 推理、参考正常推进；首份有效结果切入 Running
```

兼容模式保留原始 ONNX 观测和动作历史、参考推进及参考速度前馈，不冻结参考，也不要求运动策略输出后再次静止收敛。稳定门槛只在 R 前检查。兼容模式恢复原来的执行链路，并不证明甩臂、下趴或长期站立质量已经改善。

此前版本恢复入口后的完整运行记录为 `diagnostics/claw_compatible_restored.json`：仿真 51.08 s、控制器正常退出、9514 个 Running 物理步、TakingOver 步数为 0、指令超时为 0，当时策略与参考 SHA-256 均未改变。末段基座高度约 0.076 m，说明该旧版长期站立质量未通过；该记录不是 V10 的验收结果。DDS 正常启动/退出和 jump 断连回归记录在 `diagnostics/claw_compatible_entry_dds_test.log`。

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

指令超过 500 ms 未更新或控制器停止时，仿真冻结当前物理状态、清除旧指令延迟队列，并继续显示窗口和发布 LowState，不再抛出 `LowCmd stale for over 500 ms` 后退出。恢复时重新启动控制器（若已退出），然后 `9 → p → 等待 → r`。C2 进入策略保持后由操作者按 J。旧会话的 Running 指令不能直接恢复执行。已经倒地时建议重启仿真，重新获得初始站立位置，`p` 只复位关节角。

`lo is not multicast-capable: disabling multicast` 是回环网卡的提示。`NV-GLX missing` 是图形环境提示；如果窗口已打开，需结合是否还有 GLFW/OpenGL 致命错误判断，不能据此将 LowCmd 超时归因于缺少其他界面。

以下命令自动启动源码控制器。claw 自动输入 9、P、R，C2 在第 11 帧保持指定时间后自动输入一次 J。

```bash
python3 apps/simulation/motion_sim.py --app claw --headless --auto \
  --output diagnostics/claw_dds.json
python3 apps/simulation/motion_sim.py --app jump --headless --auto \
  --output diagnostics/jump_dds.json
```

`--duration N` 限制包含复位的物理总秒数。当前 C2 的 `--auto` 省略此参数时，从 J 的第一份推进指令开始计满剩余 4.36 秒参考和 10 秒末帧保持。自动测试默认在第 11 帧保持 1.5 秒再发送 J，可用 `--jump-wait 30` 改为 30 秒，或用 `--jump-wait 0` 立即发送。这项时间仅安排自动按键，手动 J 无此等待。双端须使用相同的正数 DDS 域。自动运行记录控制器退出码、脚底承重、复位误差、实测角度和力矩统计。

## 实机与打包边界

运行 `./g1 jump read-only enp3s0 --observe-j` 可单独查看上述 C++ 关节与 IMU 检查，网卡名按实际替换。安装版用 `./install/g1 jump read-only enp3s0 --observe-j`。程序只订阅 LowState，每秒或稳定状态变化时输出结果，关节不达标时给出首个未通过的 DDS 编号和名称。按 Ctrl+C 退出。该模式不加载策略、不接管运动服务、不发布 LowCmd。`pose and IMU stable` 只说明测得的关节和 IMU 符合阈值，不能确认双脚承重、基座线速度或跳跃资格。

Jump 当前配置已包含 `hardware` 参数。Jump 来源标记与 P/R/J 模式不再阻止实机入口，`./g1 jump real enp3s0` 或 `./install/g1 jump real enp3s0` 启动后仍处于输出关闭状态，按 9 接管后执行 P、R、J。网卡名按实际替换。关节安全范围及执行合同一致性检查、目标限幅、通信超时、温度/倾角、状态完整性、遥控急停及重复控制器检测均继续生效。此次修改保留 Claw 的现有入口行为。

当前 jump 使用 `v2_c2_s42/trial/checkpoint/best_candidate`（step 0）。来源元数据仍标记为仿真候选，`hardware_ready=false`，这些来源字段保留用于追溯，不作为 Jump 入口条件。尚未进行真机动作验证，限幅前 PD 请求超限问题仍存在。以下旧 jump 的诊断记录仅描述当时版本。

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
