# Jump位置控制合同

当前部署模型为 C2 第 0 步校准版 `v2_c2_s42/trial/checkpoint/best_candidate/policy_motion.onnx`。合同 SHA-256 为 `dc698994f5db7693c571e490fc034d6aac479e4c591364146b85ea42401db0ef`。源码和安装目录同步使用该图及配套参考。模型来源记录保留 `candidate_simulation_trial`、`hardware_ready=false` 和诊断训练标记，这些来源标记不再拦截 Jump 实机入口。[C2 仿真复位](MOTION.md#jump-c2-部署框架-sim2sim) 使用带基座约束的普通位置复位。R 的第一份策略指令解除约束，C2 持续跟踪第 11 帧，由键盘 J 请求后续轨迹，保持诊断不阻止 J。脚底载荷仅供记录。执行合同贯穿 P、R、J。

## 位置控制合同（新版跳跃）

新版跳跃检查点须在`robot_profile.execution_contract`保存
`g1_position_execution_v1`合同，并记录匹配的`execution_contract_sha256`及
`command_processing="safe_box_then_rate_canonical_v1"`。
合同定义具名关节顺序、PD参数、执行器上限、机械/安全状态/安全目标范围、目标变化率、
动作缩放与偏置、控制和物理周期以及命令延迟。动作偏置`action_offset`与实际复位姿态
`initial_joint_pos`可以不同，导入时分别保留。

导入程序默认拒绝没有合同的旧jump检查点。若只为旧策略诊断回放，须显式传入
`--allow-legacy-diagnostic-jump`；这不会给旧检查点补上保护或升级验收资格。
现有旧模型及配置不会被自动改写。旧jump在实机控制入口被拒绝，只读遥测不受影响。

新合同的动作处理顺序为：位置目标转换、逐关节安全范围限制、以控制周期限制目标变化率，
最后重新编码为canonical action写入策略历史。Python、ONNX和C++须使用相同处理。
同一上一目标上的重复处理保持幂等。C++验证canonical合同JSON的SHA-256，并核对PD、
动作映射与时序；仿真另核对模型关节范围。接收到违反合同的目标时仿真拒绝命令，
不会偷偷执行另一套裁剪。

目标合法不保证实际角度或PD请求力矩合法。`motion_sim.py`按物理步另记录实际安全范围
和step前PD需求；最终执行器力矩限幅继续保留。`audit_motion_limits.py`分别输出请求超限
累计时长、最长连续时长、实际力矩处于上限的累计/最长连续时长。implicit积分下，step前
请求力矩与最终执行器力矩仍是不同量。DDS审计没有未投影的策略输出，不会伪造投影前后统计。

新jump实机入口仍要求经过标定的`hardware`配置，其安全边界须与合同状态范围相符，
目标范围不能超出硬件边界。合同通过和软件测试通过均不等于动作跟踪或真机验收通过。

