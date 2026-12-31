# MEGADance-G1 · V6

从音乐和舞种生成 Unitree G1 的 29 自由度舞蹈，也可以从人体关节或已有 G1 动作开始。项目调用 [MEGADance](https://github.com/XulongT/MEGADance) 的预训练模型，在重定向后做两类处理。

- **动作修正**　改善突变、落脚和支撑，处理高踢、跳跃、转身及局部碰撞风险。用一次 GRIT 试跑修正部分走偏与跟踪损失。
- **表现力增强**　保留原音乐时间轴，按部位增强肩肘、胸腰与步伐。在双脚长时间着地、腿部动作偏弱时，结合音乐起音和上身转折择机补步。

**建议先试** 鼓点清楚的 20–30 秒片段、`Hiphop` 或 `Jazz`、自然增强 `natural`。默认运行 `full` 仿真。仿真通过只说明指定模型和工况下未触发筛查项，不能据此直接部署真机。

[安装与复现](docs/setup.md) · [处理原理与筛查标准](docs/method.md) · [来源与使用限制](NOTICE.md)

## 先在 CPU 上跑通

Linux x86-64，Python 3.11。以下命令均在包含本 README 的目录执行。此例用代码生成一段四秒的摆臂动作，检查基础修正和 BVH 导出，不需要音乐、模型权重、GPU 或 GRIT。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m examples.make_sample
.venv/bin/python -m g1_motion inputs/sample outputs/basic --bvh-only
```

预期得到 `outputs/basic/motion.bvh`，30 Hz、120 帧。示例输入只创建一次，复跑可复用 `inputs/sample`。每次导出指定新的输出目录，避免覆盖历史结果。

## 从音乐生成并查看效果

先按[安装说明](docs/setup.md)配置仿真和生成环境，准备有使用权的 `inputs/song.wav`。以下命令对同一段音乐分别生成两种舞蹈，并用相同原动作对照 V5 默认和 V6 自然增强。

```bash
.venv/bin/python -m g1_motion inputs/song.wav outputs/song \
  --generator-python .venv-mega/bin/python --megadance ../MEGADance \
  --genres Hiphop Jazz --expression natural --suite full --compare
```

先看 `outputs/song/Hiphop/execution.mp4`。左右分别是 V5 对照和 V6 本次配置在 GRIT + MuJoCo 中的执行轨迹。`reference.mp4` 同步显示目标姿态，适合对照控制器没有跟足的动作。只跑 V6 时去掉 `--compare`，单版 `preview.mp4` 显示参考动作。

## 可选设置

| 参数 | 默认值 | 其他选项和作用 |
| --- | --- | --- |
| `--genres` | `Hiphop` | 仅 WAV 可用，可一次指定多个舞种，区分大小写。每个舞种单独输出 |
| `--expression` | `natural` 自然增强 | `off` 关闭主动增强，仍做基础修正。`bold` 加大已有摆臂及有支撑余量的点步，补步时机相同 |
| `--turning` | `preserve` 保留连贯转身 | `limit` 限制朝向在正面附近。两档都处理突然折返 |
| `--jumping` | `remove` 去主动腾跳 | `reduce` 减弱，`preserve` 保留可识别的短跳 |
| `--high-kick` | `auto` 轻修高踢 | `reduce` 加强平滑，`preserve` 跳过高踢专项平滑 |
| `--deep-squat` | `auto` 轻修深蹲 | `reduce` 进一步减小蹲深，`preserve` 保留蹲深 |
| `--suite` | `full` 12 组 | `stress` 5 组，`nominal` 1 组，`off` 跳过试跑补偿和独立筛查 |
| `--duration` | 可用全长 | 选取开头若干秒，仅适用于 WAV 或人体关节输入 |

**16 个舞种**　`Hiphop`、`Jazz`、`Popping`、`Locking`、`Breaking`、`Urban`、`Choreography`、`Korean`、`Chinese`、`ShenYun`、`HanTang`、`DunHuang`、`Kun`、`Dai`、`Miao`、`Wei`。

基础修正采用统一策略。`--expression off` 仍允许试跑补偿，`--suite off` 仍可增强。程序不会根据筛查结果自动换档。选项改变后应重新验证。

| 开关 | 用途 |
| --- | --- |
| `--compare` | 同时运行内置 V5 基线和所选 V6 配置。需要仿真，渲染时还需音频 |
| `--no-render` | 跳过视频，保留所选仿真和动作输出 |
| `--bvh-only` | 仅导出 BVH，自动关闭仿真与渲染，不能与 `--compare` 同用 |
| `--check` | 增加几何自碰与无平衡控制器的关节回放诊断 |

## 输出文件

WAV 输入会在输出目录下增加舞种名。`--compare` 会再分出 `v5/` 和 `v6/`，同屏视频和 `result.json` 放在这两个目录的上一级。已有动作输入不增加舞种目录。

| 文件 | 内容 |
| --- | --- |
| `motion.bvh` | 30 Hz 参考动作，单位为米，Y 向上 |
| `grit.npz` | 重采样至 50 Hz 的 GRIT 参考输入 |
| `execution.npz` | 标准环境的执行状态 `q` 和目标 `ref`。正片范围为 `[prefix:prefix+n]` |
| `screen.json` | 每个仿真工况的指标和需要复核的问题 |
| `result.json` | 实际设置与各版本结论。看 `v6.guidance`、`v6.review` 和 `v6.full_passed` |

仿真关闭时不生成 GRIT 输入、执行状态及筛查文件。`full_passed` 只有在运行完整 12 项且通过参考接触检查和所有工况时才为真。参考动作和仿真记录均不能直接当作电机指令。

## 技术流程与代码

<details>
<summary>展开 V6 框架图</summary>

![V6 动作修正、表现力增强与闭环仿真](docs/pipeline.png)

</details>

| 位置 | 作用 |
| --- | --- |
| `g1_motion/` | 命令行、生成适配、重定向、修正、增强、仿真调用与导出 |
| `simulation/` | GRIT 仿真、指标计算、物理步复核和同屏渲染所需的适配代码及独立依赖 |
| `unitree_g1/` | G1 模型、网格与原始许可 |
| `examples/`、`tests/` | 无权重样例与回归测试 |
| `docs/` | 安装、输入格式、复现方法、原理及框架图 |

## 使用范围

仅用于离线研究与评估。源码包不含录音、训练集、SMPL、生成权重或 GRIT 策略。请先阅读 [NOTICE.md](NOTICE.md) 和 [G1 模型许可](unitree_g1/LICENSE)。涉及 InfiniteDance 许可范围的部分受非商业使用限制。
