# 安装与复现

[返回首页](../README.md) · [处理原理](method.md) · [来源与许可](../NOTICE.md)

推荐 Linux x86-64。以下为 Bash 命令，均从仓库根目录执行。根据输入和所需结果选择环境，避免把不同版本的 NumPy、MuJoCo 和 PyTorch 装在一起。

| 需求 | 安装步骤 |
| --- | --- |
| 原始 G1 或人体关节转 BVH | A |
| 原始动作进 GRIT 仿真、生成双屏视频 | A + B |
| 音乐生成舞蹈并只输出 BVH | A + C |
| 音乐生成、V6 修正增强、闭环仿真和视频 | A + B + C |

## A　编辑和导出

需要 Python 3.11 及其 venv 模块。在 Debian / Ubuntu 系统上，视频功能还需安装 FFmpeg、Mesa EGL、GL 和 DejaVu 字体，例如 `sudo apt install git ffmpeg libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri fonts-dejavu-core`。FFmpeg 需要支持 libx264 和 AAC。仅运行下方无视频示例可跳过视频工具。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m examples.make_sample
.venv/bin/python -m g1_motion inputs/sample outputs/basic --bvh-only
grep 'Frames:' outputs/basic/motion.bvh
```

预期通过 48 项测试，最后显示 `Frames: 120`。示例动作由站姿、摆臂和上下起伏组成，只用于检查安装与导出。如果已执行首页示例，可直接复用生成的 `inputs/sample/`。

## B　GRIT 闭环与双屏渲染

仿真在 CPU 上运行，使用独立的 Python 3.10 环境。仿真适配、评估和渲染代码已包含在 `simulation/` 中。控制策略、场景与模型从 [GRIT 部署工程](https://github.com/mrzuang/GRIT_teleop_deploy) 单独取得。请先确认有权使用相应资源。

```bash
python3.10 -m venv simulation/.venv
simulation/.venv/bin/python -m pip install -r simulation/requirements.txt
simulation/.venv/bin/python -m pip check

git clone https://github.com/mrzuang/GRIT_teleop_deploy.git simulation/third_party/grit
git -C simulation/third_party/grit checkout --detach 5660177cf63f72803367d1e24eb7385a8cdc877c
test -s simulation/third_party/grit/sim2real/checkpoints/policy.onnx

.venv/bin/python -m g1_motion inputs/sample outputs/test-nominal --suite nominal --no-render
```

检查 `outputs/test-nominal/` 下的 `motion.bvh`、`grit.npz`、`execution.npz`、`screen.json` 和 `result.json`。标称自测只运行一组工况，此时 `full_passed` 为假属于预期。正式评估使用 `--suite full`。

如已安装指定版本的 GRIT，可用 `GRIT_DIR` 指向包含 `sim2real/` 的外部项目根目录，用 `--grit-python` 指定仿真解释器。`--adapt` 指向含 `src/g1adapt/`、`scripts/` 的兼容适配实现，默认使用仓库内的 `simulation/`，无需另找内部项目。

### 检查视频输出

准备一段至少四秒、有权使用的 PCM WAV，保存为 `inputs/song.wav`。下面的四秒示例只验证渲染链路，原始动作仍来自 A。双屏渲染使用 Mesa 软件 EGL。

```bash
simulation/.venv/bin/python simulation/scripts/mesa.py
.venv/bin/python -m g1_motion inputs/sample outputs/pair \
  --audio inputs/song.wav --suite nominal --compare
```

预期生成 50 帧/秒的 `outputs/pair/execution.mp4` 和 `reference.mp4`。无显示环境单版渲染可设置 `MUJOCO_GL=egl`，只需动作和报告时用 `--no-render`。

## C　音乐生成

需要 NVIDIA GPU、匹配的驱动和 Python 3.11。上游 MEGADance 默认放在本仓库的同级目录，代码、权重和 SMPL 均不纳入本仓库。

```bash
git clone https://github.com/XulongT/MEGADance.git ../MEGADance
git -C ../MEGADance checkout --detach 5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5
```

按[官方资源说明](https://github.com/XulongT/MEGADance/blob/5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5/README.md#L52-L59)准备预训练资源和检查点。推理不用训练集。上游分别提供[预训练资源](https://drive.google.com/file/d/1augdjTVNqgQ3dwpZO6pekBibGsPpcHBR/view?usp=sharing)和[推理检查点](https://drive.google.com/file/d/11llN0CGeBaOx8f53pJhwq1tf6BxGAN3u/view?usp=sharing)。请同时核对 [SMPL 使用条款](https://smpl.is.tue.mpg.de/)。仅从可信来源取得模型。请确认下列路径直接存在于上游目录，解压时避免重复嵌套。

```text
../MEGADance/
├── config/
├── models/
├── utils/
├── Pretrained/
│   ├── Init1.pkl
│   ├── mean.pt
│   ├── std.pt
│   ├── cls/                 # mean.pt 和 std.pt
│   └── SMPL/SMPL_FEMALE.pkl
└── output/
    ├── cls/30/Model/model.pth
    ├── fsq/120/Model/model.pth
    └── gpt/90/Model/model.pth
```

生成环境采用 Linux x86-64、Python 3.11、PyTorch 2.5.1 和 CUDA 12.4。以下命令按该环境列出主要依赖。旧版 SMPL 模型依赖 Chumpy，生成入口已处理其导入兼容问题。Mamba 和 causal-conv1d 的预编译包需匹配 Python、PyTorch 和 CUDA，若需编译请先准备相应 CUDA Toolkit 和 C++ 工具链。

```bash
python3.11 -m venv .venv-mega
mpy=.venv-mega/bin/python
"$mpy" -m pip install pip==24.3.1 setuptools==75.8.0 wheel packaging ninja numpy==1.26.4
"$mpy" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"$mpy" -m pip install --no-build-isolation -r requirements-megadance.txt
"$mpy" -m pip install --no-build-isolation causal-conv1d==1.5.0.post8 mamba-ssm==2.2.4
```

### 推理示例

在根目录执行 `mkdir -p inputs`。将自行准备的 44.1 kHz PCM WAV 放在 `inputs/song.wav`。先用鼓点清晰的 20–30 秒片段试跑。以下命令在 G1 环境执行，程序会启动独立的生成进程，并在导出后清理临时人体关节文件。

```bash
.venv/bin/python -m g1_motion inputs/song.wav outputs/song \
  --megadance ../MEGADance --generator-python .venv-mega/bin/python \
  --genres Hiphop Jazz --compare
```

`--genres` 区分大小写。每种舞种分别推理出一条动作，主入口省略该参数时只生成 `Hiphop`。固定种子 42。复现某次生成时请保持相同音频、时长、舞种组合和顺序。

官方模型将音频特征帧数向下取到 8 的倍数。精确导出 30 秒时，可提供同一起点的 30.2 秒片段并加 `--duration 30`。程序在重定向前截取前 900 帧，音轨同步裁切。若可用帧数不足，会提示实际帧数。

## 复用已有动作

| 输入 | 格式及注意事项 |
| --- | --- |
| 原始 G1 目录 | `motion.npz` 内含 `qpos`（N×36，前三项根平移，接着 wxyz 四元数和 29 关节角）、`joint_names`、`fps=30`。关节顺序和本项目模型一致，直立姿态，根旋转仅含偏航。具体见 [样例代码](../examples/make_sample.py) |
| 人体关节 | SMPL-22 全局关节位置，`.npy`，N×22×3，30 Hz，米制，Y 向上 |
| 配乐 | 优先用 `--audio` 指定同起点 WAV。原始 G1 目录也可带 `preview.mp4`，程序通过 FFmpeg 取音。没有音频时用 `--no-render`，增强只能按动作转折选时 |

```bash
# 人体关节输入，输出前 20 秒的 BVH
.venv/bin/python -m g1_motion inputs/joints.npy outputs/joints \
  --duration 20 --audio inputs/song.wav --bvh-only

# 固定相同的原始 G1 输入，比较三种增强强度
for level in off natural bold; do
  .venv/bin/python -m g1_motion inputs/raw_g1 "outputs/$level" \
    --audio inputs/song.wav --expression "$level" --suite full --compare
done

# 场地或动作需要限制转身时，独立复跑
.venv/bin/python -m g1_motion inputs/raw_g1 outputs/facing \
  --audio inputs/song.wav --turning limit --suite full --no-render
```

用同一份原始数据对照强度。不要把已修正的 `motion.bvh` 或 `grit.npz` 当作新的原始输入。`--compare` 左侧始终使用内置 V5 固定配置，右侧为本次 V6 配置。`--expression off` 仍采用 V6 基础修正，与 V5 参数不同。

## 常见问题

- 缺少 `g1adapt`、`linuxfd` 或 `onnxruntime` 时，检查 B 的独立环境，运行入口始终使用 A 的解释器。
- 生成时缺少 `Pretrained`、`output` 或 `SMPL` 时，核对目录层级和 `--megadance` 指向的上游根目录。仅从可信来源取得会由 Python 加载的模型。
- 单版预览只显示参考姿态。检查实际仿真动作时，请使用 `--compare` 并打开 `execution.mp4`。
- 运行前用 `.venv/bin/python -m g1_motion --help` 查看完整入口。每个命令使用新的输出目录，避免和已有结果混合。
