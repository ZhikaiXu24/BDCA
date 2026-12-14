# MEGADance-G1 · V4

将音乐转换为 Unitree G1 的配乐预览和 BVH 动作。MEGADance 负责生成人体舞蹈，G1 重定向后再修正突转、过快动作、脚滑、浮空和自碰。保留原音乐时间轴，优先保留身体律动。

**本仓库只有 V4。** 所有入口都执行同一套后处理。选曲建议、16 种舞种标签、模块说明和目录树见 [选曲与动作处理说明](./MEGADance_G1_V4_选曲与动作处理说明.md)。

> 本项目只用于离线预览和仿真选段。七首样例在缺少平衡策略的关节回放中均失稳，未经真机验证。BVH 不能直接用作电机指令。

## 1. 准备 G1 环境

以下命令在仓库根目录执行，示例使用 Linux 和 Python 3.11。仓库自带 MuJoCo 所需的 29 自由度橡胶手 G1 模型。只测试后处理或处理已有动作，可以跳过第 2 节。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

单元测试和已有动作的 `--bvh-only` 导出可在 CPU 上运行，不需要音乐、权重或图形窗口。生成预览还需要 OpenGL 和带 libx264、AAC 的 FFmpeg。左右对照还需要 FFmpeg 的 drawtext、fontconfig 及 DejaVu Sans 字体。Windows 可用 `py -3.12 -m venv .venv` 并在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`。

无桌面的 Linux 可设置 `export MUJOCO_GL=egl`。多卡服务器上的 EGL 编号可能与物理卡号不同。下面以获准使用的物理卡 0 为例，查询失败时请按本机 EGL 配置指定渲染设备。

```bash
GPU=0
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=$(python egl_device.py "$CUDA_VISIBLE_DEVICES")
```

## 2. 准备音乐生成环境

从 WAV 生成舞蹈使用 NVIDIA GPU。建议让生成与后处理各用一个 Python 环境。已有可用的 MEGADance 环境时，可直接在第 3 节指定它的解释器。官方项目和权重放在本仓库外。

```bash
git clone https://github.com/XulongT/MEGADance.git ../MEGADance
git -C ../MEGADance checkout --detach 5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5
```

按[官方资源说明](https://github.com/XulongT/MEGADance/blob/5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5/README.md#L52-L59)准备预训练资源和检查点。推理不用训练集。仅从可信来源取得模型。请确认下列路径直接存在于上游目录，解压时避免重复嵌套。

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

本项目验证时使用 Linux x86-64、Python 3.11、PyTorch 2.5.1 和 CUDA 12.4。以下命令按该环境列出主要依赖。旧版 SMPL 模型依赖 Chumpy，生成入口已处理其导入兼容问题。Mamba 和 causal-conv1d 的预编译包需匹配 Python、PyTorch 和 CUDA，若需编译请先准备相应 CUDA Toolkit 和 C++ 工具链。

```bash
python3.11 -m venv .venv-mega
mpy=.venv-mega/bin/python
"$mpy" -m pip install pip==24.3.1 setuptools==75.8.0 wheel packaging ninja
"$mpy" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"$mpy" -m pip install --no-build-isolation -r requirements-megadance.txt
"$mpy" -m pip install --no-build-isolation causal-conv1d==1.5.0.post8 mamba-ssm==2.2.4
```

## 3. 从音乐生成动作

将自行准备的 44.1 kHz PCM WAV 放在 `inputs/song.wav`。先用鼓点清晰的 20–30 秒片段试跑。以下命令在 G1 环境执行，程序会启动独立的生成进程，并在导出后清理临时人体关节文件。

```bash
python -m g1_motion inputs/song.wav outputs/song \
  --megadance ../MEGADance --generator-python .venv-mega/bin/python \
  --genres Hiphop Jazz --compare
```

`--genres` 区分大小写。每种舞种分别推理出一条动作，省略时会处理全部 16 个标签。每次试验建议指定新的输出目录，避免同名文件被替换。

| 每个舞种的文件 | 用途 |
| --- | --- |
| `outputs/song/Hiphop/preview.mp4` | 640 × 640 配乐预览 |
| `outputs/song/Hiphop/motion.bvh` | 与预览同轨迹的骨盆和 29 个关节，30 fps、米、Y 向上、−Z 朝前、局部 XYZ 欧拉角（度） |
| `outputs/song/Hiphop/compare.mp4` | 加 `--compare` 时生成。左侧是原始 G1 重定向，右侧是 V4 |

官方模型将音频特征帧数向下取到 8 的倍数。精确导出 30 秒时，可提供同一起点的 30.2 秒片段并加 `--duration 30`。程序在重定向前截取前 900 帧，音轨同步裁切。若可用帧数不足，会提示实际帧数。

## 4. 复用已有动作

已有原始 G1 目录时，直接读取其中的 `motion.npz` 和 `preview.mp4`。NPZ 需包含 `qpos`（N × 36）、`joint_names` 和 `fps`，使用本模型的关节顺序、直立且仅有偏航的根姿态和 30 fps。若只需要 BVH，使用 `--bvh-only` 即可省去源预览。请从原始动作开始，避免重复修正。

```bash
python -m g1_motion inputs/raw_g1 outputs/review --compare --check
python -m g1_motion inputs/raw_g1 outputs/bvh --bvh-only
```

也可读取 30 fps、米制、Y 向上的 SMPL 全局关节位置（N × 22 × 3）。单条输入直接写入指定目录。

```bash
python -m g1_motion inputs/joints.npy outputs/from_joints --audio inputs/song.wav
```

命令行会打印修正前后的足底高度与推定支撑期踝点位移。`--check` 额外报告四倍插值的自碰次数及无平衡策略回放的停止时间。统计量仅用于筛查。更换手型、控制器或负载后，需用实际配置做闭环仿真。

代码与模型来源、第三方使用限制见 [NOTICE.md](./NOTICE.md)。
