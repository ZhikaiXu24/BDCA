# InfiniteDance 音乐动作生成与 G1 重定向

[InfiniteDance](https://github.com/MotrixLab/InfiniteDance)（[论文](https://arxiv.org/abs/2603.13375)）根据音乐和舞种生成连续的三维人体舞蹈。本项目基于上游提交 `b90be4c`，增加单音频推理入口、按音乐时长对齐的带声预览、大幅转身检测与局部修正，以及 Unitree G1 29 自由度重定向和 BVH 导出。

## 安装与资源

在 Linux 上准备 NVIDIA 驱动、FFmpeg（含 `ffprobe`）、`flock` 和两个 Python 3.11 环境。推理已在 PyTorch 2.5.1 + CUDA 12.4、Transformers 4.46.3、Mamba 2.2.4、`causal-conv1d` 1.5.0.post8、MuQ 0.1.0、Librosa 0.10.2.post1、NumPy 1.26.4 和 OpenCV 4.11.0.86 下验证。先安装与目标 GPU 匹配的 PyTorch、TorchVision、TorchAudio，再安装匹配该 PyTorch/CUDA 的 Mamba 和 `causal-conv1d` wheel。根目录 `requirements.txt` 是上游完整环境参考，部分旧版本与上述推理环境有差异。

```bash
# 在项目根目录创建推理环境
python3.11 -m venv .venv
source .venv/bin/activate
# 先按上文安装匹配的 PyTorch、Mamba 和 causal-conv1d，再安装其余依赖
python -m pip install 'transformers==4.46.3' 'muq==0.1.0' 'librosa==0.10.2.post1' \
  'numpy==1.26.4' 'opencv-python==4.11.0.86' scipy soundfile matplotlib \
  tqdm einops easydict yacs omegaconf rich pyyaml scikit-learn smplx

# 单独配置 G1 环境
python3.11 -m venv .venv-g1
.venv-g1/bin/python -m pip install -r retargeting/requirements.txt
```

| 资源 | 项目内路径 |
| --- | --- |
| 生成模型 | `All_LargeDanceAR/output/exp_m2d_infinitedance/best_model_stage2.pt`（已含 LLaMA 权重） |
| RVQ-VAE | `All_LargeDanceAR/models/checkpoints/` 下的 `dance_vqvae.pth` 和 `args.json` |
| RetrievalNet | `All_LargeDanceAR/models/retrievalnet/retrievalnet_audio55_motion264.ckpt` |
| 归一化数据 | `InfiniteDanceData/dance/vqvae_train_20260522/meta/` 下的 `Mean.npy` 和 `Std.npy` |
| 检索索引与舞种标签 | `InfiniteDanceData/dance/retrievalnet_motion_embeddings.npz`、`InfiniteDanceData/styles/all_style_map.json` |
| 参考动作和 token | 将 `alldata_new_joint_vecs264_ft_balanced.tar.gz` 与 `Infinite_MotionTokens_512x1024_3layer_cleandata.tar.gz` 解包到 `InfiniteDanceData/dance/` |
| MuQ 配置与权重 | 将 [MuQ-large-msd-iter](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) 放在 `weights/MuQ-large-msd-iter/` |
| G1 MuJoCo 资产 | [MuJoCo Menagerie 的 Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/unitree_g1)，放在 `retargeting/assets/unitree_g1/` |

InfiniteDance 权重和参考数据见[官方发布页](https://huggingface.co/huuuuuuuuu/InfiniteDance)。完整发布包的提取、训练与评估流程见[固定版本的上游说明](https://github.com/MotrixLab/InfiniteDance/blob/b90be4c393c342a256c986bcb40e82e3789f1efe/README.md)。本仓库附带 G1 场景与网格。请单独下载表中的权重和参考数据，并自备一段有权使用的音频。

## 从音乐生成 G1 视频

在项目根目录执行，将音频路径换成自己的文件。

```bash
source .venv/bin/activate
audio="/path/to/music.wav"
base=outputs/popular_demo

# 1. 音乐生成人体动作
bash inference/run.sh "$audio" --style Popular --output "$base/raw"

# 2. 修正大幅转身
python -m inference.process_turns "$base/raw" --output "$base/processed"

# 3. 重定向到 G1，生成带声视频
.venv-g1/bin/python -m retargeting.g1 "$base/processed"

# 4. 可选，导出 BVH
.venv-g1/bin/python -m retargeting.export_bvh "$base/processed/g1/motion.npz"
```

推理脚本默认使用当前环境的 `python` 和 GPU 0，可用 `INFINITEDANCE_PYTHON` 和 `INFINITEDANCE_GPU` 指定。无窗口渲染使用 EGL，多卡环境可用 `MUJOCO_EGL_DEVICE_ID` 选择渲染设备，编号取决于本机驱动。

| 选项 | 默认行为 |
| --- | --- |
| `--style` | `Popular`。也可选 `Ballet`、`Latin`、`Modern`、`Folk`、`Classic`。 |
| `--turn-threshold` | `120` 度。按单次持续转向的累计角度判定。 |
| `--retained-turn` | `30` 度。命中后将该次的主要转角压至约此值。应小于检测阈值。 |
| `--model` | 重定向默认使用 `retargeting/assets/unitree_g1/scene.xml`。 |

推理随输入音乐长度生成原始动作。后处理独立运行，修改必要的骨盆朝向和落脚，保留原时间轴与上肢相对身体的动作。G1 默认跟随处理后的人体朝向。120° 和 30° 是动作编辑参数，整段相对初始朝向仍会变化。

- `raw/motion/` 保存原始关节、动作特征及 token，`raw/video/dance.mp4` 为带声人体预览。
- `processed/` 保存修正后动作、触地标记、人体预览和 `turn_report.json`。
- `processed/g1/` 保存 G1 的 `preview.mp4`、`motion.npz`、`quality.json` 和可选的 `motion.bvh`。视频为运动学回放。

## 引用与许可

引用请使用 [InfiniteDance 论文](https://arxiv.org/abs/2603.13375)及其[上游引用说明](https://github.com/MotrixLab/InfiniteDance/blob/b90be4c393c342a256c986bcb40e82e3789f1efe/README.md#-citation)。上游 [LICENSE](LICENSE) 将项目自有材料限于非商业研究、教育与评估，商业用途需事先取得许可。第三方材料遵循 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及其各自许可。
