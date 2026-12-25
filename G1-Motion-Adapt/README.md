# G1 Motion Adapt · 离线动作优化与闭环仿真

将人体 BVH 重定向到 Unitree G1（29 自由度），或者直接读取 GRIT 参考 NPZ。Refine 分部位检查动作幅度、速度、关节限位和支撑变化，联动调整姿态与落脚。原版和修改版使用同一 GRIT 控制策略，在 MuJoCo 中独立运行。仅供仿真，不连接机器人。

**第一次使用**请依次执行第 1、2 节。没有原始舞蹈文件也能完成公开样例验证。复现舞蹈对比请再执行第 3 节。以下命令在 Bash 下执行。若已克隆 BDCA，请跳过 `git clone`，直接进入仓库下的 `G1-Motion-Adapt/` 目录执行文件校验及后续命令。

## 1. 安装一次

- 推荐 Ubuntu 22.04 x86_64、CPython 3.10（基准版本 3.10.22）。使用 CPU 版 ONNX Runtime，不需要显卡、CUDA、图形桌面或真实机器人。Windows 建议使用 WSL2 的 Ubuntu 22.04，解压到 Linux 文件系统以支持软链接。未适配原生 Windows。
- 准备具备写权限的空目录。首次安装需要访问 GitHub 和 PyPI，运行时使用本地依赖。建议至少预留 5 GB 安装空间，并为每批轨迹与视频另留空间。
- 系统软件安装需要管理员权限，工程安装和运行使用普通账户。若已安装系统依赖，可跳过前两行。

~~~bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates unzip python3.10 python3.10-venv python3.10-dev build-essential libgl1 libegl1 libglib2.0-0
git clone --depth 1 https://github.com/ZhikaiXu24/BDCA.git
cd BDCA/G1-Motion-Adapt
sha256sum -c SHA256SUMS
unset G1_ENV GMR_DIR GRIT_DIR PYTHON_BIN
PYTHON_BIN=python3.10 bash scripts/setup.sh
source scripts/env.sh
python scripts/doctor.py
~~~

安装脚本在工程内创建 .venv，下载并校验固定提交、G1 模型与策略，按 requirements.lock 安装依赖，最后运行 pip check 和环境自检。若已有独立的 Python 3.10，可用 PYTHON_BIN 指向解释器。无需安装整个 GMR 训练环境。每次重新打开终端请先进入项目目录并执行 source scripts/env.sh。移动项目后请重新创建虚拟环境。

| 组件 | 固定版本或校验值 |
|---|---|
| [GMR](https://github.com/YanjieZe/GMR/tree/25f56db79ac411258b377b6d4ccba0c8ff3372ac) | 25f56db79ac411258b377b6d4ccba0c8ff3372ac |
| [GRIT](https://github.com/mrzuang/GRIT_teleop_deploy/tree/5660177cf63f72803367d1e24eb7385a8cdc877c) | 5660177cf63f72803367d1e24eb7385a8cdc877c |
| policy.onnx 的 SHA-256 | 39d573e970b7088275ed68ec8a9597fa9c402d98d5ad211991db7d8d0f5a82b9 |
| 核心运行库 | MuJoCo 3.12.0、ONNX Runtime 1.23.2、NumPy 2.2.6、SciPy 1.15.3、mink 1.3.0、DAQP 0.12.1 |

## 2. 验证安装

~~~bash
source scripts/env.sh
python -m pytest -q tests
bash scripts/demo.sh
~~~

测试包含实际策略推理、物理步进和重复性检查。demo 使用 GRIT 附带的 walk_turn.npz，跳过人体重定向，直接比较原版与中档。成功时终端打印 Verified 和本次报告相对路径。每次演示自动创建新目录。程序可根据验证表现沿用原动作。

**没有原舞蹈文件时，如何验证 BVH 重定向？** 可选用公开动作。以下命令额外访问 Hugging Face 下载开发集和部分原始动作。运行结束后查看 outputs/public_dance/review/summary.md。数据来源见第 8 节。

~~~bash
python scripts/fetch_eval.py --split dev --capture
bash scripts/run.sh inputs/G1Moves/capture/B_DadDance.bvh outputs/public_dance --preset configs/compare.yaml
~~~

## 3. 复现原版与两种强修正

将有权使用的原始文件复制为 inputs/motion1.bvh。源码包不含该文件。下面的校验只针对同一份原始输入，处理自己的文件请跳过校验并修改输入文件名。输出目录必须尚不存在。

~~~bash
source scripts/env.sh
echo '2a61fa793a6cccb72123b5b5954d5793254da2055cd2665b28221fae8e7ab3e7  inputs/motion1.bvh' | sha256sum -c -
bash scripts/run.sh inputs/motion1.bvh outputs/dance --preset configs/compare.yaml
cat outputs/dance/review/summary.md
python scripts/physics_audit.py outputs/dance outputs/dance_ticks
~~~

原始参考只生成一次。strong 使用强档和四项自动策略，允许转身。strong_replace 使用强档，选择替换整圈转身、跳跃、高抬腿和深蹲。替换会协调重心与支撑，不保证仿真每一帧都无离地或转向。默认先运行几何调整，再用仿真反馈修正并筛选。无需重新训练。

**其他用法**。以下每条命令可单独执行，修改文件名即可。

~~~bash
bash scripts/run.sh --help
bash scripts/run.sh inputs/motion1.bvh outputs/default
bash scripts/run.sh inputs/motion1.bvh outputs/turn --mode strong --turning preserve
bash scripts/run.sh inputs/motion1.bvh outputs/step --mode medium --turning remove --jumping reduce
bash scripts/run.sh inputs/motion1.bvh outputs/all --preset configs/showcase.yaml
~~~

- 强度 --mode 可选 light、medium（默认）、strong。
- --turning、--jumping、--high-kick、--deep-squat 各自可选 auto（自动）、preserve（保留）、reduce（减弱）、remove（协调替换）。显式保留与自动处理是不同设置。
- --preset 会覆盖命令行的强度与四项开关。按 configs/compare.yaml 新建组合时，YAML 字段用下划线。
- 输入支持 Y 轴向上的 BVH，自动识别 nokov / lafan1，默认 --ik frames --height 1.75。需要 Hips、Spine2 和左右 UpLeg、Leg、Foot、ToeBase 或 Toe、Arm、ForeArm、Hand 等骨骼。单位推断不符时可用 --scale 0.01 将厘米转为米。NPZ 请参照公开样例，须为 50 Hz、相同关节顺序及完整 GRIT 运动通道。仅包含关节角的数组不能直接使用。

## 4. 查看自己生成的结果

| 相对本次输出目录 | 用途 |
|---|---|
| review/summary.md | 首先查看完成状态、告警与对比说明 |
| run.json、index.json | 输入校验值、参数、候选选择与实际轨迹位置。settings 为请求，effective 为实际采用的配置 |
| raw.npz、各方案目录下的 selected.npz | 重定向原始参考与最终选出的参考 |
| index.json 的 trace 字段 | 所选方案对应的闭环执行记录，可能指回原版。读取相对路径时以本次输出目录为根 |

若运行命令生成了 index.json 后返回 2，检查 complete、status 和 flags，可能需要人工复核。出现降档或沿用原版时，以索引为准。缺少文件时先看终端异常信息。物理仿真可能随平台出现数值差异，请同时检查完成状态、接触、跟踪偏差与动作保留情况。仿真成功不代表真机安全。

## 5. 可选视频导出

需要 Mesa 软件 EGL、DejaVu 字体和含 libx264 的 FFmpeg。首次安装字体需访问 raw.githubusercontent.com。以下命令接第 3 节。

~~~bash
sudo apt-get install -y ffmpeg libegl-mesa0 libgl1-mesa-dri fonts-dejavu-core
source scripts/env.sh
bash scripts/setup_video.sh
python scripts/video.py outputs/dance outputs/video_01 --profile strong --fps 25
python scripts/video.py outputs/dance outputs/video_02 --profile strong_replace --fps 25
~~~

每个目录下 actual.mp4 是闭环执行对比，reference.mp4 是参考动作对比。只需闭环视频可加 --kind actual。先检查画面可用 --thumbnail 1.0 并指定另一新目录。若缺少 libEGL 或编码器，可以先运行第 1 至 4 节。

## 6. 可选扩展验证

~~~bash
source scripts/env.sh
python scripts/screen.py outputs/dance outputs/screen --conditions 7 --workers 2
python scripts/fetch_eval.py --split dev
python -m g1adapt.dataset inputs/dev --split dev
python scripts/validate.py outputs/dev inputs/dev/*.npz --workers 2
~~~

第一项对已选轨迹执行附加物理条件检查，支持 7、19、27 项，返回 2 时查看 screen.md。后三项是独立的批量验证，按 configs/splits.yaml 从 Hugging Face 下载公开数据到 inputs/G1Moves，转换后评估。无需额外数据即可完成前五节。

## 7. 文件与维护

- src/g1adapt/ 下 retarget.py 负责 BVH 解析与 GMR 对接，risk.py、refine.py、geometry.py、feedback.py 负责优化，sim.py 执行闭环，pipeline.py、decision.py 和 readout.py 负责组织、筛选与报告。
- scripts/ 提供安装、演示、运行、渲染和复核工具。configs/ 保存预设与验证条件。tests/ 仅含测试源码。REVISION 记录交接版本及基础提交，SHA256SUMS 可在解压后校验文件。
- 安装和运行后才会生成 third_party/、weights/、.venv/、inputs/ 与 outputs/。请保留原始源码包供再次部署，避免转发个人环境、输入素材或本地运行记录。
- 若依赖下载失败，请检查 GitHub、PyPI 网络和 Git 版本。在新目录重新安装可避免混用其他版本。遇到已存在的输出目录时请指定新名字，程序不会覆盖旧记录。

## 8. 外部资源

第三方源码、策略、模型及动作数据不随包分发。对外使用前请核对 [GMR 许可](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/LICENSE)、[GRIT 上游说明](https://github.com/mrzuang/GRIT_teleop_deploy/blob/5660177cf63f72803367d1e24eb7385a8cdc877c/THIRD_PARTY.md) 及相应模型、权重和素材的授权范围。视频工具另行获取 [Noto CJK 字体](https://github.com/notofonts/noto-cjk)，保留其 OFL 文件。可选的 [G1 Moves](https://huggingface.co/datasets/exptech/g1-moves) 数据来自 Mitch Chaiet 等，按 CC BY 4.0 使用时请保留来源与表演者署名并注明改动。
