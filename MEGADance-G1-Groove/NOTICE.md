# 来源与使用说明

- **音乐驱动舞蹈生成**调用 [MEGADance](https://github.com/XulongT/MEGADance/tree/5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5) 的数据接口和预训练模型。相关工作见 [MEGADance 论文](https://arxiv.org/abs/2505.17543)。本仓库提供推理适配代码，不包含上游源码树、训练集、权重或 SMPL 模型。使用者需自行取得相应资源并遵循各自条款。
- **机器人模型**取自 [MuJoCo Menagerie 的 Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/unitree_g1)，仅保留橡胶手场景、29 自由度模型及引用的网格。原始版权及 BSD 三条款许可见 [unitree_g1/LICENSE](./unitree_g1/LICENSE)。
- **重定向、渲染和 BVH 导出**整理自我们在 [InfiniteDance](https://github.com/MotrixLab/InfiniteDance) 工程中增加的 G1 扩展。运行时无需安装 InfiniteDance 或下载其生成权重。相关工作见 [InfiniteDance 论文](https://arxiv.org/abs/2603.13375)。下方保留来源工程的许可原文。
- **足部修正**参考了 [Kovar 等的 Footskate Cleanup](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/Cleanup/) 与 [PyRoki 的 G1 示例](https://github.com/chungmin99/pyroki/blob/main/examples/12_humanoid_retargeting_fancy.py)。本项目使用 MuJoCo 和 SciPy 完成求解。
- **局部增强**借鉴 [EDGE](https://edge-dance.github.io/) 的局部保留思路和 [Rhythm is a Dancer](https://andreasaristidou.com/RhythmDancer) 对音乐与动作节奏的联合考虑。这里在 G1 参考轨迹上直接改局部姿态和支撑目标，不依赖这两项工作的代码、权重或动作库。
- **仿真与同屏渲染** 仓库内的 `simulation/` 整理自团队 g1-motion-adapt 的离线仿真、指标和渲染代码。已移除无关实验、数据和交互入口。闭环使用 [GRIT 的部署工程](https://github.com/mrzuang/GRIT_teleop_deploy) 及其 G1 策略。运行者需另备 GRIT 工程及策略，并遵循代码、模型、权重各自的使用条款。使用 [MuJoCo](https://mujoco.org/) 完成物理仿真，使用 [FFmpeg](https://ffmpeg.org/) 合成音画。
- 本仓库不附带录音、演示视频或评测动作。请使用有权处理和分享的素材。以上各项许可仅适用于对应材料。本仓库未为自有代码另行指定公开许可。

## 来源工程的许可原文

以下为 [InfiniteDance 许可](https://github.com/MotrixLab/InfiniteDance/blob/main/LICENSE)。涉及其许可范围内的材料时须注意非商业使用限制，包括内部商业研究。

```text
InfiniteDance Non-Commercial Research License

Copyright (c) 2026 InfiniteDance Authors and MotrixLab

Permission is granted to use, copy, modify, and redistribute the InfiniteDance
materials, including the project-owned source code, model architecture,
checkpoints, model weights, annotations, and data resources (the "Materials"),
solely for non-commercial academic research, education, and evaluation,
subject to the following conditions:

1. This license and the above copyright notice must be included with all copies
   or substantial portions of the Materials.
2. Publications and other public results produced using the Materials must cite
   the InfiniteDance paper as described in the project README.
3. The Materials and derivatives may not be used, directly or indirectly, for
   commercial purposes or for monetary compensation without prior written
   permission from the copyright holders. This includes commercial products,
   paid services, internal commercial research, and commercial model training.
4. The names InfiniteDance, MotrixLab, and the contributors may not be used to
   endorse or promote derived products without prior written permission.
5. Third-party code, models, and datasets included in or referenced by this
   project remain subject to their original licenses and terms. This license
   does not grant rights that the copyright holders do not possess.

For commercial licensing, contact the project maintainers through the official
repository: https://github.com/MotrixLab/InfiniteDance

THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
OUT OF, OR IN CONNECTION WITH THE MATERIALS OR THE USE OF THE MATERIALS.
```
