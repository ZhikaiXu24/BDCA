# MEGADance × G1 V4｜选曲、舞种与动作处理

**建议先试《Moves Like Jagger》搭配 `Hiphop`。** 在 03 的 17.5–24 秒，侧倾、合手和并步都能跟上重拍，适合观察小步换重心。下文编号沿用内部评测，仓库不含歌曲和成片。

## 一、音乐怎么配舞种

先截取 **20–30 秒鼓点清楚、节奏稳定**的片段，有人声也可以。同一段音乐可试一到两种风格。优先选用屈膝、转髋、侧倾和摆臂表现重拍，双脚能自然交替支撑的版本。

| 建议顺序 | 适合的音乐 | 已有样例与筛选重点 |
| --- | --- | --- |
| 首选 `Hiphop`（嘻哈） | 底鼓和军鼓清楚、律动稳定的流行舞曲、说唱或 R&B | 03《Moves Like Jagger》、06《Put Your Hands Up》。优先挑小步换重心的段落。同舞种的 01《Sugar》原版也出现过整圈转身。 |
| 备选 `Jazz`（爵士舞） | 旋律起伏明显、乐句有收放的中速流行或放克 | 04《In Peace》。适合看手臂和躯干配合，留意大跨步及快速擦地。 |
| 按曲试 `Locking`（锁舞） | 切分和停顿鲜明的放克、节奏型说唱 | 02《本草纲目》。停顿有利于突出重拍，重点排查急转、急停和快速甩臂。 |

七首 V4 成片中有五首选用 `Hiphop`，`Jazz` 和 `Locking` 各一首。**舞种只引导风格，无法限定幅度。** 第一轮暂缓 `Breaking`，遇到连续旋转、高踢、腾跳或地板动作，优先换片段。

### 全部 16 个可选标签

从 WAV 生成时，在 `python -m g1_motion` 命令中用 `--genres Hiphop Jazz` 可分别生成两套动作。舞种区分大小写，省略会遍历[全部标签](https://github.com/XulongT/MEGADance/blob/5feee2b464c4b04ecfc1d9597a2ff7f317fb51e5/models/GPT/dataloader.py#L20-L23)。建议先指定一到两种，避免一次生成 16 套。

- **街舞与爵士**　`Hiphop`、`Popping`、`Locking`、`Breaking`、`Jazz`、`Urban`
- **流行与融合编舞**　`Choreography`、`Korean`、`Chinese`
- **古典舞**　`ShenYun`、`HanTang`、`DunHuang`、`Kun`
- **民族舞**　`Dai`、`Miao`、`Wei`

## 二、从人体舞蹈到 G1，增加了什么

[MEGADance](https://github.com/XulongT/MEGADance) 根据音乐和舞种生成人体动作。项目沿用原模型，把此前在 InfiniteDance 工程中开发的 G1 重定向模块移入本仓库，再对机器人动作做后处理。全程保持音乐和动作的时间对应关系，不按鼓点另加舞步。**本仓库只执行 V4，无需选择版本。**

| 模块 | 主要问题与处理方式 |
| --- | --- |
| 舞种筛选与 G1 重定向 | 支持指定舞种分别生成。提取人体关节位置，按 29 自由度 G1 的关节和连杆尺寸求出机器人姿态。 |
| 局部动作修正 | 检测整圈转身、短时突转、过高抬腿和过快摆动。局部减幅后平滑接回原动作。06 在 38.17 秒的单帧突转从约 45° 降至 0.75°。 |
| 落脚与身体配合 | 根据脚的高度、速度和位移判断哪只脚在支撑。支撑时减少脚滑和转动，迈步时放松限制。整段协调骨盆、髋、膝、踝，减少浮空和膝盖突然伸直。 |
| 碰撞检查与导出 | 在原帧和帧间检查肢体互撞、穿地及关节越限，局部修正。用同一条轨迹导出配乐预览和 BVH。 |

V4 尽量保留前倾后仰、侧倾和髋部律动。**落脚和弹动难以兼顾时，优先减少脚滑和浮空。** 此时会适当减小骨盆起伏，把双脚腾空改成至少一脚靠近地面。跳跃感会减弱，个别换脚仍有快速擦地。

## 三、项目文件结构

安装、权重位置与运行示例见 [README](./README.md)。通常只需从仓库根目录执行 `python -m g1_motion`。

```text
MEGADance-G1/
├── README.md                         安装与运行
├── MEGADance_G1_V4_选曲与动作处理说明.md  本文
├── NOTICE.md                         代码、模型来源和许可说明
├── requirements.txt                  G1 后处理与渲染依赖
├── requirements-megadance.txt        音乐生成环境的 Python 依赖
├── egl_device.py                     多卡 Linux 服务器的渲染设备查询
├── g1_motion/
│   ├── __init__.py                   Python 包入口
│   ├── __main__.py                   读取输入，组织生成和导出
│   ├── generate.py                   对接官方 MEGADance，按舞种生成人体关节
│   ├── retarget.py                   人体关节转换为 G1 姿态
│   ├── pipeline.py                   串联局部修正和落脚处理
│   ├── local.py                      突转、过高抬腿和过快动作修正
│   ├── ground.py                     支撑脚判断与骨盆、双腿协调
│   ├── clearance.py                  碰撞、穿地和关节越限修正
│   ├── robot.py                      加载 G1 模型，提供共用运动计算
│   ├── check.py                      脚步统计、碰撞与关节回放检查
│   ├── render.py                     配乐预览和左右对照
│   └── bvh.py                        G1 骨架与动作导出
├── unitree_g1/                       当前机型的场景、模型、网格及许可
└── tests/                            局部修正、落脚和输入输出测试
```

从音乐生成时，每个舞种各有一个结果目录。看 `preview.mp4` 判断整体效果，取同目录的 `motion.bvh` 做仿真选段。加 `--compare` 可得到 `compare.mp4`，左侧为刚重定向的动作，右侧为同一段动作经过 V4 的效果。两边共用同一首音乐。

## 四、参考依据与真机边界

落脚处理借鉴了 [Kovar 等的脚滑修正](https://research.cs.wisc.edu/graphics/Gallery/kovar.vol/Cleanup/) 和 [PyRoki 的 G1 示例](https://github.com/chungmin99/pyroki/blob/main/examples/12_humanoid_retargeting_fancy.py) 中固定支撑脚、平滑过渡和避碰的思路，用 MuJoCo 和 SciPy 实现。[BeyondMimic 的跟踪配置](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L214-L230) 也关注指令变化过快、关节越限和非预期接触。V4 只做离线处理，未接入该项目的跟踪策略。

**BVH 仅供预览和仿真选段，不能直接下发电机。** 七首在没有平衡策略的仿真回放中均失稳，尚未上真机。当前按橡胶手 G1 检查，换成默认姿态的灵巧手后七首均出现自碰。上机前需按实际手型和控制器做闭环仿真，复核起止过渡、换脚支撑和跟踪误差。
