# RoboIAD 模型使用指南

模型版本为 2026-10-26。请先解压 GitHub Release 中的 `roboiad-hull-v1.tar`。该包提供 **hull 正常参照 + 已知位姿条件化异常检测** 的可运行开发基线。它不控制机械臂，不执行自动运动。

## 包含内容

- `roboiad/`：可移植推理 API、标定矩阵检查、共享裁剪、四模板融合、hull 构建和检测器实现。
- `models/{bag0,bottle3,bowl5}/`：三个已验证类别的检测器和各四个 hull 初始化 3DGS 模型，附来源记录。模型为原始 float32 权重。
- `weights/`：共享 DINOv2-reg ViT-B/14 权重；推理时不需要下载模型。
- `examples/`：每类一个正常、一个可见异常样例，带 RGB、mask、K、位姿、离线参照缓存及期望分数；另有 12 张正常采集格式样例。
- `scripts/`：校验、推理、基础测试、自采数据建模、检测器适配和正常集阈值估计。
- `tests/`：标定/输入约定测试及与原实现的数值一致性报告。

当前只提供上述 **3 类**，不是 40 类完整模型库。它们来自 RoboIAD-40 **仿真数据**，用于接通链路和开发；不能把样例分数或仿真结果视为真机识别率。目标真机物体应使用自采正常实例重建参照、适配检测器，并用独立正常验证集标定阈值。

## 1. 环境与快速测试

建议复现已测试环境：Linux x86_64、Python 3.10、PyTorch 2.6.0 / torchvision 0.21.0、CUDA 版 PyTorch、gsplat 1.5.3。GPU 测试在 RTX A6000 上完成。首次运行 gsplat 可能编译扩展，需要匹配的 CUDA toolkit、C++ 编译器和 Ninja。

解压后进入本目录；所有命令均相对于本目录。依赖安装包没有随附，需预先安装或在有网络的机器准备 wheels。**离线的是模型加载，不是整个依赖安装过程。**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
# 先安装适合设备的 CUDA 版 PyTorch；下面是本包测试的版本组合。
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/verify_bundle.py
python -m unittest discover -s tests -v

# 完整测试六个样例：实际 GS 渲染 + 条件化检测。
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py --device cuda:0

# 无 CUDA 时可用随附参照缓存测试检测器；不会执行 GS 渲染。
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
```

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py \
  --case examples/bag0/anomaly/case.json --out outputs/bag0_anomaly
```

输出包括连续 `image_score`、原始 `.npy` 异常图和预览图。预览图按单张最大值归一化，不能跨图比较颜色强弱；量化比较请用 `.npy` 或原始分数。

## 2. 真机数据接口

每帧需要：

1. **RGB**：`uint8 H×W×3`，RGB 顺序，不是 OpenCV 默认 BGR。
2. **前景 mask**：同尺寸 `H×W`，非零表示目标物体。可接实验室已有 SAM3 或其他分割器。此包不包含 SAM3 模型及机器人厂商驱动。
3. **K**：去畸变图像对应的 3×3 内参。若改变分辨率或裁剪，必须同步调整 K。
4. **T_camera_reference**：4×4 刚体矩阵，把**参照模型坐标**变到**相机光学坐标**。相机采用 OpenCV 轴：x 向右、y 向下、z 向前；不是 OpenGL。

```python
from roboiad.runtime import Inspector, object_score
from roboiad.geometry import camera_from_reference

inspector = Inspector("bag0", device="cuda:0")
T_camera_reference = camera_from_reference(T_base_camera, T_base_reference)
result = inspector.inspect(rgb_uint8, foreground_mask, K, T_camera_reference)
score = result["image_score"]
# 多视角对象分数：已采集视角中最高三个图像分数的平均。
object_level_score = object_score(acquired_view_scores)
```

使用 API 时请从包根目录启动 Python，或执行 `pip install -e .`。`examples/robot_adapter.py` 给出 FK 与手眼标定的组合接口。**仅知道机械臂 FK 不够**：还需要 `T_tool_camera` 和工件/模型的 `T_base_reference`。物体重新摆放后，应重新定位参照坐标系。

矩阵记号统一为 `T_A_B`：将 B 中的列向量变到 A。公式为：

```text
T_base_camera     = T_base_tool @ T_tool_camera
T_camera_reference = inverse(T_base_camera) @ T_base_reference
```

平移单位必须和 GS 模型一致。自采建模推荐全程使用米；随包仿真模型处在其训练场景坐标系中，不能直接假定和机器人基座重合。样例中的相机矩阵来自仿真采集标定，不是真机手眼标定结果。

本包使用已知位姿路径，**不调用 LoFTR、不进行 150 步位姿搜索**。若工件姿态未知，应在上游增加定位/配准模块，并验证其误差；不要直接把相机 FK 当成相机到工件的完整变换。

## 3. 用自采正常数据构建 hull 参照

参照 `examples/normal_captures/dataset.json` 整理数据。每个 `template0...template3` 对应一个独立正常物理实例；四个实例的参考坐标系必须对齐。每帧提供 RGB、mask、K 和 T_camera_reference，文件路径相对于 manifest。

样例只有每实例 3 张图，用于格式/单步检查，覆盖不足。正式实验请采集覆盖目标表面的多视角正常图像；本文实验每实例 48 视角。避免把异常实例放入正常建模或训练集。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/build_reference.py \
  --dataset my_capture/dataset.json --template template0 --models my_models
# 对 template1、template2、template3 分别执行相同命令。
```

构建过程只使用 mask、标定相机和 RGB；不调用 DA3 或任何深度估计器。默认参数为 64³/128³ 两级 hull 网格、0.92 mask 投票阈值、至少 80% 视图可见、最多 30k 初始点、30k GS 迭代、MCMC 上限 35k、SH 正则 0.03。自采物体的 `--sh-degree` 默认 3，可根据材质验证后选择 1。

`--hull-only` 可只检查 CPU 几何；`--iters 1` 仅用于开发检查，不能当作完成的参考模型。脚本拒绝覆盖已有 `gs.pt`。

## 4. 正常数据适配检测器

四个 hull 参照完成后：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_detector.py \
  --dataset my_capture/dataset.json --models my_models --steps 3000
```

可通过 `--initial-checkpoint models/bag0/detector.pt` 初始化可训练模块；该选项不保证跨类别或跨域迁移有效。工具使用已知位姿、跨正常实例参照、feature erase、20% reference dropout 和 AdamW，且仅用正常图像。它是便于自采数据接入的开发训练器，不等同于历史被动评测的图像配准训练入口。

训练器将冻结特征缓存到 CPU，内存占用随采集帧数增长；192 帧可产生数 GB 缓存。新类别的模型根目录可传入 API：

```python
# root 的 weights/ 放共享 backbone，models/ 放 my_models 中的类别目录。
inspector = Inspector("my_part", root="my_deployment", device="cuda:0")
```

单独留出正常验证数据，收集与部署流程一致的原始分数后估计阈值：

```bash
python scripts/calibrate_threshold.py --normal-scores normal_validation_scores.json
```

返回的是经验图像阈值，不是异常概率或误报率保证。对象级判定需对对象级分数另行标定。不要用异常测试集来挑阈值。

## 5. 样例与验证边界

- 六个样例用于验证模型加载、标定约定、渲染、裁剪和分数输出，不用于计算 AUROC/AP。
- 每类异常样例按路径排序选择首个有可见标注的视角，未根据模型分数挑选。
- `references/` 缓存只适用于对应样例的类别、K、位姿和图像尺寸。缓存摘要不匹配时会拒绝使用。
- `expected.json` 是同一输入下原实现的连续分数，`tests/numerical_parity.json` 记录逐像素一致性结果。
- 不包含机器人运动规划、厂商控制、真机主动策略验证或 40 类完整模型。适配代码不发送任何硬件命令。

文件来源、第三方说明和校验方式见 `THIRD_PARTY_NOTICES.md` 与 `SHA256SUMS`。
