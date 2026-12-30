# ocean-acoustic-fls

基于 CUDA 和 NVIDIA OptiX 的纯物理多波束前视声呐仿真库。输入三角网格、声学材质、水体环境和传感器位姿，按 ping 生成极坐标强度、复数 I/Q、几何真值和独立回波分量。宿主程序负责场景组织和时间推进。可以直接用 Python 验证，也可以通过 [C ABI](core/include/acoustic_c_api.h) 接入 MarisSim 等仿真器。

## 构建

以下命令从本仓库根目录执行。需要 Linux、支持 OptiX 的 NVIDIA GPU 和驱动、CUDA Toolkit（含 `nvcc`）、CMake 3.22+ 和支持 C++20 的宿主编译器。OptiX 头文件来自锁定的 Git 子模块。当前验证环境使用 CUDA 12.4、OptiX 8.1 头文件、GCC 13 和计算能力 8.6 的 GPU。

```bash
git submodule update --init --recursive
export ACOUSTIC_CUDA_ARCH=86
bash scripts/build_core.sh
export ACOUSTIC_CORE_LIB="$PWD/build/libacoustic_core.so"
```

按目标 GPU 设置 `ACOUSTIC_CUDA_ARCH`。若 `nvcc` 不在 PATH 中，先设置 `CUDA_HOME` 指向 Toolkit 根目录。已有独立 OptiX SDK 时可直接使用 CMake，`OPTIX_ROOT` 应指向含 `include/optix.h` 的目录。

```bash
cmake -S core -B build -DCMAKE_BUILD_TYPE=Release \
  -DACOUSTIC_CUDA_ARCH=86 -DOPTIX_ROOT="$OPTIX_ROOT"
cmake --build build -j
```

构建生成 `libacoustic_core.so` 与 `optix_acoustic_trace.ptx`。部署时使用同一次构建的两个文件。Python 绑定读取 `ACOUSTIC_CORE_LIB` 定位共享库，核心只读取同目录的 PTX。

## 用 Python 采集一帧

使用 Python 3.11 或 3.12，在同一个终端中运行。已有可用环境时可跳过新建虚拟环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/bindings/python${PYTHONPATH:+:$PYTHONPATH}"
```

下面的水池示例选择阵元级后端，读取合成强度、首跳语义和四个物理分量。使用完传感器后再释放场景。

```python
import numpy as np
from acoustic_sim import (
    AcousticBackendMode, AcousticMode, AcousticOutputFlags as Out,
    AcousticPoseMotion, AcousticScene, AcousticSensor, AcousticSonarConfig,
    build_indoor_pool_pipes_scene, make_pose_matrix,
)

mask = (Out.POLAR_INTENSITY | Out.GT_SEMANTIC_INSTANCE | Out.DECOMP_DIRECT
        | Out.DECOMP_MULTIPATH | Out.DECOMP_REVERB | Out.DECOMP_NOISE)
scene = AcousticScene(cuda_device_id=0)
try:
    build_indoor_pool_pipes_scene(scene)
    config = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        backend=AcousticBackendMode.ELEMENT_HQ,
        num_elements=128, num_range_bins=512, num_beams=512,
        range_min_m=0.1, range_max_m=14.0, output_mask=mask,
    )
    sensor = AcousticSensor(scene, config)
    try:
        pose = AcousticPoseMotion(make_pose_matrix(-4.2, 0, -0.5, pitch_deg=8))
        ping = sensor.render_ping(pose)
        frame = np.stack([
            ping["polar_intensity"], ping["gt_semantic_instance"][..., 0],
            ping["decomp_direct"], ping["decomp_multipath"],
            ping["decomp_reverb"], ping["decomp_noise"],
        ]).astype(np.float32)
        assert frame.shape == (6, 512, 512) and np.isfinite(frame).all()
        print(frame.shape, frame[0].max())
    finally:
        sensor.close()
finally:
    scene.close()
```

### 六通道约定

C ABI 按输出指针提供数组，Python 返回命名字段。上例将六个平面按 `[通道, 距离格, 波束]` 堆叠。设 R 为距离格数、B 为波束数、M 为阵元数。

| 平面 | Python 字段 | 含义 |
|---|---|---|
| 0 | `polar_intensity` | 合成强度 |
| 1 | `gt_semantic_instance[..., 0]` | 首跳语义 ID，原始数组的第二个分量为实例 ID |
| 2 | `decomp_direct` | 直达回波 |
| 3 | `decomp_multipath` | 多径回波 |
| 4 | `decomp_reverb` | 体混响 |
| 5 | `decomp_noise` | 接收噪声 |

原始语义和实例数组为 `uint32[R, B, 2]`，需要无损 ID 时保留该数组。合成通道先叠加复数信号，再进行增益、饱和和对数映射。各分量分别映射，因此不能直接相加强度或用合成图减直达图求多径。Python 绑定复用部分缓冲区，跨 ping 留存数组时请复制。

其他可选输出包括扇形 RGBA 图、波束 I/Q、距离与法线真值。阵元 I/Q 为 `[M, R]`，需使用 `ELEMENT_HQ` 并显式加入 `CHANNEL_IQ`，`ALL` 不含该标志。

## 仿真能力与边界

- **成像后端**　唯一的 `ELEMENT_HQ` 使用阵元宽带子带延时求和与 Kaiser 窗。
- **场景与材质**　多个实例可共享同一网格的 BLAS，通过 TLAS 管理位姿与实例身份。刚体运动可批量更新变换，变形网格支持顶点更新。Acoustic PBR 结合声阻抗、散射和粗糙度参数，支持带 UV 的法线、粗糙度与阻抗贴图采样。相干散斑使用物体局部坐标、粗糙度、相关长度及随机种子，语义与实例编号仅用于标签。
- **传播与方向性**　支持分层声速、动态水面、多次反弹与体散射。高级配置中 `elevation_sidelobe_strength > 0` 启用有限阵高的 sinc 俯仰方向图，`elevation_fov_deg` 此时是尺度参数。中心频率的等效阵高以波长计为 1.12 / sin(半视场角)，每个子带按频率比缩放。该值来自 HF 水池拟合，发射、接收和体散射共用。强度设为零时切换到余弦加权并改变采样范围。
- **距离轴**　`CUSTOM` 保留 `range_min_m=0`。LF/HF 预设将非正起点设为 0.1 m。第 i 行中心为 `r_min + (i + 0.5) × (r_max − r_min) / R`，i 从零开始。零起点不会关闭接收链的近场门控。
- **多 GPU**　创建场景时指定 CUDA 设备，传感器归属其场景。阵元波束形成的缓存按设备管理。可在同一进程中分别建立多个设备的场景，每次 ping 在所属设备执行。

## 验证

在构建及配置 Python 环境后执行。测试包含数值和耗时断言，建议在 GPU 空闲时运行，不要使用 `python -O`。图表写入 `outputs/`，重复执行前请保留需要的历史结果。

```bash
mkdir -p outputs
python tests/verify_custom_grid.py
python tests/verify_v1_physics.py
python tests/verify_v2_physics.py
# 完整 V3 需要两块可见 GPU（设备 0 和 1），并能运行 nvidia-smi
python tests/verify_v3_element_and_stress.py
```

| 测试 | 主要检查项 |
|---|---|
| `verify_custom_grid.py` | 零起点和非零起点距离轴、预设行为 |
| `verify_v1_physics.py` | 重复性、散斑、声影、多径、传播损失与增益 |
| `verify_v2_physics.py` | 声速剖面、动态水面、变形网格、运动畸变 |
| `verify_v3_element_and_stress.py` | 阵元相位、波束宽度、多传感器压力、双卡一致性与故障注入 |

## 接入上层仿真器

1. 在宿主的构建配置中加入 `core/include`，包含 `acoustic_c_api.h`，链接共享库或按需加载符号。`AcousticSonarConfig` 需设置 `struct_size = sizeof(AcousticSonarConfig)` 和 `api_version = ACOUSTIC_API_VERSION`。`AcousticAdvancedPhysicsConfig` 也要填写自身的 `struct_size`，它没有 `api_version` 字段。
2. 用 `acoustic_create_scene_v2` 选择设备，注册声学材质、纹理和网格，用 `acoustic_upsert_instance` 复用几何。宿主把坐标转换为米制右手系，Z 向上，传感器局部轴为前 X、左 Y、上 Z，变换矩阵为行主序。
3. 创建传感器，按需设置高级物理参数。每步先更新环境和实例变换，再向 `acoustic_render_ping` 传入位姿和输出缓冲区。检查返回码，失败时用 `acoustic_get_last_error()` 读取错误。销毁顺序为传感器、场景。
4. MarisSim 将本库放在 `third_party/ocean-acoustic-fls/`。其主仓维护自己的 UE 适配层，统一构建时将库和 PTX 放入 `acoustic_core/build/`。六平面的打包及独立噪声通道是否启用由宿主适配层决定。

## 目录

| 路径 | 内容 |
|---|---|
| [core/](core/) | C ABI、场景管理、OptiX 追踪、CUDA 信号链和阵元波束形成 |
| [third_party/optix/](third_party/optix/) | 锁定版本的 NVIDIA OptiX 头文件子模块 |
| [scripts/](scripts/) | 构建脚本、可选工具链环境与本地链接工具 |
| [bindings/python/acoustic_sim/](bindings/python/acoustic_sim/) | Python 绑定、示例场景和故障模型 |
| [tests/](tests/) | 独立数值、CUDA 和 OptiX 回归测试 |

许可证见 [LICENSE](LICENSE)。OptiX 头文件遵循其上游许可。

## 声学散射与接收链路细节

使用同一次构建的动态库与同目录 PTX。场景入口 `acoustic_create_scene_v2` 与
`ACOUSTIC_API_VERSION=2` 必须匹配。使用同版头文件和 Python 绑定。传入 `AcousticSonarConfig.receiver` 启用标定接收机，空指针保留诊断检波。

- `AcousticStructure` 区分流体、弹性半空间和带流体背衬的单层各向同性弹性板。采用正传播相位，倏逝波向界面内部衰减。子带各自保留历次反射的复系数和全程载波。射线查询只裁剪最小求交距离。
- `ACOUSTIC_MAT_FLAG_LAMBERT` 在原有 v2 布局中选择 `beta`、`lambert_power` 和 `lambert_mu_db`。旧描述符从漫散射权重占比得到 β。显式模式将单站律作为漫散射功率上限，超额转回非相干 Kirchhoff 项。每个子带只在功率分配时计算一次相干衰减。
- 方向核用投影立体角积分。对每个分量，将 `x=cos²θ` 上的功率边缘分布映射到均匀半球，在该空间用关于镜面方向对称的折叠 von Mises–Fisher 分布，再映回物理方向。点状漫散射取无方向偏好的极限。镜面按声呐角分辨率展开，Kirchhoff 瓣用高斯谱的二阶矩近似。反射相位使用两端的圆平均，粗糙分量依次与已累积声压正交。随机符号取自两个物体坐标高斯相关高度场。这是保证单次功率守恒的一种相位模型。
- 对弹性薄层，第一高度场 h 给出位移相位 `−kh(cos θi + cos θo)`。令第二高度场为 s，另一个独立场为 u。两者 RMS 相同。s 的相关长度为材料参数 L，u 在物体局部 X 方向的相关长度为 0.8L，Y、Z 为 0.4L。用 `f = √0.82 s + √0.18 u` 描述成簇折角的空间分布。局部 X 是假定的纹理方向，随物体转动。普通散射位置的等效半径为 `min(3|s|, 0.80d)`，d 为板厚。
- 当 `|f| > 2.65 RMS` 时，把有限尺寸漫散射瓣绕法线旋转 π，近似未解析的折角。其等效半径为 `min(2|f|, 0.85d)`。角度集中度仍为 `(ka)²/4`。求值和续射共用同一局部方向核及相位，位置跨频带固定。方向重分配保持原有投影立体角积分与互易性。物体坐标的统计检验见 `test_surface`。模型没有移动几何交点或求解棱边绕射。纹理方向、折角阈值和半径都是 HF 训练段上的工程假设，未实测板面形貌或校准 LF。
- 角度表在临界角分段，按三项预算自适应细分，在节点间线性插值功率，直接求复相位。局部阻抗、粗糙度或声速变化时在设备上重新积分。多径从各带等权混合分布采样，复声压按完整 PDF 加权。被几何面或贴图法线遮挡的样本贡献为零。
- `tests/test_ssa.cpp` 依据 Thorsos 与 Broschat（1995）式 31、45，对照压力释放边界、小斜率、正入射下归一化的 SSA-1 方向响应。该对照不涵盖一般弹性粗糙边界。

直达、多径、体混响和阵元噪声共享六抽头分数延迟、Kaiser 窗归一化和子带复数聚焦。
`phase_aberration_rad` 表示中心频率下阵列残余曲率的相位 RMS。对等距阵元坐标 x，取
`(x² − mean(x²)) / std(x²)`，两端对称，平均相位与线性指向偏差均为零。
阵元少于三个时跳过此项。按子带频率比缩放相位，在串扰、LNA 和 DAS 之前复数旋转。
这取代原先的两项正弦残差，所有使用非零相位像差的阵列重放均可能改变。物理孔径和阵元位置不变。
`verify_receiver` 对照相同反射体的逐阵元复数响应与零曲率基线，另查逐行增益及固定增益复算。

`noise_fir_tap` 描述阵元噪声在基带的相邻距离门权重。子带聚焦会移去每个距离门的
相位，所以前一门的噪声抽头在注入时前移 `2 Δk Δr`。关闭 FIR 后不经过这一操作。
`verify_receiver` 用近零孔径、五子带检验复数一阶相关 `a/(1+a²)` 与噪声功率。
线性叠加适用于 DAS。启用 Rapp 限幅时，信号与噪声共同决定非线性放大器的驱动，
在该操作前复制三个信号通道、将第四路置零，再独立运行干净支路。

### 原生配对

R1 使用每阵元每子带相对声压 RMS 和 Philox 计数器。负尾以给定概率在检波级减去指数分布的 dB 值。
零噪实验同时关闭 `noise_rms` 和高级配置的 `ambient_noise_pressure`，保留散射与混响。
在标定电路噪声非零时，`self_noise_level` 还控制阵列端部 16 个通道的附加平台拾噪。
它是平台项与电路项在全阵列的 RMS 比值，设为 0 可单独关闭。每个通道由 1/8 共模和 7/8 独立功率组成。
相邻随机复包络在 12 个 ping 内用正弦和余弦交接，按距离门打散起点，再走同一基带 FIR 和 LNA。
这组先验描述传感器坐标下的低频漂移，时间尺度按 ping 计。没有测量证实端部实际接线。
旧环境噪声的独立路径仍使用原有平台参数。信号和噪声共享完整接收孔径。

R2 对以米为单位的曲线在距离门中心线性插值。R3 检测每行四次方压力和除以 `min(4, 束数)` 的四次方根。
高于余量阈值时按 3:1 压缩，过渡宽度 6 dB。若邻域峰值衰减为 P dB、本行请求为 L dB，联动后的请求为 max(L, P/2, P−5) dB。
控制通道只看当前 ping 的复声压和 R2，向近端取 35 mm、向远端取 29 mm，按距离门宽度就近取整并裁至有效范围。
在 1.02 m、352 行的标定网格上，强峰可作用到前 10 行和后 12 行。窗口来自实拍增益码等值区间，半耦合与 5 dB 恢复上限均为等效假设，只限制平滑之前的请求。
先缓存本次 ping，再计算控制量，不依赖后续 ping。增益下降用 attack，上升用 release，首帧用本帧目标初始化。
R3 自动增益目标下限取 ABI 允许的最小上限 −120 dB，防止极端输入令线性增益下溢。强制增益不受此限。
`acoustic_sim.agc.GainTrace` 从原生 `receiver_state` 计算 noisy/free 逐距离门声压增益统计。
切换预设或改变实际中心频率会重建接收机并恢复新建传感器的通用前端。使用设备标定的调用者应在切换后重新提交目标模式完整高级配置。同频同模式的普通更新保留高级配置。
两条独立增益记忆和强制增益接口保持原状。以上参数来自单一 HF 工况，对其他阵列和量程的有效性待验证。
放大后的声压按显示上限进行 p=2 的 Rapp 限幅，再作负尾、对数幅度映射、gamma 和 8 位量化。
分解图仍为旧诊断映射。

C 调用方将清零的 `AcousticReceiverIO` 的 `struct_size` 设为结构体大小，
`fork.enable_clean` 设为 3，`out.noise_fork = &io.fork`。
在 `snapshot` 指向的状态中填行数与两条增益输出缓冲区。SceneGT 包含原有距离法线和标签，
以及 `io.gt_surface` 的材料、粗糙度、阻抗、首跳峰值声压。空格距离为零。
同格等幅候选取较小发射序号。IQ 是 TVG 前相对复声压，逐行增益是线性声压倍率。

Python 示例假设传感器已用标定参数初始化，`pose1.timestamp_sec` 不早于首帧。

```python
first = sensor.render_ping(pose0, output_mask=29, clean=True, reset=True, noise_seed=42)
state = first["receiver_state"]
second = sensor.render_ping(pose1, output_mask=29, clean=True)
again = sensor.render_ping(pose1, output_mask=29, clean=True, restore=state)
assert second["noisy_display"].tobytes() == again["noisy_display"].tobytes()
```

`beam_iq` 为含噪 IQ。与 `clean_iq` 配对的 `clean_fixed` 复用含噪逐行增益，
`clean_free` 保留独立记忆。`polar_intensity` 和 `clean_polar` 是含噪和固定增益 DN 除以 255。
`forced_gain` 可传入连续 float32 行向量，在独立零噪传感器复算固定增益显示。
快照包含两条增益记忆、时间、种子和下一 ping 计数。更新传感器配置会复位接收机。
恢复时调用方须保证网格和标定一致。启用标定且请求配对时，返回数组可跨 ping 保存。

运行 `ctest --test-dir build --output-on-failure` 验证数值、CUDA 和 OptiX。

### 三维介质与频率响应

用 `AcousticSSPProfile.medium` 提交一帧。场景在 setter 返回前复制全部半径档。每个加载帧的秒时间戳须与姿态时间相符。声呐和球心在同一右手米制坐标系。帧内水体静止，速度供宿主平流使用。每个非零 `packet_key` 标识一个独立粒群，跨帧保持相同的抽样序列。光学示踪点不另加声源。

- `density_m4 × width_m` 是每立方米数量。每档乘球体积后求和得到 β 或固体体积分数，后者乘 2650 kg/m³ 再乘 1000 得到 mg/L。均匀球和截断抛物线球均支持，后者按球心值输入。真实谱须同时给出总量并通过三阶矩检查。
- 显式快照独占颗粒输入。空帧表示清水，传空指针恢复含旧背景和兼容云团的 SSP 设置。比较两者时将旧浑浊度和兼容云团清零。旧云团的 `backscatter_density` 解释为 m⁻¹ sr⁻¹，压力消光为 Np/m。
- 悬砂采用 [Thorne 与 Meral 的砂粒经验律](https://www.sciencedirect.com/science/article/abs/pii/S0278434307002634) 与 [Urick 黏滞滑移项](https://www.sciencedirect.com/science/article/pii/S0278434320302739)。限稀相独立近球形颗粒，滑移项只在 ka ≤ 0.3 启用。砂粒回散采用实形状因子与随机相位。
- 对半径小于 50 μm 且 ka < 0.3 的自由空气泡，用 [Commander 与 Prosperetti](https://pages.jh.edu/aprospe1/publications/PapersPublished/BubblyLiquids/Commander.pdf) 线性响应，含表面张力、热传导、黏滞和辐射阻尼。常压绝热共振半径是量级检查，真实响应随压力和热损耗变化。其余气泡用压力释放球的分波展开。散射体视为球形，忽略大泡形变。
- 逐子带由前向复振幅求被动有效波数，只将超出清水的部分计入 T。直达声线、各次反射和粒子回波均沿实际 SSP 弦段积分。单元内用球心声速和压力，抛物线分布及重叠包按稀相一阶近似线性叠加超额波数。每相每包体积分数上限 0.001，实际适用条件还要求局部总负载低、泡间耦合和多次散射可忽略。强共振密集泡幕需要替换 `medium::Independent` 闭合模型。
- 体散射在球内采样，按各半径档的复回散振幅与数密度平方根生成事件。独立相位在子带间复用。每包抽样数随每束射线数变化，范围 512 至 4096。有限视场、遮挡、传播和阵元响应会改变最终 IQ 能量。路径积分以接收相位中心为终点，沿用阵元间的末段差分延迟近似。

```python
import math
import acoustic_sim as ac

a, da, beta = 3.17e-6, 0.3e-6, 2e-8
n = beta / (4 * math.pi / 3 * a**3 * da)
bubbles = ac.AcousticRadiusSpectrum([a], [n], [da])
cell = ac.AcousticMediumCell((1, 0, -1), .12, gas_fraction=beta, bubbles=bubbles)
frame = ac.AcousticMediumSnapshot(0., [cell])
ssp = ac.AcousticSSPProfile([0], [1500], turbidity_backscatter=0, medium=frame)
# scene.set_environment(ssp) 后用相同时间戳调用 sensor.render_ping。
```

完整 GPU 调用及断言见 `tests/verify_medium.py`。多射线压力沉积以分段整数累加后按固定顺序折叠。临时存储约为每阵元每距离门 432 字节。该方法保证同一设备同一输入的归约顺序可复现。
