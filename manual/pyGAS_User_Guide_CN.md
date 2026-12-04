# pyGAS 使用手册

pyGAS 用 PyTorch 定义集体变量（CV）和偏置势。你可以在 PyDyn 中直接使用同一个 Python 模型，也可以将它导出为 GPU-Sampling 使用的模型文件。开始前记录结构的原子顺序、原子组、CV 分量与单位、周期边界和邻居截断。下文的示例参数只用于演示。

| 你要做什么 | 从这里开始 |
| --- | --- |
| 先在 CPU 上编译一个模型 | [五分钟入门](#quick-start) |
| 在 Python 中设置采样并运行 MD | [在 PyDyn 中使用 pyGAS](#pydyn) |
| 用桌面工作台组织模型构建、验证和分析 | [在 AIMatterLab 中使用 pyGAS](#aimatterlab) |
| 给 GPU-Sampling 准备模型 | [选择部署格式](#deployment)，然后[检查模型并准备运行目录](#gpumd-setup) |
| 选择偏置方法或分析已有输出 | [MetaD 与 WTMetaD](#metad)、[OPES](#opes)、[轨迹 CV 与路径监控](#cv-and-monitor) |
| 编辑和交换图工作流 | [图形工作流编辑器](#graph-editor) |

接口实现、扩展方式和按版本记录的验证结果见[开发指南](DEVELOPER_GUIDE_CN.md)。English readers can use the [English guide](pyGAS_User_Guide_EN.md)。

<a id="quick-start"></a>
## 五分钟入门

需要 Python 3.10 或更高版本和能够导入 PyTorch 的环境。从本项目的源码根目录运行下面的命令，也可以安装从本项目构建的 wheel。编译、图编辑和分析使用独立的 pyGAS 安装即可。公共 PyPI 的同名 `pygas` 是另一个软件包。

```bash
python -m pip install -e .
mkdir -p workspace/first-model
pygas compile aimlab-tools/tests/build/workflow.yaml \
  -m aimlab-tools/tests/build/model.xyz -c aimlab-tools/tests/build/GAScfg.yaml \
  --pt workspace/first-model/GASCVModel.pt --device cpu
```

如果使用 wheel，用 `python -c "import sysconfig; print(sysconfig.get_path('data'))"` 查找安装环境的数据目录。同样的三个输入位于该目录的 `share/pygas/aimlab-tools/tests/build/`，编译时传入相应路径。

这个双原子示例用配位数的平均值作为一个 CV。命令在 `workspace/first-model/` 写出 `GASCVModel.pt`、`GASCVModel.manifest.json`、`GASCVModel.build.py` 和 `GASCVModel.compile.json`。打开编译报告，确认 `ok` 为 `true`，TorchScript 保存后重载的检查为 `passed`。下次试验可换一个输出目录。想改变 CV 或偏置参数，可以把示例 YAML [导入图形编辑器](#graph-editor)。[更多 CPU 示例](../aimlab-tools/tests/README.md)

<a id="deployment"></a>
## 选择部署格式

| 运行位置 | 交给程序的内容 | 环境要求 |
| --- | --- | --- |
| PyDyn | Python 模型对象，或目标 PyDyn 能加载的模型文件 | 安装兼容的 PyDyn、pyGAS、PyTorch 和 CuPy，并使用 CUDA。 |
| GPU-Sampling，TorchScript | `.pt`、`GAScfg.yaml` 和采样运行行 | 使用能加载该 TorchScript 文件的 LibTorch/CUDA 构建。已有 CUDA 11.8 方案应在目标环境实测。 |
| GPU-Sampling，AOTInductor（AOTI） | `.pt2` 和匹配的 manifest，以及 `GAScfg.yaml` 和采样运行行 | Linux 或 WSL、启用 AOTI 的 GPU-Sampling。导出与加载端须匹配 PyTorch/LibTorch 基础版本、CUDA 主次版本、C++ ABI、GPU compute capability 和 manifest 声明的范围。项目主要验证的是 PyTorch/LibTorch 2.13.0 与 CUDA 12.9。 |

v2 工作流默认生成两种模型和 manifest，也可指定单格式。`deployment_backend` 决定运行行采用哪种。单独执行 `pygas compile` 时，如果未指定格式，生成 `.pt`。GPU-Sampling 按文件后缀选择后端。工具链不匹配或超出 manifest 中的维数、容量范围时，`.pt2` 加载会报错。把产物与原 manifest 一起移动，保留两者的名称及相对位置。张量顺序、内部精度和编译器约束见[开发指南](DEVELOPER_GUIDE_CN.md)。

<a id="pydyn"></a>
## 在 PyDyn 中使用 pyGAS

PyDyn 计算物理力并推进积分。pyGAS 提供 CV、偏置力和采样状态。PyDyn 的 `LinearCombinationForceModel` 计算物理力和偏置力之和。偏置对象在完整 MD 步结束后发布该步的采样状态和偏置力包。

在同一个 Python 环境分别安装本项目的 pyGAS 和具备组合力、步进钩子及组件 checkpoint 接口的 PyDyn。以 GitLab 上游 `main@2cbc4b8` 为接口参考。在 PyDyn 源码根目录按其说明安装 CUDA extra，例如 CUDA 12 使用 `python -m pip install -e '.[cuda12]'`。PyTorch 与 CuPy 需使用同一 CUDA 设备。[PyDyn 上游源码与安装说明](https://gitlab.com/bigd4/pydyn/-/tree/2cbc4b81117088bd4981a36db5fe0927cf76d487)

准备 ASE `atoms`、采样参数 `config`、物理力模型 `physical_model`、模拟上下文 `context`、步长 `dt` 和初始化列表 `initializers`。下例使用 NVE。手写的 `torch.nn.Module` 也可以直接交给 `PyGASForceModel`。

```python
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.neighbors import CudaNeighborList
from pydyn.state import State
from pygas import build_model
from pygas.pydyn import PyGASForceModel

model = build_model("workflow.yaml", atoms=atoms, device="cuda:0")
neighbor_list = CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc)
bias = PyGASForceModel(model, config, neighbor_list, device="cuda:0", backend="eager")
total = LinearCombinationForceModel({"physical": physical_model, "bias": bias})
evaluator = ForceEvaluator.from_model(total)
state = State().from_atoms(atoms)
sim = Simulation(state, context, dt, initializers, VelocityVerlet(evaluator), hooks=[bias])
```

从 `pygas.runtime` 导入 `SamplingConfig` 以构造 `config`。配置包括 `mode`（`cvonly`、`static`、`metad`、`wtmetad` 或 `opes`）、有序原子序数、CV 维数、邻居截断和容量。用 `tuple(int(z) for z in atoms.numbers)` 传入 Python 整数。为 MetaD 和 WTMetaD 设置沉积间隔，OPES 从模型读取 `pace`。邻居表的截断必须等于 `neighbor_rc`。每条轨迹各创建一个偏置对象，配置完成后用 `sim.run(nsteps)` 推进。

- `backend="eager"` 直接执行 Python 模型。Python 对象省略 `backend` 时在内存中编译为 TorchScript。文件输入按后缀或 manifest 选择后端。
- 支持内置非自旋 NVE、Nose–Hoover 与 Berendsen NVT，以及 MTTK NPT。约束支持 `RemoveCOMMomentum`。使用恒定正步长和同一 CUDA 设备上的 float64 三维周期几何，右手晶胞各方向胞高须大于两倍邻居截断。
- 静态偏置可使用 PyDyn 的原生 resident 路径。宿主须提供 `pydyn.dynamics.resident_api` 版本 1 和匹配当前 CUDA/PyTorch 的可选原生扩展。用一个支持候选邻居接口的 `NEPForceModel` 作物理力场，配置 `neighbor_backend="pydyn"`，为两个分量保留默认的单位权重，并在构建模拟前调用 `SharedNeighborList.bind({"physical": physical_model, "bias": bias})`。`SharedNeighborList` 从 `pydyn.neighbors` 导入。偏置使用 `mode="static"` 和 `pairs_v1` TorchScript 模型。将示例的 `backend` 改为 `"torchscript"` 或传入已保存的 `.pt`。
- 调用 `sim.prepare(backend="device")` 后，用报告的 `execution_type` 和 `native_fragments` 确认实际路径。报告列出 `Original pyGAS TorchScript forward/backward (dynamic pairs)` 时，PyDyn 的原生循环执行偏置求值。eager、AOTI、动态采样、非单位权重、开启 `retain_component_energy` 或 `debug_neighbor_checks` 等配置继续使用 Python 或 hybrid 路径。
- 在完整步结束后调用 `pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` 保存单个二进制文件。用相同配置和力权重、空 `initializer`、新的偏置实例和日志目录构建续跑对象。先调用 `pygas.pydyn.load_checkpoint(sim, path, physical_id=...)`，再初始化或运行。`physical_id` 应标识物理势及其参数，最好包含势文件哈希。使用同一模型产物，或用匹配的源码和环境重建同一模型。需要逐位可复现时，保留相同运行环境和积分执行路径。

旧的 `pydyn-pygas-pair-v1` JSON 存档需保留清单和关联文件，在原来匹配的采样环境中使用其原有加载入口恢复，例如 `pydyn.bias.load_checkpoint(sim, bias, path, physical_id=...)`。新版加载器会识别这种格式。若只迁移原子结构，应将其作为新模拟起点，偏置历史与步钟从头开始。精确迁移需要另行验证完整步状态和首个偏置力包在目标环境中的重放，再写入新路径保留源存档。

`build_model` 接收 v2 工作流 YAML 或图字典。用 ASE `Atoms` 绑定原子顺序，也可在图的 `settings.atoms_path` 中提供结构。YAML 中声明的相对依赖以 YAML 所在目录为基准。请使用可信输入，参数可包含 Python 表达式。

<a id="aimatterlab"></a>
## 在 AIMatterLab 中使用 pyGAS

AIMatterLab 是从 GPU Sampling Studio 发展而来的科学计算桌面工作台。你可以在「工具与资源 → 第三方工具包」登记指定版本的工具源码，并按该工具和目标环境所支持的方式检查、运行和查看结果。pyGAS 提供模型构建、保存模型验证、WTMetaD 重加权及 OPES 重加权四项生产入口。例如，工作台可以运行渲染好的 `build_bias.py`，把生成的模型和代表结构交给验证工具，再把通过验证的模型交给在目标环境配置好的 MD 引擎。对已有采样日志，可以单独运行重加权。

| `aimlab-tools/` 中的文件 | 用途 |
| --- | --- |
| [manifest.json](../aimlab-tools/manifest.json) | 机器读取的工具和环境声明，定义各入口的命令、输入、输出和最小检查。 |
| [SKILL.md](../aimlab-tools/SKILL.md) | 给工作台 Agent 的调用说明。 |
| [manual.md](../aimlab-tools/manual.md) | 给操作者的输入准备、参数和执行说明。 |
| [runtime-composition.md](../aimlab-tools/runtime-composition.md) | 说明模型如何交给 GPU-Sampling 或 PyDyn，以及每种组合需要的环境与验证。 |
| [tests/](../aimlab-tools/tests/README.md) | 可实际运行的小用例，包括 CPU 入口检查和单独的静态模型交接示例。 |

在工作台登记 pyGAS 的源码目录和版本，并在目标环境安装配套版本。工作台的图编辑需要与当前 pyGAS 源码匹配的适配声明。加载节点目录后，用同一任务的 CV 图和结构渲染 `build_bias.py`，再在登记的环境中运行并检查产物。若所用工作台无法读取新版目录，可在 pyGAS 自带的 `pygas gui` 编辑图，并用 `pygas compile` 编译完整图 YAML。[联用说明](../aimlab-tools/runtime-composition.md) · [AIMatterLab 项目](https://github.com/tensor4627/AIMatterLab)

## 1. CV、switch function 与 NEP 描述符机器学习 CV

### 1.1 从结构到 CV

对有周期性边界的结构，许多层先用最小镜像位移构造有向邻居边：

$$
\mathbf r_{ij}=\left[(\mathbf R_j-\mathbf R_i)\mathbf H^{-1}-\operatorname{round}\left((\mathbf R_j-\mathbf R_i)\mathbf H^{-1}\right)\right]\mathbf H .
$$

这里 `cell=H` 按行存储晶格矢量，`side_array[:,0]` 是中心原子，`side_array[:,1]` 是邻居原子。位置、晶胞和距离通常用 Å；能量用 eV；温度用 K。GPUMD 部署运行时使用 CUDA `float64`，因此保存 `.pt` 前后都应以代表性结构检查形状、有限性、原子数和原子顺序。

典型数据流是：`Neighbor` 产生边与位移 → `CV` 产生逐原子或逐结构量 → `Switch/Reduce` 变成固定长度的 `cv_now` → 偏置或记录。逐原子结果不能自动变成全局 CV；必须明确写出平均、求和、最小值或选择哪一部分。

### 1.2 平滑 switch function

switch function 把距离或标量平滑映射为 0–1 的“接触/成键程度”，既避免硬截断的力不连续，也可加权邻居。令距离或输入为 `r`。

| 层 | 公式与用途 | 参数含义 |
| --- | --- | --- |
| `MoreThanCubic` | 令 $u=\mathrm{clip}[(r-d_0)/(d_{max}-d_0),0,1]$，输出 $3u^2-2u^3$。`r` 小时为 0，大时为 1。 | `d0`：开始变化；`dmax`：达到 1。两者单位与 `r` 一致。 |
| `LessThanCubic` | 同一 $u$，输出 $1-3u^2+2u^3$。`r` 小时为 1，大时为 0。 | `d0`、`dmax` 同上，且应有 `dmax>d0`。 |
| `LessThanRational` | $x=\max[0,(r-d_0)/r_0]$，$s=(1-x^n)/(1-x^m)$，再以 cutoff 处的 $s_c$ 归一化为 $(s-s_c)/(1-s_c)$。常用于连续配位数。 | `d0`：平移；`r0`：衰减尺度；`nn`、`mm`：曲线陡峭度；`cutoff`：归一化参考位置。避免使数值恰落在分母为零处。 |
| `LessThanRationalProtect` | $s=(1+x^n)^{-1}$，用截断值归一化。范围外置零，结果限制在 [0,1]。 | `d0`、`r0`、`nn`、`cutoff`。 |
| `Mean` | $\bar x=N^{-1}\sum_i x_i$。 | 无参数；常把逐原子 CV 化为标量。 |
| `SoftMin` | $-\lambda^{-1}\log\sum_i e^{-\lambda x_i}$，是 $\min(x_i)$ 的可导近似。 | `lam` 越大越接近最小值，也越容易有数值陡峭性；`dim` 是归约维度。 |
| `Minimum1D` | $\beta/\log\sum_i\exp(\beta/x_i)$。 | `beta` 与输入同量纲；靠近零会不稳定，除非已做专门测试，不建议作为新工作的首选。 |

选择 switch 时先画出曲线，并检查其在典型键长、壳层间隙和 `neighbor_rc` 处的值。`neighbor_rc` 必须覆盖 switch/CV 的最大有效距离；否则“数学上有贡献”的邻居不会被 GPUMD 送入模型。

### 1.3 内置 CV 的目标

| 类别 | 层 | 输出与目标 |
| --- | --- | --- |
| 配位与局部有序 | `CoordNum` | 对中心原子 $i$ 输出 $C_i=\sum_j s(r_{ij})$。可再用 `Mean` 得体系平均配位。 |
| 结构序参量 | `Q4`、`Q6` | 用 switch 加权球谐 $Y_{lm}(\hat r_{ij})$ 构造 Steinhardt 序参量。`Q6` 还提供 `local_q6` 与 `global_q6`；一般可写为 $Q_l=\sqrt{4\pi/(2l+1)\sum_m|q_{lm}|^2}$。用于晶体、液体和局部取向环境区分。 |
| 四面体性 | `Tetrahedral` | 对截断内满足 $\cos\theta<0.9$ 的邻居对求和，得到 $1-3\sum(\cos\theta+1/3)^2/8$。它按截断选邻居，至少需要一条通过截断的邻边。 |
| 晶胞 | `Volume`、`CellParam6d` | `Volume` 为 $\det H/scale$；`CellParam6d` 取对称晶胞张量的六个独立分量再除以 `scale`。适合相变、应变或 NPT 响应。 |
| 局部环境 | `EnvSim` | 用参考 `.xyz` 环境和核宽度 `sigma`、正则强度 `lambda_` 比较局部环境；参考结构、原子类型和顺序都是模型的一部分。 |
| 几何/选择 | `GeoCenter`、`GroupVector`、`ZoneSelect`、`IdxSelection` | 分别用于选定原子质心、两组指定原子间的边向量、笛卡尔盒内原子、指定原子对。后 3 类常返回“值 + 索引”或边集合，必须接一个明确的下游计算，不能直接当最终 CV。 |
| 二面角与距离 | `Torsion`、`PeriodicTorsion`、`PairwiseDistanceMean` | 二面角以弧度输出；`PeriodicTorsion` 用最小镜像键向量，更适合周期体系。`PairwiseDistanceMean.forward` 给出平均最近邻距离。两者均采用 GPUMD/ASE 的行晶格向量约定，可在 CPU 或 CUDA 上运行；周期镜像选择会脱离 autograd，但最终笛卡尔重构保留晶胞梯度。 |
| 熵与分布 | `PairEntropy`、`Wasserstein1D` | `PairEntropy` 从高斯平滑的径向分布函数积分二体熵；参数为 `sigma`、积分区间 `r_ic/r_oc`、网格 `dx`。`Wasserstein1D` 用 KDE/直方图比较一维分布，适合把分布变化变成标量距离。 |
| 判别器 | `GaussianDiscriminator` | 对二维输入计算两高斯类别的后验概率；`mu1/mu2` 与 `cov1/cov2` 必须由训练/标注数据得到且协方差正定。 |

### 1.4 基于 NEP 描述符的机器学习 CV

`NEPDescriptor3b` 与 `NEPDescriptor3bOptimized` 生成每个原子的固定长度二体/三体描述符，而不是自动给出一个“已经训练好”的 CV。给定 cutoff $r_c$，其平滑截断为

$$
f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]\quad(r\le r_c),\qquad x=2r/r_c-1 .
$$

对中心原子 $i$、邻居类型 $t$，二体特征为

$$
G^{(2)}_{i,n,t}=\sum_{j\in t}f_c(r_{ij})T_n(x_{ij}),
$$

其中 $T_n$ 是 Chebyshev 多项式。对两个邻居 $j<k$，三体特征累加

$$
G^{(3)}_{i,n,l,(t,u)}=\sum_{j<k} f_c(r_{ij})f_c(r_{ik})T_n(x_{ij})T_n(x_{ik})P_l(\cos\theta_{jik}),
$$

其中 $P_l$ 是 Legendre 多项式，邻居类型对 $(t,u)$ 无序。输出形状为 `(N,F)`，其中

$$
F=n_{radial}n_{types}+n_{ang\_radial}n_{ang\_l}\,n_{pairs},\quad n_{pairs}=n_{types}(n_{types}+1)/2 .
$$

参数含义：`cutoff` 是描述符可见半径；`n_radial` 控制二体径向分辨率；`n_ang_radial` 与 `n_ang_l` 控制三体径向/角向分辨率；`atomic_types` 固定元素到类型槽位的映射。`Optimized` 与普通版本目标相同，但用矩方法减少显式三体组合，适合大邻居数。

把描述符变成 ML-CV 时，仍需**明确定义并保存**后处理，例如：逐原子 descriptor → 按原子组平均/求和 → PCA、线性权重、神经网络或 `GaussianDiscriminator` → 一维/多维 CV。训练集、标签、归一化均值/方差、原子组、特征顺序和最终 reducer 都应成为 TorchScript buffer 或伴随 YAML 的可追溯资料。NEP 描述符对平移和全局旋转的构造不变性有帮助；但它不自动保证对原子重新排序、部分 PBC 或超出 cutoff 的环境鲁棒。先做平移/包裹等价结构、空邻居、原子顺序和 GPU 邻居表一致性测试。

<a id="metad"></a>
## 2. MetaD 流程与偏置类型

### 2.1 MetaD 的工作方式

MetaD 不改变 CV 的定义，而是在已经访问的 CV 区域累积势能，从而推动体系离开已采样区域。对当前 CV $\mathbf s$ 和历史中心 $\mathbf s_k$，普通高斯偏置为

$$
V(\mathbf s)=\sum_k w_k\exp\left[-\frac12\sum_{a\in A}\frac{\Delta s_{a,k}^2}{\sigma_a^2}\right].
$$

`sigma[a]` 是第 `a` 个 CV 的 hill 宽度；`weight` 是高度（eV）；`scale[a]==0` 时该分量不参加高斯距离计算，但仍会写入 `cv_now` 和历史，不能把它误认为“从模型删除”。周期 Gaussian 类对差值做周期包裹。用以零为中心的区间求最短周期差，例如弧度角用 `[-π, π]`。构造器的 `pdl` 指定周期差值区间。

模型继承 `MetaDProcedure` 或 `WTMetaDProcedure`，在 `_cal_bias` 内返回“偏置能量、当前 CV”。基类对位置和晶胞求梯度，自动写入力 $\mathbf F=-\partial V/\partial\mathbf R$、virial、`bias` 和 `cv_now`。因此 CV 图必须可导，且输出维数必须等于 `GAScfg.yaml:cv_size`。

推荐流程：

1. 固定结构、原子顺序、CV 定义、单位、边界、周期性、`neighbor_rc/max_neighbors` 和 `cv_size`。
2. 用 `pygas.export_model_bundle` 导出所选 `.pt`、`.pt2` 或两种格式，再重新加载实际部署的产物。
3. 对代表性结构运行 `pygas-check-gpumd-contract`；检查 bias、CV、力和 virial 的键、形状、dtype、有限性与力方向，并核对 `.pt2` manifest 的版本和动态范围。
4. 生成匹配的 `simulation/GAScfg.yaml` 和 `results/run.in.snippet`，然后才在目标 CUDA/libtorch/GPUMD 构建上做最小运行。

偏置线路使用 `GASMD MODEL ../simulation/GAScfg.yaml`（`MODEL` 可为 `.pt` 或 `.pt2`，部署也接受 `MetaD` 别名）。`GAScfg.yaml` 至少需使 `n_atoms`、`cv_size`、`neighbor_rc`、`max_neighbors`、各 interval 和 `max_cv_nums` 与模型及计划步数一致。

### 2.2 可用偏置

| 偏置层 | 作用 | 关键参数与何时使用 |
| --- | --- | --- |
| `MetaDGaussianBias` | 标准 MetaD，固定高度高斯 hill。 | `sigma`、`weight`、`scale`。 |
| `MetaDPDGaussianBias` | 标准 MetaD 的周期 CV 版本。 | 用 `pdl` 指定周期差值。为每个分量给出以零为中心的差值区间。 |
| `WTMetaDGaussianBias` | Well-tempered MetaD；历史 bias 越高，新 hill 越低：$w_k=w\exp[-V_k/(k_BT(\gamma-1))]$。 | `temp>0`、$\mathrm{bias\_factor}=\gamma>1$、`sigma`、`weight`。适合希望后期逐步收敛而非无界填平的情形。 |
| `WTMetaDGaussianCachedWeightsBias` | 缓存沉积权重的精确 WTMetaD。 | 只适用于 append-only 历史；省去每步重复计算 tempering 指数，但不减少高斯求和。 |
| `WTMetaDGaussianCachedHistoryBias` | 缓存内部 dtype 历史和权重的精确 WTMetaD。 | 设 `cast_history_internal_dtype=False`；历史必须只追加，已存长度变化时重建缓存。 |
| `MetaDGaussianCutoffBias` / `WTMetaDGaussianCutoffBias` | 显式启用的紧支撑近似。 | `cutoff_factor` 表示径向距离 $\sqrt{\sum_a(\Delta s_a/\sigma_a)^2}$，不是平方后的指数阈值；范围外 hill 贡献严格设为零。 |
| `MetaDGaussianNeighborListBias` / `WTMetaDGaussianNeighborListBias` | cutoff 加 CV 空间 Verlet 邻居表。 | `skin_factor>0`；新增历史或归一化 CV 位移达到一个 skin 时重建，内层 cutoff 仍逐步判断。 |
| `MetaDGaussianGridBias` / `WTMetaDGaussianGridBias` | 二维、非周期的预计算 bias/梯度网格。 | 是近似且与 restart 前缀绑定：网格边界须覆盖采样 CV，内嵌初始历史长度须匹配加载前缀；后续 append-only hills 会增量更新。 |
| `FFWTPDMetaDGaussianBias` | 周期 CV 的 well-tempered 版本。 | 同 WTMetaD，另用 `pdl` 指定差值区间。 |
| `FlexibleWallBias` | 在下界外与上界外分别施加二次墙。 | `lb/ub` 为起始边界，`lk/uk` 为力常数，`lstep/ustep` 为随历史长度移动的边界，`lgrow/ugrow` 为力常数增长。固定等边界/常数可实现 umbrella。 |

墙的实现可写成 $V_{wall}=\frac12k_l\min(s-l,0)^2+\frac12k_u\min(u-s,0)^2$。随着已存 CV 数 `h`，边界会变为 `lb+h*lstep`、`ub+h*ustep`；力常数也可按增长项改变。墙是约束采样域的工具，不会自动修复 CV 不充分或 hill 参数不当的问题。

不要预设 cutoff、CV 空间邻居表或网格一定更快。GPU 上一维/二维的稠密高斯求和可能只是很小的融合工作，而 `nonzero`、索引 gather、缓存判断和插值会增加 kernel 启动开销。应在代表性 hill 数量下同时测完整已保存模型和目标 GPU-Sampling 可执行文件；先沿轨迹验证 bias 与 CV 梯度，再在代表结构上验证原子力和 virial。cutoff 与网格即使测得误差很小也仍是近似；只有上面两个缓存 WTMetaD 变体保留完整高斯求和。

#### 选择加速方法

两个 WT 缓存类保留完整高斯求和。使用 CachedHistory 时设置 `cast_history_internal_dtype=False`，并在相同内部精度下比较。历史应只追加。保存已预热的缓存模型前调用 bias 子模块的 `reset_cache()`，随后保存、重载并验证。Grid 是二维非周期近似，使用前核对边界、非零 `scale`、初始历史以及 bias、力和 virial。含模型内状态的缓存、CV 空间邻居表和网格导出为 `.pt`。使用能构建对应类的手写脚本。

### 2.3 输出、重加权与判断

GPU-Sampling 的 `GASCVlog.txt` 记录当前偏置、各 CV 和平均偏置力。`GASGaussian.txt` 每次沉积写一行当步偏置和 CV 中心。分别用 `cv_log_interval` 和 `cv_storage_interval` 设置间隔。续跑时使用原模型、匹配的原子结构和 hill 历史，将历史作为 `GASMD` 或 `MetaD` 行的可选第四项。从文本历史续跑与连续运行可能有微小差异。

对 well-tempered Gaussian 模型可用：

```text
pygas reweight MODEL_OR_MANIFEST results/GASGaussian.txt analysis/fes.yaml \
  --rbias-out analysis/GASrGaussian.txt --fes-out analysis/GASFES.txt \
  --png-out analysis/FES.png
```

示例将三个结果写到已有的 `analysis/`。输入 `.pt2` 时，命令从配对 manifest 读取 WTMetaD 参数，可以在 CPU 上完成重加权。`fes.yaml` 必须给出与 CV 维数相同长度的 `grid_min`、`grid_max`、`grid_bins`，可额外给 `rct_stride`、`cv_labels`、`max_free_energy`。不要把 `GASCVlog.txt` 直接当作 hills 文件；若要由一维 CV log 恢复 hills，先按存储/日志 interval 和 bias 相位做验证。

FES 平滑不等于收敛。至少报告 hill 数、网格、周期处理、采样覆盖、独立轨迹重叠、75%–100% 曲线差异、尾部 hill 高度和有效样本量。只在各自已采样区域稳定而没有跨势垒往返时，不能据此报告全局自由能差。

<a id="opes"></a>
## 3. PLUMED 风格 OPES

OPES 用压缩的核表示已采样的分布。GPU-Sampling 从 `644f53e7` 起可在沉积步恢复当时施加的偏置力。运行前核对目标二进制的版本。PyDyn 的单文件完整步存档见[在 PyDyn 中使用 pyGAS](#pydyn)。

### 3.1 设置 OPES

OPES 把核中心、宽度、高度和更新统计量传给下一步。使用 GPU-Sampling 时，在运行目录的 `run.in` 中加入 OPES 指令。模型与配置路径相对于该目录。

```text
OPES MODEL ../simulation/GAScfg.yaml [OPES_STATE.pt]
```

给出第四参数时，它会覆盖 `opes_state_path`：GPU-Sampling 从该文件读取，并把后续精确 checkpoint 原位写回同一路径。若需保留源 checkpoint，请先复制后再续跑。

手写模型继承 `OPESProcedure` 并实现 `_cal_cv(pos, cell, side_array)`，在配置中提供 `Settings.cv_size` 和 `OPES`。能量用 eV，温度用 K。`sigma` 和周期边界按各 CV 的原生单位输入。

### 3.2 `METAD`、`EXPLORE` 与核压缩

`mode: METAD` 估计重加权后的无偏分布，使用

$$
V_n(\mathbf s)=k_BT(1-1/\gamma)\log[P_n(\mathbf s)/Z_n+\epsilon].
$$

`mode: EXPLORE` 估计已采样的 well-tempered 目标分布，核高度不带重加权因子，偏置前因子改为 $\gamma-1$。前者目标是尽快得到稳定的重加权自由能估计；后者允许偏置持续变化，更适合先探索未知体系或诊断退化 CV。两者都按 PLUMED 顺序跳过第一次更新、在 `pace` 步沉积、应用 Silverman 宽度缩放，并用递归矩匹配融合邻近高斯核。融合使活动核数通常远小于沉积次数；`compression_threshold: 0` 会关闭融合并显著增加成本。

至少明确记录：`mode`、`temperature`、`barrier`、`bias_factor`、`pace`、`sigma` 或 `ADAPTIVE`、`sigma_min`、每一维 `periodic_min/periodic_max`、`compression_threshold`、`fixed_sigma`、`recursive_merge` 和 `no_zed`。非周期分量把同一维的两个周期边界设为相同值。`epsilon`、`kernel_cutoff` 和 `adaptive_sigma_stride` 未给出时采用 PLUMED 的默认关系；`calc_work` 与 PLUMED 的 `CALC_WORK` 一样默认关闭。

当前实现支持单 walker 的 `OPES_METAD` 和 `OPES_METAD_EXPLORE` 数学路径、完整核求和、混合周期 CV、`EXTRA_BIAS` 模型钩子、排除区、核融合和精确状态续跑。PLUMED 的 MPI multiple walkers、实验性核邻居表以及 `OPES_EXPANDED` 尚未实现，不能把这些用法标成等价。

`_cal_extra_bias` 必须返回已由其他机制实际施加到动力学上的附加偏置能。OPES 会把它加入沉积与重加权权重，但不会替它施加力；只在该 hook 内定义 wall 是无效用法。

### 3.3 输出、精确续跑和重加权

`GAScfg.yaml` 的 OPES 专用字段包括 `opes_max_kernels`、`opes_state_interval`、`opes_state_path`、`opes_kernels_path`、`opes_stop_on_status` 和 `opes_stop_status`。运行时写出：

- `OPES_COLVAR`：带 `#! FIELDS` 的时间序列，含 `bias`、有序 CV、`extra_bias`、`rct`、`zed`、`neff`、`nker`、`work`、排除区、状态和沉积/融合诊断。
- `OPES_KERNELS`：每次实际沉积的中心、宽度、高度和 log-weight；这是审计记录，不是精确状态。
- `OPES_STATE.pt.xyz` 保存同一个完整步的原子结构和速度。自定义 `opes_state_path` 时，在完整状态路径后追加 `.xyz`。
- `OPES_STATE.pt` 保存核、统计量、模型参数元数据和下一步编号。支持沉积步精确恢复的 GPU-Sampling 还会写入该步实际施加的偏置能、原子偏置力和九项偏置 virial。

`opes_state_interval` 控制周期存档。当前 GPU-Sampling 也会在每段 `run` 结束和状态触发停止时写出配对文件。设为 0 只关闭周期存档。`dump_restart` 独立控制普通原子输出。

#### 续跑

1. 建立新的运行目录。复制上一段同一完整步的 `OPES_STATE.pt` 和 `OPES_STATE.pt.xyz`，将配对结构复制为 `model.xyz`。沿用原模型、力场、原子顺序和系综所需的独立重启状态。
2. 在 `run.in` 的 OPES 行末尾加上复制后的状态路径，例如 `OPES ../simulation/GASCVModel.pt ../simulation/GAScfg.yaml OPES_STATE.pt`。GPU-Sampling 从该路径读档，后续也写回该路径。
3. 用短程续跑核对步号、CV、偏置、核计数和原子轨迹。沉积当步先用旧核计算力，再更新核。新存档恢复该步保存的偏置力，从 `next_step` 起继续求值。

如果写文件中断并导致配对不一致，可尝试将残留的 `<state>.xyz.previous` 与当前状态配对，随后核对几何和步号。format 2 对应一个经典构型，PIMD 的各珠没有独立的采样历史存档。

核容量用尽时，从最后一对完整文件续跑。TorchScript 可增大 `opes_max_kernels` 后读取较小的存档。`.pt2` 的核容量固定，先按新容量重导出并验证。

#### 重加权

PLUMED 的 `rct`/`c(t)` 与 `zed` 只是收敛诊断，不能作为重加权偏移。自由能面使用每帧瞬时总偏置的 umbrella 权重 $w_t\propto\exp[\beta(V_t+V_t^{extra})]$：

```text
pygas opes-reweight results/OPES_COLVAR analysis/opes-fes.yaml \
  --fes-out analysis/OPES_FES.txt --npz-out analysis/OPES_FES.npz \
  --png-out analysis/OPES_FES.png --summary-out analysis/OPES_FES_summary.json
```

输入列名以日志的 `#! FIELDS` 为准。GPU-Sampling 当前使用 `cv_0`、`cv_1`，PyDyn 使用 `cv0`、`cv1`。输出 PNG 无需图形界面。

`opes-fes.yaml` 需给出 `cv_columns`、`temperature`、`bins`、`lower`、`upper`。用 `periodic` 指定各维周期性，缺省各维按非周期处理。若模型有额外偏置，加入 `extra_bias_columns: [extra_bias]`。报告有效样本量、有限网格覆盖率、分块 FES 差异和独立重复，而不只展示平滑等高线。

### 3.4 OPES flooding 与路径探索

Flooding 仍使用同一个 OPES 状态机，但模型需覆写 `_cal_excluded_region(cv)`，使过渡区返回非零值并禁止在那里沉积核。可同时覆写 `_cal_status(cv)` 与 `_cal_committor(cv)`，例如规定 `-1=源盆地、0=过渡区、1=目标盆地`。同时设置 `opes_stop_on_status: true` 和 `opes_stop_status: 1` 后，GPU-Sampling 命中目标盆地时会保存重启文件并停止。默认 `opes_stop_status: 0` 会在任意非零状态停止，包含示例中的源盆地。分析配置中的 `target_status` 应使用同一个目标码。

多条独立 flooding 轨迹可用：

```text
pygas opes-flooding results/run-*/OPES_COLVAR --config analysis/flooding.yaml \
  --summary-out analysis/OPES_flooding_summary.json \
  --png-out analysis/OPES_flooding_times.png
```

`flooding.yaml` 必须给出 `temperature` 与 `time_step`；其中 `time_step` 是每个 MD step 的物理时间，不是相邻日志行的时间间隔。分析沿真实 `step` 时间轴积分 $\exp(\beta V)$，直到首次命中目标，因此不等间隔输出也有明确语义。只有在过渡区确实不受偏置、源/目标盆地定义经过边界测试、轨迹相互独立且有足够成功事件时，才能解释为动力学结果。

<a id="cv-and-monitor"></a>
## 4. 记录 CV、监控路径与准备 GPU-Sampling 运行

### 4.1 在已有轨迹或无偏 MD 中记录 CV

| 用法 | 输入和输出 |
| --- | --- |
| 离线标注已有轨迹 | 将模型和 ASE 可读轨迹交给 `analyze_trajectory.py`，可输出扩展 XYZ、CSV 和 CV 随帧变化图。 |
| 在 GPU-Sampling 中只记录 CV | 用 `Monitor MODEL GAScfg.yaml` 加载 CVOnly 模型。日志只含 CV 值，从初始帧开始按 `cv_log_interval` 记录，默认文件为 `MonCVlog.txt`。 |
| 使用工作区工具生成的 CVOnly 运行行 | `GASMD MODEL GAScfg.yaml` 调用 `CVOnlyProcedure`，偏置、力和 virial 均为零，日志仍含 GASMD 的偏置和平均偏置力列。需要独立 `Monitor` 时，手动修改运行行。 |

在任务目录运行下例，将模型的固定长度输出附到每帧结构。把示例的 3 Å 截断换成模型实际设置。

```bash
SKILLS_ROOT=$(python -c 'from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)')
python "$SKILLS_ROOT/pygas-analyze-trajectory/scripts/analyze_trajectory.py" \
  simulation/GASCVModel.pt results/trajectory.xyz --cutoff 3.0 --attach structure \
  --output analysis/annotated.extxyz --csv analysis/cv.csv --plot analysis/cv-time.png
```

检查原子顺序、输出分量顺序及代表性构型的 CV。逐原子输出用 `--attach atom`。一维输出的长度可能恰好等于原子数，请明确指定附加方式。`.pt2` 需要配套 manifest 和 `--device cuda`。离线 OPES 从空状态开始按所选帧更新。要查看实际 MD 的偏置和步号，请读原始 `OPES_COLVAR`。

### 4.2 用 PathSampling 或 FFS 监控到达事件

手写监控模型继承 `TorchPathSampling` 并实现 `_cal_commitor(pos, cell, side_array)`。它输出标量 `status` 和一维 `commitor`（接口固定拼写），分量数等于 `GAScfg.yaml` 的 `cv_size`。用 `PathSampling MODEL GAScfg.yaml` 或 `FFSampling MODEL GAScfg.yaml` 加载。

在已核对的 GPU-Sampling 构建上，日志首列为引擎判定的事件码，后面是 `commitor` 各分量。事件码 `+1` 为达到目标，`-1` 为返回或失败，`0` 为继续。终止帧恰逢日志间隔时可能出现两行。

- 按 `target_stage` 规则，`target_stage <= 1` 会在模型状态非零时停止。若 `target_stage > 1`，状态达到或超过目标则成功停止，状态返回 0 则按失败停止。
- 启用 `ffs_enabled` 后，引擎按 `ffs_cv_index` 指定的 CV 分量和目标/失败界面判断。界面比较包含等号，失败界面由 `ffs_stop_on_fail` 控制。

先用源盆地、目标盆地、恰在界面上及界面两侧的代表结构检查停止行为，再运行长轨迹。[状态与配置字段](../agents/skills/pygas-build-monitor-model/references/monitor-contract.md)

<a id="gpumd-setup"></a>
### 4.3 检查模型并准备运行目录

在 `workspace/<任务名>/` 中保存源结构（`input/`）、构建源码（`build/`）、模型与共享配置（`simulation/`）、原始输出（`results/`）和后处理（`analysis/`）。

在任务目录检查已保存的模型。以下以 CVOnly 的 TorchScript 文件为例。将截断和 CV 维数换成实际值。MetaD 用 `--mode bias`，OPES 用 `--mode opes` 并指定 `--kernel-capacity`。选择 `.pt2` 时还要在匹配环境中传入 `--device cuda`。

```bash
SKILLS_ROOT=$(python -c 'from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)')
python "$SKILLS_ROOT/pygas-check-gpumd-contract/scripts/validate_model.py" \
  simulation/GASCVModel.pt input/model.xyz --mode cvonly --cutoff 3.0 --cv-size 1
```

确认报告的 `ok` 为 `true`。建任务时可用 `manage_workspace.py init` 生成 `simulation/GAScfg.yaml` 与 `results/run.in.snippet`，已有任务也可用 `write_gascfg.py`。两者支持 `--help`。若现有 `.pt2` 和 manifest 使用自定义文件名，请在 `simulation/` 保留原名和相对位置，再手动核对运行行。工作区导入助手改名时会保留 manifest 原文。

在 `results/` 中准备实际的 `model.xyz`、力场及 `run.in`，将采样行加入物理势和积分配置。模型与配置的相对路径从运行目录解析。先在该目录用目标二进制跑短例，检查 CV、偏置、实际邻居数和预期存档。邻居超容量和 OPES 核耗尽会报错。MetaD 的 hill 缓冲溢出可能只打印提示，因此还要确认实际沉积次数。[部署配置和检查项](../agents/skills/pygas-check-gpumd-contract/SKILL.md)

<a id="graph-editor"></a>
## 5. 图形化工作流编辑器（graph-gui）

### 5.1 启动与全局设置

使用 `python -m pip install PATH_TO_WHEEL` 安装 wheel，或在源码目录执行 `python -m pip install -e .`。安装后，从任务的工作目录启动编辑器。

```text
pygas gui --open
```

浏览器打开本地编辑器。顶部的 **Language** 下拉框可在中文和 English 间切换，标签在两种语言中都保持 `Language`；右侧的圆角开关可切换浅色/深色模式。

点击 **Global configuration** 可设置仓库目录、work root、workspace、任务名、结构路径、邻居 cutoff/容量和产物路径。使用 wheel 自带资源时，work root 默认是启动目录下的 `workspace/`。使用源码检出时，默认是所选仓库下的 `workspace/`。workspace 默认等于 work root，也可以是它的子目录。Windows 下可用 **Browse** 选择文件夹。配置生成和构建后的模型验证会调用随安装包分发的辅助脚本，产物写入 `workspace/<task>/`。

### 5.2 从结构生成模型

1. 在 **Global configuration** 中指定结构、任务目录、邻居截断和容量。选择 `metad`、`cvonly` 或 `opes`。`metad` 需要一个 Bias 节点，`cvonly` 和 `opes` 省去该节点。OPES 参数填在 `settings.opes`。
2. 连好 Inputs、Neighbor、CV 和 Outputs。先点输出端口，再点兼容的输入端口。逐原子或逐邻边的结果通常要经 Reduce 才能作为固定长度的 CV。`cv_size` 按分量数计算，例如 `CellParam6d` 贡献 6 个分量。
3. 用 **Save YAML + Markdown** 保存可编辑的 `workflow.yaml` 和供阅读的 `workflow.md`。保存时也会生成构建脚本。修改 YAML 后重新加载并保存。
4. 选择产物格式与部署后端，再用 **Build and validate model bundle**。v2 可选择 `.pt`、`.pt2` 或两种一起生成。编辑器构建后检查部署后端对应的文件。交付两种格式时，分别验证两个文件。AOTI 需要[匹配的 Linux/CUDA 工具链](#deployment)。

默认把构建脚本、模型、manifest、`GAScfg.yaml` 和采样片段写到 `simulation/`。设置一个模型文件名主干来定位 `.pt`、`.pt2` 和 manifest。`run.in.snippet` 的位置可在项目设置里修改。把采样行加入 `results/run.in` 时，检查各路径在运行目录中能否找到。

### 5.3 下载完整图与导入本地 YAML

在 **Global configuration** 面板顶部点击 **下载完整 YAML**，浏览器下载 `workflow.yaml`；点击 **导入本地 YAML** 选择文件即可恢复图。这两个动作只交换图数据，保留 v2 图的完整 settings、节点及参数、连线顺序和 metadata；不要求本机有结构文件，也不创建任务、脚本、配置或模型。已有服务器路径 **Load YAML**、**Save**、**Build** 仍用于本机交接，其结构和工作区要求继续适用。

全局配置还可显式填写 `dtype_expr`、`device_expr`、`max_cv_nums`、`cast_history_internal_dtype` 和 `settings.scientific_metadata` JSON；OPES 模式可填写 `opes_kernel_capacity` 及完整 `settings.opes` JSON。未声明字段保持原有默认语义。下载 YAML 不会把引用的结构和参考文件一并打包。

<a id="compile-workflow"></a>
### 5.4 在当前节点编译 YAML

将图 YAML、结构、已有的 `GAScfg.yaml` 和参考文件放到配有目标 PyTorch 环境的机器上。以下各行展示一种用法。

```text
pygas compile CV.yaml
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --device cpu
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --pt2 fast.pt2 --device cuda:0
```

第一条使用当前目录的 `model.xyz` 和 `GAScfg.yaml`，生成 `GASCVModel.pt` 及配套文件。`-m/-c` 可指定其他输入，`--pt/--pt2` 选择格式和输出路径。命令行相对路径以当前目录为准，图的依赖以 YAML 所在目录为准。只编译 `.pt` 时默认用图指定的设备，选择 `--pt2` 时默认用 CUDA。用 `--device` 可覆盖。用新路径保存独立版本，明确要替换已有产物时使用 `--overwrite`。

| 输出 | 含义 |
| --- | --- |
| 选定的 `.pt/.pt2` | 未选择的格式不生成。 |
| 各输出同 stem 的 `.manifest.json` | 对应 ABI、环境、科学 metadata 和哈希；`.pt2` 必须配对部署。 |
| `<主输出stem>.build.py` | 完整渲染类与导出入口，输入哈希不变时可独立重跑。 |
| `<主输出stem>.compile.json` | 实际输入、覆盖值、依赖与输出记录。 |

主输出优先取 `.pt2`，否则取 `.pt`。源码与 compile 记录放在主输出旁。报告中的 `pygas_*` 来源条目记录 `pygas/base/*.py`、编译器、渲染器及节点目录解析的冻结哈希。输入、依赖或项目实现变化后，从 YAML 重新编译。

结构 N 与图 CV 维数必须分别等于 GAScfg 的 `n_atoms/cv_size`；显式 cutoff、`max_neighbors`、`max_cv_nums` 或 OPES 核容量冲突时硬错误。`max_cv_nums` 未声明时由 GAScfg 提供。外部 ABI 保持 `float64`，内部 float32 选择仍可保留。`EnvSim.atoms_path` 绑定本次结构，`ref_path` 等参考必须携带；动态 `EnvSim.ref_path` 无法解析为路径字面量时必须列出 `settings.dependencies`，否则拒绝编译。其他任意表达式的隐藏文件读取无法通用静态发现，须由使用者完整声明。保留原子顺序和化学原子序数，不替换为势函数类型编号。

例如在 YAML 中记录依赖：

```yaml
settings:
  dependencies:
    - EnvSimReferences.xyz
    - reference_weights.npy
```

`--pt2` 需要项目当前 Linux/CUDA/PyTorch 2.13.0 工具链及匹配的 CUDA、C++ ABI、GPU compute capability；生产加载端还需匹配 LibTorch。环境错误或有状态 MetaD 缓存/邻居表/网格 AOTI 请求会失败，不回退 `.pt`。只需兼容产物时选 `--pt`。

编译完成后，请按[部署检查](#gpumd-setup)验证保存的模型、配置采样行，再用目标引擎运行短例。`pygas compile` 只读取输入并执行构建和保存后自检。

### 5.5 常见排错顺序

1. 图校验失败：检查是否只有一个 Inputs/Neighbor/Outputs，端口连接是否完整，CVOnly/OPES 是否误放 Bias，MetaD 是否漏 Bias，以及 OPES 的维数、周期边界和 sigma 是否显式匹配。
2. build 失败：先检查层参数、原子组和 reducer，确认最终 `cv_size` 与所有 `sigma/scale/pdl` 长度一致。
3. contract 失败：检查所选模型文件和适用的 manifest、结构原子数/顺序、cell 是否可逆、cutoff 覆盖范围及输出形状。
4. GPUMD 才失败：检查部署的 CUDA/libtorch 兼容性、真实邻居表、`max_neighbors`、`GAScfg.yaml` interval 和 `run.in` 路由；CPU 通过不足以证明部署成功。

## 开跑前核对

- 保存工作流和构建源码。验证计划加载的每种产物，保持 `.pt2` 与 manifest 配对。
- 核对 CV 分量、单位、原子顺序、邻居截断与历史容量。用目标引擎运行短例并检查日志。
- 续算时保留同一步的原子与采样状态。新版 OPES 使用 `OPES_STATE.pt` 与配对的 `.xyz`。MetaD 使用原模型与匹配的 hill 历史。
- 分析时记录实际使用的输出列、时间或步号、采样覆盖和误差。自由能收敛需要独立的轨迹证据。
