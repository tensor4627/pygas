# pyGAS 新手说明书

开发者请同时参阅[仓库开发指南](DEVELOPER_GUIDE_CN.md)：它统一说明整个仓库的架构、数据/状态接口、扩展方式、GPU-Sampling 对接、测试证据和已知限制；本文侧重用户使用与科学定义。

pyGAS 用 PyTorch 定义集体变量（CV）和偏置势。同一个模型可以作为 Python 对象交给 PyDyn，也可导出成 GPU-Sampling 使用的 `.pt` 或 `.pt2`。一个完整任务应放在 git 忽略的 `workspace/<任务名>/` 中。源结构副本放在 `input/`，模型和共享 `GAScfg.yaml` 放在 `simulation/`，原始 GPUMD 输出放在 `results/`。`results/run.in.snippet` 与执行用的 `results/run.in` 保留在运行目录。轨迹标注、CV-time 图和自由能分析放在 `analysis/`。

> 科学参数不是软件默认值：原子组、元素/索引顺序、单位、周期性、邻居截断、CV 边界和 FES 网格都必须由使用者给出并记录。本文的公式说明计算含义，不替你选择这些参数。

### 部署产物与 CUDA 兼容性

原有 `GASCVModel.pt` 的生成逻辑、`forward(Dict[str, Tensor])` ABI、旧 workflow/build script/`run.in` 均保持不变。workflow v2 可用 `export_model_bundle` 在同一 stem 下额外生成 `GASCVModel.pt2` 与 `GASCVModel.manifest.json`；GPU-Sampling 按 `.pt`/`.pt2` 后缀选择 loader，不改变命令的位置参数。显式选择 `dual` 时三份文件原子化生成；原有单独生成 `.pt` 的流程不受 `.pt2` 构建成败影响。

`.pt2` 是 Linux CUDA 部署二进制，不是跨平台交换格式。生成端与加载端必须精确匹配 PyTorch/LibTorch 基础版本、CUDA 主次版本、C++ ABI 和 GPU compute capability，并满足 manifest 中的 dtype、原子/CV 数、邻居/history/OPES 容量范围；不匹配时硬错误，不能静默回退。PyTorch 2.13.0 有官方 cu129 包，因此 CUDA 12.9 是主要 AOTI 环境；没有 2.13 cu118 包，所以 CUDA 11.8 继续使用现有 `.pt` 兼容线路。其他 CUDA 版本也可各自生成匹配的 `.pt2`，不能把 cu129 产物拿到 cu118/cu132 loader 中复用。

Bias/CVOnly 的 `.pt2` 输入顺序为 `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums`，输出为 `cv_now, bias, forces, virial`；Monitor 为三个结构 tensor 到 `status, commitor`；OPES 还显式传入/返回 8 个 exact-state tensor。export 路径使用函数式显式梯度并为断开的输入生成零梯度，不再需要 `0 * positions/cell` 保持图联通；旧 TorchScript 代码中的兼容写法仍保留。

PyTorch 2.13/cu129 的 OPES AOTI 路径会强制关闭 Inductor 的 buffer reuse 与 inplace buffers，避免初始步等零值标量诊断复用同一输出存储。该正确性选项不能被调用者覆盖，并写入 manifest 的 `aoti_compile_options`；其他 route 保持用户指定/default 编译选项。构建后仍执行严格数值自检，不降低容差，也不回退到 TorchScript。

### MetaD 加速策略与环境

2026-10-10 的发布候选在 cu129 环境下通过了短程 MD、历史重启及 132 项 pyGAS 回归。CUDA 11.8 等其他目标环境需要单独验证。构建版本和验证范围见[开发指南第 14.5 节](DEVELOPER_GUIDE_CN.md#evidence)。

在项目源码根目录激活目标 PyTorch 环境，执行 `python -m pip install -e '.[test]'`。现有构建脚本继续使用其指定的 bias 类和精度。标准模型可选用 AOTI 导出。

| 用法 | 相对原 `.pt` 环境的增量 |
| --- | --- |
| 两个精确 WTMetaD 缓存类生成 `.pt`，交给 `GASMD` | 无新增第三方依赖或 C++ ABI；继续使用可加载该 TorchScript 的原 PyTorch/LibTorch/CUDA 环境，包括既有 CUDA 11.8 路线。旧环境仍需做保存后合约与实际 MD 验证。 |
| 标准无缓存模型生成 `.pt2` | Linux/WSL、项目当前支持的 PyTorch/LibTorch 2.13.0、匹配 CUDA 主次版本/C++ ABI/GPU compute capability；项目主要验证栈为 cu129 + CUDA 12.9。GPUMD 需启用 `ENABLE_GAS_AOTI=ON` 并重新构建，产物必须与 manifest 配对。 |

缓存、CV 邻居表和网格类含模型内状态，当前只支持 TorchScript；`export_model_bundle` 请求这些类的 `aoti` 或双格式时立即报错，不能自动改用 `.pt`。仅请求 `formats=('torchscript',), deployment_backend='torchscript'` 可保存 bundle；也可继续独立 `torch.jit.script`/`torch.jit.save`。

精确路线优先选择 `WTMetaDGaussianCachedWeightsBias`，或选择 `WTMetaDGaussianCachedHistoryBias` 并设置 `Settings.cast_history_internal_dtype: false`。两者保留完整高斯求和；后者只与相同内部 dtype 的旧模型等价。启用内部 float32 属于另一次精度选择。历史只能追加，长度不变时不能改写历史内容；每次 deposition 仍会重建完整缓存。保存预热过的模型前调用对应 bias 子模块的 `reset_cache()`，再保存、重新加载并验证；验证后不要把已预热实例重新覆盖原部署文件。GPUMD 重启使用原始 `.pt`、匹配的结构与 `GASGaussian.txt`。

Cutoff 和 CV NeighborList 属于显式近似，NeighborList 只与相同 cutoff 核等价。Grid 是实验性的二维非周期近似：`scale` 两项必须有限且非零，初始网格必须匹配历史前缀；当前 CV 或新 hill 越界立即报错。Grid 另行插值的梯度并非双线性插值能量的严格导数，需要单独验证 force/virial。这些新类不提供周期 WTMetaD 核，不能直接替换 `FFWTPDMetaDGaussianBias`；使用手写 build script，不假设图编辑器已有对应节点。

加速测试工具的完整选项用以下入口查看：`python tools/benchmark_metad_model.py --help`（给定模型、结构、history prefix 的模型调用比较）、`python tools/prepare_metad_benchmark.py --help`（准备 GPUMD prefix 算例）、`python tools/run_metad_benchmarks.py --help`（运行端到端比较）。输出写入任务 `workspace/<task>/analysis/` 或 `results/`，计时与误差必须采用相同结构、历史、模型精度和势函数。

### 可运行的入门示例

[AimLab 示例](../aimlab-tools/tests/README.md) 提供最小输入及运行脚本。可以在 CPU 上体验图编译、模型验证、WTMetaD 重加权和 OPES 重加权。每个示例在独立的输出目录生成产物。

### 在 Python 和 PyDyn 中使用模型

可通过 `python -m pip install PATH_TO_PYGAS_WHEEL` 安装 pyGAS，或在源码根执行 `python -m pip install -e .`。新代码从 `pygas.base` 导入模型组件，从 `pygas.export` 导入 `export_model_bundle`、`ArtifactRunner`。旧的 `base.*`、`tools.*` 和 `entrypoints.*` 继续转发到同一实现。独立使用构建和导出接口只需要 pyGAS 环境。

对接 PyDyn 时，先安装该项目的 pyGAS 0.2 系列 wheel，再从具有外部采样插件接口的 PyDyn checkout 安装 `python -m pip install -e '.[sampling,cuda12]'`。CUDA 11 环境可选择对应的 `cuda11` extra。按实际环境匹配 PyTorch、CuPy、CUDA 及 PyDyn 原生组件。`pydyn.sampling` 继续导出兼容 API，`pydyn-sampling` 与 `python -m pydyn.sampling` 继续启动工作流和分析命令。使用历史 `pydyn.bias` 的交付按其版本化消费者另行配置。详见 [联用接口](../aimlab-tools/runtime-composition.md)。

`build_model` 接收可信的工作流 YAML、图字典或手写 `torch.nn.Module`。传入 ASE `Atoms` 可绑定实际结构和原子顺序，也可使用图中的 `settings.atoms_path`。YAML 中显式声明的依赖路径字面量以 YAML 所在目录为基准，内存构建保留可供查看的模型类源码。与组件或构建变量重名时，内存构建和生成源码使用相同的 `Workflow_` 前缀。图参数可含 Python 表达式，应使用自己编写或已审核的输入。

```python
import pygas
from pygas.integrations.pydyn import BiasedForceEvaluator, PyGASForceModel

model = pygas.build_model("workflow.yaml", atoms=atoms, device="cuda:0")
bias = PyGASForceModel(model, config, neighbor_list, device="cuda:0", backend="eager")
evaluator = BiasedForceEvaluator(base_evaluator, bias)
# 将 evaluator 用于 PyDyn 的系综，并将同一个 bias 加入 Simulation.hooks。
```

`config` 是 `pygas.runtime.SamplingConfig`。按实际模型指定 `mode`（`cvonly`、`static`、`metad`、`wtmetad` 或 `opes`）、有序原子序数、CV 维数、邻居截距和容量。MetaD/WTMetaD 还需设置沉积间隔，OPES 的 pace 来自模型设置。例中的 `neighbor_list` 使用同一截距，`base_evaluator` 提供物理力。每条轨迹使用自己的 bias 实例和历史。

显式选择 `backend="eager"` 时，PyDyn 在 CUDA 上直调内存中的 Python 模型，支持无法脚本化的手写模型。省略 `backend` 时，传入 `nn.Module` 走兼容的内存 TorchScript 路径，传入 artifact 路径按后缀或 manifest 选择后端。静态原生 resident 路径要求原始 `pairs_v1` TorchScript 模型及符合条件的 PyDyn 配置。PyDyn 插件要求真实 CuPy/PyTorch CUDA，支持内置非自旋 NVE、两种内置 NVT 和 MTTK NPT。需要向 GPU-Sampling 交付时，对可导出的模型另外运行 `pygas compile` 或 `pygas.export.export_model_bundle`，按目标工具链验证所选产物。

续跑时使用配对的 PyDyn 和采样 checkpoint，并核对模型、后端和状态步号。保留使用原始 `.pt` 生成的 checkpoint 对应的模型文件。旧版内存 TorchScript checkpoint 的模型哈希可能随 Python 类路径改变，恢复时保留原环境或单独验证兼容性。

如果已有包含 `meta/settings/modules/pipeline` 的旧式 YAML，可用以下工具生成 TorchScript 构建脚本。它支持 `WTMetaD`、`MetaD` 和 `AddForce`。历史 `MetaDObs`、`MetaCell` 需要原版过程类。相对结构和模型路径以命令的工作目录为基准。省略 `-o` 时输出源码，指定 `--run` 时执行生成的脚本并保存 `.pt`。该工具使用可信配置，供维护旧项目。新工作流请使用后文的图 YAML。

```text
python -m pygas.tools.yaml_to_build legacy.yaml -o build.py --run
```

如果已有包含 `meta/settings/modules/pipeline` 的旧式 YAML，可用以下工具生成 TorchScript 构建脚本。它支持 `WTMetaD`、`MetaD` 和 `AddForce`。历史 `MetaDObs`、`MetaCell` 需要原版过程类。相对结构和模型路径以命令的工作目录为基准。省略 `-o` 时输出源码，指定 `--run` 时执行生成的脚本并保存 `.pt`。该工具使用可信配置，供维护旧项目。新工作流请使用后文的图 YAML。

```text
python -m pygas.tools.yaml_to_build legacy.yaml -o build.py --run
```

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
| `LessThanRationalProtect` | $s=(1+x^n)^{-1}$，同样按 cutoff 归一化；`r>cutoff` 时强制为 0，并裁剪到 [0,1]。 | 参数与上行相同；需要硬性安全截断时优先选它。 |
| `Mean` | $\bar x=N^{-1}\sum_i x_i$。 | 无参数；常把逐原子 CV 化为标量。 |
| `SoftMin` | $-\lambda^{-1}\log\sum_i e^{-\lambda x_i}$，是 $\min(x_i)$ 的可导近似。 | `lam` 越大越接近最小值，也越容易有数值陡峭性；`dim` 是归约维度。 |
| `Mininum1D`（旧拼写） | $\beta/\log\sum_i\exp(\beta/x_i)$。 | `beta` 与输入同量纲；靠近零会不稳定，除非已做专门测试，不建议作为新工作的首选。 |

选择 switch 时先画出曲线，并检查其在典型键长、壳层间隙和 `neighbor_rc` 处的值。`neighbor_rc` 必须覆盖 switch/CV 的最大有效距离；否则“数学上有贡献”的邻居不会被 GPUMD 送入模型。

### 1.3 内置 CV 的目标

| 类别 | 层 | 输出与目标 |
| --- | --- | --- |
| 配位与局部有序 | `CoordNum` | 对中心原子 $i$ 输出 $C_i=\sum_j s(r_{ij})$。可再用 `Mean` 得体系平均配位。 |
| 结构序参量 | `Q4`、`Q6` | 用 switch 加权球谐 $Y_{lm}(\hat r_{ij})$ 构造 Steinhardt 序参量。`Q6` 还提供 `local_q6` 与 `global_q6`；一般可写为 $Q_l=\sqrt{4\pi/(2l+1)\sum_m|q_{lm}|^2}$。用于晶体、液体和局部取向环境区分。 |
| 四面体性 | `Tetrahedral` | 在 `cutoff` 内对同一中心的邻居对累加 $(\cos\theta+1/3)^2$，实现值为 $1-3\sum(\cos\theta+1/3)^2/8$。需要足够的邻居，且应自己检验归一化是否符合研究定义。 |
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

## 2. MetaD 流程与偏置类型

### 2.1 MetaD 的工作方式

MetaD 不改变 CV 的定义，而是在已经访问的 CV 区域累积势能，从而推动体系离开已采样区域。对当前 CV $\mathbf s$ 和历史中心 $\mathbf s_k$，普通高斯偏置为

$$
V(\mathbf s)=\sum_k w_k\exp\left[-\frac12\sum_{a\in A}\frac{\Delta s_{a,k}^2}{\sigma_a^2}\right].
$$

`sigma[a]` 是第 `a` 个 CV 的 hill 宽度；`weight` 是高度（eV）；`scale[a]==0` 时该分量不参加高斯距离计算，但仍会写入 `cv_now` 和历史，不能把它误认为“从模型删除”。对周期 CV，用每个 `[min,max]` 的 `cv_wrap` 做周期最短差。

模型继承 `MetaDProcedure` 或 `WTMetaDProcedure`，在 `_cal_bias` 内返回“偏置能量、当前 CV”。基类对位置和晶胞求梯度，自动写入力 $\mathbf F=-\partial V/\partial\mathbf R$、virial、`bias` 和 `cv_now`。因此 CV 图必须可导，且输出维数必须等于 `GAScfg.yaml:cv_size`。

推荐流程：

1. 固定结构、原子顺序、CV 定义、单位、边界、周期性、`neighbor_rc/max_neighbors` 和 `cv_size`。
2. workflow v1 按原方式保存 `torch.jit.script(model)` 得到 `.pt`；workflow v2 可调用 `export_model_bundle` 原子化生成 `.pt`、`.pt2` 和 manifest。两种流程都要重新加载实际保存的部署产物。
3. 对代表性结构运行 `pygas-check-gpumd-contract`；检查 bias、CV、力和 virial 的键、形状、dtype、有限性与力方向，并核对 `.pt2` manifest 的版本和动态范围。
4. 生成匹配的 `simulation/GAScfg.yaml` 和 `results/run.in.snippet`，然后才在目标 CUDA/libtorch/GPUMD 构建上做最小运行。

偏置线路使用 `GASMD MODEL simulation/GAScfg.yaml`（`MODEL` 可为 `.pt` 或 `.pt2`，部署也接受 `MetaD` 别名）。`GAScfg.yaml` 至少需使 `n_atoms`、`cv_size`、`neighbor_rc`、`max_neighbors`、各 interval 和 `max_cv_nums` 与模型及计划步数一致。

### 2.2 可用偏置

| 偏置层 | 作用 | 关键参数与何时使用 |
| --- | --- | --- |
| `MetaDGaussianBias` | 标准 MetaD，固定高度高斯 hill。 | `sigma`、`weight`、`scale`。`clamp_factor` 仅为旧 build script 保留；这个精确旧类目前不会据此截断。 |
| `MetaDPDGaussianBias` | 标准 MetaD 的周期 CV 版本。 | 在普通参数外提供每个 CV 的 `cv_wrap=[[min,max],...]`。行数必须与 CV 全维度一致。 |
| `WTMetaDGaussianBias` | Well-tempered MetaD；历史 bias 越高，新 hill 越低：$w_k=w\exp[-V_k/(k_BT(\gamma-1))]$。 | `temp>0`、$\mathrm{bias\_factor}=\gamma>1$、`sigma`、`weight`。适合希望后期逐步收敛而非无界填平的情形。 |
| `WTMetaDGaussianCachedWeightsBias` | 缓存沉积权重的精确 WTMetaD。 | 只适用于 append-only 历史；省去每步重复计算 tempering 指数，但不减少高斯求和。 |
| `WTMetaDGaussianCachedHistoryBias` | 缓存内部 dtype 历史和权重的精确 WTMetaD。 | 设 `Settings.cast_history_internal_dtype: false`；历史必须只追加，已存长度变化时重建缓存。 |
| `MetaDGaussianCutoffBias` / `WTMetaDGaussianCutoffBias` | 显式启用的紧支撑近似。 | `cutoff_factor` 表示径向距离 $\sqrt{\sum_a(\Delta s_a/\sigma_a)^2}$，不是平方后的指数阈值；范围外 hill 贡献严格设为零。 |
| `MetaDGaussianNeighborListBias` / `WTMetaDGaussianNeighborListBias` | cutoff 加 CV 空间 Verlet 邻居表。 | `skin_factor>0`；新增历史或归一化 CV 位移达到一个 skin 时重建，内层 cutoff 仍逐步判断。 |
| `MetaDGaussianGridBias` / `WTMetaDGaussianGridBias` | 二维、非周期的预计算 bias/梯度网格。 | 是近似且与 restart 前缀绑定：网格边界须覆盖采样 CV，内嵌初始历史长度须匹配加载前缀；后续 append-only hills 会增量更新。 |
| `FFWTPDMetaDGaussianBias` | 周期 CV 的 well-tempered 版本。 | 同 WTMetaD，另有 `cv_wrap`。 |
| `OPESGaussianBias` | 旧的 append-only、OPES-like 兼容层，不等价于 PLUMED OPES。 | 只用于复现旧模型；新计算使用第 3 节的 `OPESProcedure` 与独立 `OPES` 键。导出别名为 `LegacyOPESGaussianBias`。 |
| `OPESPDGaussianBias` | 上述旧兼容层的周期版本。 | 只用于旧模型；导出别名为 `LegacyOPESPDGaussianBias`。 |
| `FlexibleWallBias` | 在下界外与上界外分别施加二次墙。 | `lb/ub` 为起始边界，`lk/uk` 为力常数，`lstep/ustep` 为随历史长度移动的边界，`lgrow/ugrow` 为力常数增长。固定等边界/常数可实现 umbrella。 |

墙的实现可写成 $V_{wall}=\frac12k_l\min(s-l,0)^2+\frac12k_u\min(u-s,0)^2$。随着已存 CV 数 `h`，边界会变为 `lb+h*lstep`、`ub+h*ustep`；力常数也可按增长项改变。墙是约束采样域的工具，不会自动修复 CV 不充分或 hill 参数不当的问题。

不要预设 cutoff、CV 空间邻居表或网格一定更快。GPU 上一维/二维的稠密高斯求和可能只是很小的融合工作，而 `nonzero`、索引 gather、缓存判断和插值会增加 kernel 启动开销。应在代表性 hill 数量下同时测完整已保存模型和目标 GPU-Sampling 可执行文件；先沿轨迹验证 bias 与 CV 梯度，再在代表结构上验证原子力和 virial。cutoff 与网格即使测得误差很小也仍是近似；只有上面两个缓存 WTMetaD 变体保留完整高斯求和。

### 2.3 输出、重加权与判断

偏置运行的 `GASCVlog.txt` 每行依次是：`bias, CV_0, ..., CV_(D-1), mean_bias_force`。`GASGaussian.txt` 是每次 deposition 的 hill 记录：`bias, CV_0, ...`，不是常规 CV 轨迹；重启时把它作为第三个参数传给 GPUMD 路由。

对 well-tempered Gaussian 模型可用：

```text
pygas reweight MODEL_OR_MANIFEST results/GASGaussian.txt analysis/fes.yaml
```

它会输出 `GASrGaussian.txt`、`GASFES.txt` 和 `FES.png`（路径也可在 CLI 覆盖）。`fes.yaml` 必须给出与 CV 维数相同长度的 `grid_min`、`grid_max`、`grid_bins`/`grid_num`，可额外给 `rct_stride`、`cv_labels`、`max_free_energy`。不要把 `GASCVlog.txt` 直接当作 hills 文件；若要由一维 CV log 恢复 hills，先按存储/日志 interval 和 bias 相位做验证。

FES 平滑不等于收敛。至少报告 hill 数、网格、周期处理、采样覆盖、独立轨迹重叠、75%–100% 曲线差异、尾部 hill 高度和有效样本量。只在各自已采样区域稳定而没有跨势垒往返时，不能据此报告全局自由能差。

## 3. PLUMED 风格 OPES

GPU-Sampling 的 OPES 如需精确续算，请用目标工作负载核对连续与分段结果。本次两碳 NVE 对照中，在沉积步保存的结构与 OPES 状态恢复后，C++ 引擎重新计算了力，后续 CV 相差约 2.88×10⁻⁸。旧版和新版模型均复现。此例在未沉积步保存通过 10⁻¹⁰ 对照。PyDyn 使用独立的配对 checkpoint，见上文的 Python 模型章节。

### 3.1 为什么使用独立 `OPES` 键

成熟 OPES 不是把 MetaD hill 高度公式换掉即可。它需要保存压缩后的核中心、宽度和高度，以及 `counter`、`sum_weights`、`sum_weights2`、`Zed`、KDE 归一化、自适应宽度统计和首次更新标志。`OPESProcedure` 因而使用独立的状态字典 ABI；GPU-Sampling 的运行行为使用：

```text
OPES MODEL simulation/GAScfg.yaml [results/OPES_STATE.pt]
```

给出第四参数时，它会覆盖 `opes_state_path`：GPU-Sampling 从该文件读取，并把后续精确 checkpoint 原位写回同一路径。若需保留源 checkpoint，请先复制后再续跑。

旧的 `GASMD`/`MetaD` 路线及 `cv_traj`/`bias_traj` 语义保持不变，OPES 状态也不能与 `GASGaussian.txt` 互换。模型继承 `OPESProcedure` 并实现 `_cal_cv(pos, cell, side_array)`。初始化配置必须包含 `Settings.cv_size` 和 `OPES` 映射；能量单位为 eV，温度为 K，`sigma` 和周期边界使用各 CV 的原生单位。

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
- `OPES_STATE.pt` 保存核、统计量、模型参数元数据和下一步编号。支持沉积步精确恢复的 GPU-Sampling 还会写入该步实际施加的偏置能、原子偏置力和九项偏置 virial。

支持这项修复的 GPU-Sampling 在完整步写出一对文件，默认名为 `OPES_STATE.pt` 和 `OPES_STATE.pt.xyz`。自定义 `opes_state_path` 时在同一路径后追加 `.xyz`。续算时将这份原子文件复制为新运行目录的 `model.xyz`，在 `OPES` 指令末尾指定配对的状态文件。普通 `dump_restart` 保留自己的输出周期。早期 GPU-Sampling 使用同一步的 `restart.xyz` 配对，安排周期存档时应将 `opes_state_interval` 与 `dump_restart` 设为相同间隔。若核容量耗尽，增大容量后从最后一对完整步文件续跑。

在支持该恢复功能的 GPU-Sampling 构建上，载入配对文件后，积分器先使用上次已施加的偏置，再从 `next_step` 继续求值和更新。沉积当步的力来自沉积前的核，存档的核已经包含本次更新。早期存档缺少该步的力，旧恢复路径会按存档核重算。需要逐步重现历史轨迹时，选用含已施加力的配对存档；只有早期存档时，应从更早的已知起点重放并核对轨迹。该能力取决于生成和读取存档的 GPU-Sampling 版本，升级 Python 包或重导出模型无法补回旧存档缺失的力。
原子 restart 的晶胞、位置、质量和速度使用 17 位有效数字写出。验收时比较核计数、步号、逐步偏置、坐标、速度及张量状态，并考虑 binary64 的单位换算误差。

PLUMED 的 `rct`/`c(t)` 与 `zed` 只是收敛诊断，不能作为重加权偏移。自由能面使用每帧瞬时总偏置的 umbrella 权重 $w_t\propto\exp[\beta(V_t+V_t^{extra})]$：

```text
pygas opes-reweight results/OPES_COLVAR analysis/opes-fes.yaml \
  --fes-out analysis/OPES_FES.txt --npz-out analysis/OPES_FES.npz \
  --png-out analysis/OPES_FES.png --summary-out analysis/OPES_FES_summary.json
```

命令会自动创建各输出文件的父目录，并用无界面的 Agg 后端生成 PNG，因此可直接用于终端、WSL 和 CI。

`opes-fes.yaml` 需给出 `cv_columns`、`temperature`、`bins`、`lower`、`upper` 和 `periodic`；若模型有额外偏置，再给 `extra_bias_columns: [extra_bias]`。报告有效样本量、有限网格覆盖率、分块 FES 差异和独立重复，而不只展示平滑等高线。

### 3.4 OPES flooding 与路径探索

Flooding 仍使用同一个 OPES 状态机，但模型需覆写 `_cal_excluded_region(cv)`，使过渡区返回非零值并禁止在那里沉积核。可同时覆写 `_cal_status(cv)` 与 `_cal_committor(cv)`，例如规定 `-1=源盆地、0=过渡区、1=目标盆地`。`GAScfg.yaml` 中启用 `opes_stop_on_status: true` 后，GPU-Sampling 在命中目标状态时写出 OPES 和原子重启文件再停止。

多条独立 flooding 轨迹可用：

```text
pygas opes-flooding results/run-*/OPES_COLVAR --config analysis/flooding.yaml \
  --summary-out analysis/OPES_flooding_summary.json \
  --png-out analysis/OPES_flooding_times.png
```

`flooding.yaml` 必须给出 `temperature` 与 `time_step`；其中 `time_step` 是每个 MD step 的物理时间，不是相邻日志行的时间间隔。分析沿真实 `step` 时间轴积分 $\exp(\beta V)$，直到首次命中目标，因此不等间隔输出也有明确语义。只有在过渡区确实不受偏置、源/目标盆地定义经过边界测试、轨迹相互独立且有足够成功事件时，才能解释为动力学结果。

## 4. CVOnly、FFS 与 PathSampling

### 4.1 CVOnly：不施加 bias 的 CV 记录器

`CVOnlyProcedure` 只实现 `_cal_cv(pos, cell, side_array)`。它返回 `cv_now`，并固定写入零标量 `bias`、零 `(N,3)` `forces` 和零 9 分量 `virial`。因此它应通过 `GASMD model.pt GAScfg.yaml` 作为“零 bias 的 CV logger”运行，而不是拿去驱动 MetaD 或当作路径监视器。

适用场景包括：先确认 CV 是否区分状态、为已有轨迹打标签、比较不同结构的 CV，或在无偏 MD 中输出 CV。逐原子 `(N,)` 或 `(N,F)` 输出时，要在任务清单中注明 `level: atom`；固定结构向量则注明 `level: structure`、分量顺序、单位和 reducer。

离线轨迹标注示例：

```text
python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py \
  simulation/GASCVModel.pt results/trajectory.xyz \
  --output analysis/annotated.extxyz --csv analysis/cv.csv \
  --plot analysis/cv-time.png --cutoff <neighbor_rc> --attach structure
```

该脚本会逐帧生成有向 ASE 邻居表、提取 `cv_now`（或 monitor 的 `commitor`），并检查原子数、元素顺序、固定形状和有限值。`--attach atom` 与 `--attach structure` 不是可由一维长度 `N` 自动可靠推断的科学选择，需显式指定。

### 4.2 PathSampling 和 FFS：独立的 monitor ABI

路径采样和前向通量采样需要继承 `TorchPathSampling`，实现 `_cal_commitor(pos, cell, side_array)`。它们不是 `CVOnlyProcedure` 的别名，也不接收 MetaD 历史。模型必须返回：

| 输出键 | 要求 |
| --- | --- |
| `commitor` | 一维固定长度 `float64` 张量；长度严格等于 `GAScfg.yaml:cv_size`。拼写是已部署 C++ ABI 的固定拼写。 |
| `status` | 可转换为标量整数的张量，表示当前状态。 |

运行行分别为 `PathSampling model.pt GAScfg.yaml` 和 `FFSampling model.pt GAScfg.yaml`。monitor 的 `GASCVlog.txt` 列为 `status, commitor_0, ...`；终止帧若恰逢日志 interval，可能重复。

科学上，PathSampling 用 `commitor`/状态表辨认盆地与过渡路径；FFS 用一组有序界面追踪从 A 到 B 的罕见事件通量。无论哪种方法，都应把状态真值表写进 build script 或任务 YAML，例如 `-1=盆地 A, 0=过渡, 1=盆地 B`，并测试每个盆地、每条边界和边界两侧的微扰。

> 历史 monitor 合同记录过 Path/FFS 的 C++ overload、`target_stage` 解析及非零 `status` 终止语义问题；这些记录不能作为以后修订版仍存在相同缺陷的证明。对生产 FFS，必须读取实际目标分支与提交，并在对应 GPU-Sampling 构建上做小作业，确认停止步与日志列；不要仅凭 Python 单元测试判定算法已正确执行。

### 4.3 统一的任务布局与检查

创建任务时可使用：

```text
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py init <task> \
  --structure <structure.xyz> --workspace workspace --mode bias|cvonly|path|ffs|opes \
  --cv-size <D> --neighbor-rc <rc> --max-neighbors <K>
```

它创建 `input/`、`simulation/`、`results/`、`analysis/`、`task.yaml`，并为所选模式生成 `GAScfg.yaml` 与正确的 `run.in.snippet`。随后必须对选定的 `.pt`/`.pt2` 部署产物和代表性结构运行保存模型验证，而非只确认 build script 运行结束。`max_neighbors` 要基于实际密度留安全余量；邻居或 OPES 核容量不足都会触发显式硬错误，不能把失败轨迹用于分析。

正式项目 Skill 位于 `agents/skills/`，随对应实现的 wheel 和 sdist 分发。`.agents/` 和 `.codex/` 用于保存私有开发 Skill。wheel 安装后可用 `python -c "from importlib.metadata import distribution; print(distribution('pygas').locate_file('agents/skills'))"` 查找辅助脚本目录。使用开发分支的 Skill 前，先确认所用实现提供该 Skill 要求的 API。

只执行所请求的阶段：独立 `pygas compile` 按第 5.4 节完成选定产物和 exporter selfcheck，后续部署步骤独立编排；模型构建需保存、重载和代表性合同检查；离线标注需验证实际输出；GPUMD handoff 还需审阅配置和运行行；执行、重启、部署就绪或科学等价声明需对应的目标构建与运行验证。仅建工作区或准备 handoff 不自动运行 MD、提交集群任务、重建 FES 或宣称收敛。开发改动仍须执行相关本机功能/GPU 回归、双后端重启和性能/内存验收；普通单后端使用不自动扩大为全部开发测试。

复用当前任务已给出的科学选择并记录来源，只对缺失或冲突且影响科学含义的选择澄清。覆盖已有科学属性需明确授权，`--overwrite` 开关本身不是授权；可用不冲突的输出名满足请求时保留原数据。完整 v2 默认双产物不变，明确指定的单格式任务按请求执行；选定 `.pt2` 的失败不能静默换成 `.pt`。检查结果分别报告 `passed`、`failed`、`blocked`、`not_run`，缺少必需证据时不宣称完整部署交付通过。重建 FES 与证明收敛是不同交付，局部稳定不能证明全局 FES。

`cv_storage_interval`、`cv_change_interval` 和 `cv_log_interval` 必须为正；`debug_interval=0` 关闭调试。目标实现支持 `opes_state_interval=0` 关闭周期状态保存，但精确重启交付仍须采用正间隔并与 `dump_restart` 配对，验证确定性续跑。

## 5. 图形化工作流编辑器（graph-gui）

### 5.1 启动与全局设置

使用 `python -m pip install PATH_TO_WHEEL` 安装 wheel，或在源码目录执行 `python -m pip install -e .`。安装后，从任务的工作目录启动编辑器。

```text
pygas gui --open
```

浏览器打开本地编辑器；旧表单式编辑器仍在 `/builder`。顶部的 **Language** 下拉框可在中文和 English 间切换，标签在两种语言中都保持 `Language`；右侧的圆角开关可切换浅色/深色模式。

点击 **Global configuration** 可设置仓库目录、work root、workspace、任务名、结构路径、邻居 cutoff/容量和产物路径。使用 wheel 自带资源时，work root 默认是启动目录下的 `workspace/`。使用源码检出时，默认是所选仓库下的 `workspace/`。workspace 默认等于 work root，也可以是它的子目录。Windows 下可用 **Browse** 选择文件夹。配置生成和构建后的模型验证会调用随安装包分发的辅助脚本，产物写入 `workspace/<task>/`。

### 5.2 组图、连线与生成

在左侧点击卡片添加节点：`Inputs`、`Neighbor`、`CV`、`Switch`、`Reduce`、`Bias`、`Outputs`。`Inputs` 和 `Outputs` 是可恢复的 Flow 节点；若误删，可在 Flow 分类再次加入。选择 `metad` 模式时图必须有一个 Bias；选择 `cvonly` 或 `opes` 时禁止旧 Bias 节点。`opes` 模式在全局配置中编辑显式 `settings.opes`，生成继承 `OPESProcedure` 的模型和独立 `OPES` 运行行。所有模式都必须恰有一个 Inputs、一个 Outputs 和一个 Neighbor。

连接方式是点击输出圆点，出现跟随鼠标的虚线后，再点击兼容的输入圆点。单击节点可修改其层和参数；单击连线可在右侧看到起点/终点及端口类型，并可在那里断开。删除节点会删除与它相连的边；按 Escape 可取消正在连接的线。底部画布可拖动浏览较大的流程，连线拥有比可见笔画更宽的点击判定区。

图编译器按 CV 输出元数据计算最终 `cv_size`，而不是按接入 Collect 的连线条数计数。例如 `CellParam6d` 直接接入时贡献 6 个分量，Reduce 节点固定贡献 1 个分量。原子数或边数相关的动态输出必须先接 Reduce；只有在明确知道固定形状时，才可在工作流节点上记录正整数 `output_size`。

保存和构建的顺序：

1. 填写结构路径和必要参数，连好从 Inputs 到 Outputs 的完整数据流。
2. **Save** 保存可移植的 `workflow.yaml`，同时生成易读的 `workflow.md`。
3. 如需查看代码，使用 **Generate**；图会渲染为静态 `simulation/build_model.py`。
4. 使用 **Build** 生成 `.pt`，并自动做一次 contract validation。成功后仍要在目标 CUDA/libtorch/GPUMD 环境做最小测试。

每个任务会生成：

| 文件 | 用途 |
| --- | --- |
| `workflow.yaml` | 规范、可手工修改的图和参数来源；适合提交与协作。 |
| `workflow.md` | 由 YAML 渲染的节点、连线和配置摘要。 |
| `simulation/build_model.py` | 由图生成的可审查 build script。 |
| `simulation/GASCVModel.pt` | 构建后交给 GPUMD 的 TorchScript 模型。 |
| `simulation/GASCVModel.pt2` | workflow v2 可生成的 Linux/CUDA AOTInductor 包。 |
| `simulation/GASCVModel.manifest.json` | 双产物 ABI、科学参数、动态范围、环境和哈希记录。 |
| `simulation/GAScfg.yaml` | 与 CV 维数、邻居表和路由匹配的配置。 |
| `simulation/run.in.snippet` | 放进真实 `run.in` 的模式正确命令。 |

可以在编辑器外修改 `workflow.yaml` 的参数，再点击 **Load YAML** 读取并重新渲染。不要把机器专属的绝对路径写进可共享 YAML；编辑器会保存任务相对的输出路径。生成脚本是 YAML 的渲染结果，长期维护时应优先修改 YAML，再重新生成。

### 5.3 下载完整图与导入本地 YAML

在 **Global configuration** 面板顶部点击 **下载完整 YAML**，浏览器下载 `workflow.yaml`；点击 **导入本地 YAML** 选择文件即可恢复图。这两个动作只交换图数据，保留 v1/v2、完整 settings、节点及参数、连线顺序和 metadata；不要求本机有结构文件，也不创建任务、脚本、配置或模型。已有服务器路径 **Load YAML**、**Save**、**Generate**、**Build** 仍用于本机交接，其结构和工作区要求继续适用。

全局配置还可显式填写 `dtype_expr`、`device_expr`、`max_cv_nums`、`cast_history_internal_dtype` 和 `settings.scientific_metadata` JSON；OPES 模式可填写 `opes_kernel_capacity` 及完整 `settings.opes` JSON。未声明字段保持原有默认语义。下载 YAML 不会把引用的结构和参考文件一并打包。

### 5.4 在当前节点编译 YAML

把 YAML、结构、已有 `GAScfg.yaml` 和参考文件带到已分配节点，在目标 PyTorch 环境安装 pyGAS 后执行：

```text
pygas compile CV.yaml
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --device cpu
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --pt2 fast.pt2 --device cuda:0
```

第一条命令读取**调用目录**的 `model.xyz/GAScfg.yaml`，只输出该目录的 `GASCVModel.pt`。`-m/-c` 覆盖输入；`--pt/--pt2` 选择实际格式与精确输出路径，可分别使用不同名称。CLI 相对路径以调用目录为基准，图中依赖以 YAML 目录为基准；仅编译 `.pt` 且未指定 `--device` 时沿用图的设备设置，`--pt2` 默认 CUDA，均可由 `--device` 覆盖。CUDA 默认值是部署设备绑定，不改变 CV 科学定义；报告分别记录 `original_device_expr` 与实际设备。已有产物默认拒绝覆盖，确认替换时加 `--overwrite`；同一路径不要并发编译。

| 输出 | 含义 |
| --- | --- |
| 选定的 `.pt/.pt2` | 未选择的格式不生成。 |
| 各输出同 stem 的 `.manifest.json` | 对应 ABI、环境、科学 metadata 和哈希；`.pt2` 必须配对部署。 |
| `<主输出stem>.build.py` | 完整渲染类与导出入口，输入哈希不变时可独立重跑。 |
| `<主输出stem>.compile.json` | 实际输入、覆盖值、依赖与输出记录。 |

主输出优先取 `.pt2`，否则取 `.pt`。源码与 compile 记录放在主输出旁。报告中的 `pygas_*` 来源条目记录 `pygas/base/*.py`、编译器、渲染器及节点目录解析的冻结哈希。输入、依赖或项目实现变化后，从 YAML 重新编译。

结构 N 与图 CV 维数必须分别等于 GAScfg 的 `n_atoms/cv_size`；显式 cutoff、`max_neighbors`、`max_cv_nums` 或 OPES 核容量冲突时硬错误。旧 v1 `history_size` 是自检例子大小，不作为容量冲突；v2 未声明 `max_cv_nums` 但有 `history_size` 时，它作为容量别名，必须匹配 GAScfg；其余未声明情况使用 GAScfg。外部 ABI 保持 `float64`，内部 float32 选择仍可保留。`EnvSim.atoms_path` 绑定本次结构，`ref_path` 等参考必须携带；动态 `EnvSim.ref_path` 无法解析为路径字面量时必须列出 `settings.dependencies`，否则拒绝编译。其他任意表达式的隐藏文件读取无法通用静态发现，须由使用者完整声明。保留原子顺序和化学原子序数，不替换为势函数类型编号。

例如在 YAML 中记录依赖：

```yaml
settings:
  dependencies:
    - EnvSimReferences.xyz
    - reference_weights.npy
```

`--pt2` 需要项目当前 Linux/CUDA/PyTorch 2.13.0 工具链及匹配的 CUDA、C++ ABI、GPU compute capability；生产加载端还需匹配 LibTorch。环境错误或有状态 MetaD 缓存/邻居表/网格 AOTI 请求会失败，不回退 `.pt`。只需兼容产物时选 `--pt`。

`compile` 只完成图、模型和导出器内部必要 selfcheck；不改写 YAML/GAScfg，不自动 SSH、提交 LSF、运行 MD 或调用外部部署 validator。完整流程由 [pygas-workflow](../agents/skills/pygas-workflow/SKILL.md) 与 agent 编排，人类也可独立运行编译、合约检查、配置准备和 GPUMD。编译成功不表示部署或生产采样已通过。

### 5.5 常见排错顺序

1. 图校验失败：检查是否只有一个 Inputs/Neighbor/Outputs，端口连接是否完整，CVOnly/OPES 是否误放旧 Bias，MetaD 是否漏 Bias，以及 OPES 的维数、周期边界和 sigma 是否显式匹配。
2. build 失败：先检查层参数、原子组和 reducer，确认最终 `cv_size` 与所有 `sigma/scale/cv_wrap` 长度一致。
3. contract 失败：检查保存后的 `.pt`、结构原子数/顺序、cell 是否可逆、cutoff 覆盖范围及输出形状。
4. GPUMD 才失败：检查部署的 CUDA/libtorch 兼容性、真实邻居表、`max_neighbors`、`GAScfg.yaml` interval 和 `run.in` 路由；CPU 通过不足以证明部署成功。

## 交付前清单

- 保存 build script、`workflow.yaml`、任务清单和最终 `.pt`，并重新加载 `.pt` 进行验证。
- 记录 CV 名称、分量顺序、单位、原子组、周期边界、邻居参数、bias/墙参数和 FES 网格。
- OPES 任务额外保存完整 `OPES_STATE.pt`，不要用 `OPES_KERNELS` 冒充精确续跑文件；重加权报告 ESS 与分块收敛，flooding 报告盆地/排除区真值表和成功事件数。
- 任务目录中保留 `simulation/GAScfg.yaml`、`results/run.in.snippet`、日志和 `analysis/` 结果；不要把真实计算数据放在仓库根目录。
- 先验证最小 GPU-Sampling 运行，再扩大到生产长度；对 FES 或 FFS 结论报告采样覆盖与已知限制。
