# pyGAS 仓库开发指南

本指南面向需要修改 CV、偏置、模型封装、工作流、部署接口或分析工具的开发者。查找安装和操作步骤时，从[中文手册](pyGAS_User_Guide_CN.md)或[英文手册](pyGAS_User_Guide_EN.md)开始。

本指南对应 pyGAS 0.3.0 工作树。2026-12-04 核对了 GitLab 上游 PyDyn `main@2cbc4b8` 的力组合与钩子接口，以及 GPUMD `origin/GPU-Sampling@644f53e7` 的原生产物接口。Python 接口见第 6.4 节，C++ 接口见第 10 章，实测范围见第 14 章。

## 目录

- [1. 项目边界与整体流程](#overview)
- [2. 目录和模块职责](#modules)
- [3. 开发环境和入口](#environment)
- [4. 几何、单位与梯度约定](#geometry)
- [5. CV、switch、bias 计算层](#layers)
- [6. 模型过程与数据接口](#procedures)
- [7. OPES 状态机与重启](#opes)
- [8. 模型产物、导出和 manifest](#artifacts)
- [9. 图编辑器、配置与工作区](#workflow)
- [10. GPU-Sampling 对接](#deployment)
- [11. 轨迹分析、重加权与动力学](#analysis)
- [12. 如何扩展和修改代码](#extension)
- [13. 测试体系与复现方法](#testing)
- [14. 已有验证报告汇总](#evidence)
- [15. 已知限制与后续改进](#limitations)
- [16. Skills、文档维护与提交规范](#maintenance)
- [附录：本机 CUDA 12.9.1 工具链](#local-cu129)

<a id="overview"></a>
## 1. 项目边界与整体流程

pyGAS 用 PyTorch 定义集体变量（CV）、偏置势和停止判据。PyDyn 或 GPU-Sampling 提供物理势、结构积分、邻居搜索以及每步的力和 virial 叠加。PyDyn 模拟从 Python 插件调用模型，并在接受步提交采样状态。GPU-Sampling 从序列化产物调用模型，由 C++ 管理采样历史和日志。

```text
结构 + 科学定义 + 参数
  ├─ 手写 nn.Module / portable skill 模板
  └─ 图编辑器 → workflow.yaml → 静态 build script
                    ↓
            geometry → CV → reducer
                    ↓
       ┌────────────┼─────────────┬──────────────┐
       CVOnly       MetaD/WTMetaD Monitor        OPES
       只记录 CV     历史驱动偏置  状态/停止判据   显式状态转移
       └────────────┴─────────────┴──────────────┘
                    ↓
        ├─ 模型对象 → PyDyn 采样插件（eager / 内存 TorchScript）→ 已完成步提交
        └─ TorchScript .pt / AOTI .pt2 + manifest
                    ↓
         保存后重新加载 → contract validation
                    ↓
         GAScfg.yaml + run.in → GPU-Sampling
                    ↓
        CV/hills/state/trajectory → 离线分析
```

上图表示完整任务编排，各步骤可独立运行。独立 `pygas compile` 读取已准备的 YAML、结构和 GAScfg，止于选定产物与 exporter selfcheck；后续部署检查、配置调整和 MD 由 skill/agent 或使用者分别调用，见第 9.4 节。

下表列出 GPU-Sampling 和离线分析的入口。PyDyn 的运行模式见第 6.4 节。

| 路线 | Python 模型过程 | MD 侧入口 | 核心输出 |
|---|---|---|---|
| MetaD / WTMetaD / umbrella | `MetaDProcedure` 或 `WTMetaDProcedure` | `GASMD` / `MetaD` | bias、force、virial、CV、hills |
| CVOnly | `CVOnlyProcedure` | `GASMD`、独立 `Monitor` 或离线运行 | CV；偏置、力、virial 为零 |
| Path / FFS monitor | `TorchPathSampling` | `PathSampling` / `FFSampling` | `status`、`commitor` |
| OPES / flooding | `OPESProcedure` | 独立 `OPES` | 显式 kernel state、偏置和诊断 |

HotPP 属于消费端的另一条模型用途，不是这里 pyGAS artifact 双后端的迁移对象。也不要把 NEP 描述符 CV 与 GPUMD 的 NEP 势能计算混为一谈。

<a id="modules"></a>
## 2. 目录和模块职责

| 位置 | 职责与主要入口 |
|---|---|
| [pygas/runtime.py](../pygas/runtime.py) | 采样配置、候选求值、历史提交、模型后端选择、状态恢复 |
| [pygas/_build.py](../pygas/_build.py) | 实现 `pygas.build_model`，从可信 v2 图构造本进程的 Python 模型 |
| [pygas/pydyn.py](../pygas/pydyn.py) | PyDyn 力 provider 与步进 hook、CuPy/Torch 数据交接、单文件精确续跑入口 |
| [pygas/_pydyn_resident.py](../pygas/_pydyn_resident.py) | 通过 PyDyn 可选注册接口接入静态 TorchScript，向外发布原生循环的完整步力包、步钟与日志 |
| [pygas/_pydyn_checkpoint.py](../pygas/_pydyn_checkpoint.py) | 复用 PyDyn 组件存档接口，在单个文件中原子发布完整 MD 步与对应采样状态 |
| [pyproject.toml](../pyproject.toml) | 包名 `pygas`、Python 版本下限、依赖、`pygas` CLI、打包范围 |
| [pygas/base/neighbor.py](../pygas/base/neighbor.py) | `PCVectorLB`、`PCVectorTypesFilter`；消费边索引并构造周期位移，不在这里执行 GPU cell-list 搜索 |
| [pygas/base/linalg.py](../pygas/base/linalg.py) | `inverse_3x3`，几何计算共用的显式矩阵求逆 |
| [pygas/base/colvar.py](../pygas/base/colvar.py) | 配位数、序参量、晶胞量、扭转、环境相似性、NEP 描述符等 CV |
| [pygas/base/switch.py](../pygas/base/switch.py) | cubic/rational 开关、均值和 soft-min 等转换 |
| [pygas/base/bias.py](../pygas/base/bias.py) | Gaussian MetaD/WTMetaD、周期版本、墙势与静态 umbrella |
| [pygas/base/combine.py](../pygas/base/combine.py) | MetaD、WTMetaD、CVOnly、Monitor、AddForce 的模型过程与 TorchScript 字典 ABI |
| [pygas/base/opes.py](../pygas/base/opes.py) | 独立 OPES 算法、状态初始化、压缩/归一化、export 状态转移及 flooding hooks |
| [pygas/base/artifact.py](../pygas/base/artifact.py) | 有序 ABI、函数式适配、joint graph、实现 `pygas.export_model_bundle`、`pygas.ArtifactRunner`，管理有序张量、产物与 manifest |
| [pygas/base/analysis.py](../pygas/base/analysis.py) | 当前 WTMetaD rbias、sum-hills、FES、重构比较及文件 API |
| [pygas/base/opes_analysis.py](../pygas/base/opes_analysis.py) | headered OPES 日志、瞬时偏置重加权、分块误差、flooding 首达分析 |
| [pygas/base/modify.py](../pygas/base/modify.py) | PCA 投影、周期距离和排斥项 |
| [pygas/base/utils.py](../pygas/base/utils.py) | ASE 邻居辅助、`WindowArray`、单调插值、PCA/k-means 工具 |
| [pygas/entrypoints/cli.py](../pygas/entrypoints/cli.py) | `compile`、`gui`、`reweight`、`opes-reweight`、`opes-flooding` 子命令 |
| [pygas/tools/cv_bias_gui_server.py](../pygas/tools/cv_bias_gui_server.py) | 本机 HTTP 服务、AST 目录扫描、纯 YAML 导入/下载及本机生成/构建/保存工作流 |
| [pygas/tools/graph_workflow.py](../pygas/tools/graph_workflow.py) | 图校验、端口类型、拓扑排序、静态脚本与 Markdown 渲染 |
| [pygas/tools/compile_workflow.py](../pygas/tools/compile_workflow.py) | 当前节点独立图/模型编译、参数/依赖契约、选定产物及来源记录 |
| [pygas/tools/cv_bias_gui/graph.html](../pygas/tools/cv_bias_gui/graph.html) | v2 图形编辑器前端 |
| [tests/](../tests/) | 计算、图编译、分析、artifact 与 portable 工作流回归 |
| [agents/skills/](../agents/skills/) | 随仓库分发的 10 个技能、规范、模板和脚本 |
| [aimlab-tools/](../aimlab-tools/tests/README.md) | Studio 集成声明及随源码分发的最小运行示例 |
| [manual/](./) | 新手手册与本开发指南 |
| `workspace/<task>/` | 被 Git 忽略的真实任务、模型、轨迹与报告 |

运行 GPUMD 时使用与目标环境匹配的 GPU-Sampling 构建，并记录其源码提交和编译环境。对照源码和测试核对接口，以[中文新手手册](pyGAS_User_Guide_CN.md)和[英文新手手册](pyGAS_User_Guide_EN.md)作为用户工作流入口。

<a id="environment"></a>
## 3. 开发环境和入口

安装包名与顶层命名空间均为 `pygas`。科学组件从各自的 `pygas.base` 模块导入，模型和产物入口为 `pygas.build_model`、`pygas.export_model_bundle`、`pygas.ArtifactRunner`。`pyproject.toml` 要求 Python >= 3.10，常规依赖包括 torch、numpy、ASE、PyYAML、matplotlib，pytest 在 `test` extra 中。使用 `pygas.pydyn` 时，在同一个解释器里额外安装 PyDyn 和目标 CUDA 的 CuPy。显式导入该桥接时才检查并使用宿主的可选 resident 注册接口。

```bash
# 在仓库根目录；先在隔离环境安装适合目标的 PyTorch
python -m pip install -e '.[test]'
python -m pygas --help
pygas gui --open
python -m pytest tests -q
```

主包的 `torch` 依赖未固定版本，不能把一次普通 pip 安装视作 AOTI 工具链锁定。export/joint graph 测试也依赖 PyTorch 内部 API；完整套件应在记录过的 2.13 环境执行，旧运行环境则单独验证兼容路径。`uv.lock` 与任务里的环境锁定文件用途不同；生产复现还必须记录 CUDA、LibTorch、编译器、驱动和 GPU 架构。

`pyproject.toml` 显式打包 Python 模块、图编辑器 HTML、`agents/skills/` 的技能正文及辅助资源，以及 `aimlab-tools/` 的集成说明和小型示例。sdist 保留原有源码路径。wheel 安装后，`agents/skills/` 和 `pygas/` 位于同一安装根目录，AimLab 资源位于安装环境 data 目录下的 `share/pygas/aimlab-tools/`。GUI 从所选源码或安装根目录运行 `write_gascfg.py` 和 `validate_model.py`。Studio 联用用例按 AimLab 指南从源码布局运行。

AIMatterLab 的源码发现和溯源读取 `pygas/tools/catalog.py`、`pygas/tools/graph_workflow.py` 和 `pygas/base/` 中的实际定义。维护 `aimlab-tools/manifest.json` 时，`pygas.build` 的源码入口应指向 `render_workflow_script` 所在文件，生产命令仍执行渲染生成的 `build_bias.py`。重加权入口登记在 `pygas/entrypoints/cli.py`，运行时使用目标环境安装的 `pygas` 命令。工作台的版本化图编辑与设置校验还需要与新源码哈希匹配的适配声明。[AIMatterLab 联用说明](../aimlab-tools/runtime-composition.md)

在 wheel 环境中，用 `python -c "from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)"` 查询当前安装的 skill 目录。开发时用所选源码检出中的技能与模板。

GUI 默认监听 `127.0.0.1:8765`。它能生成并执行 Python，配置还包含 Python 表达式；按可信本机开发工具管理，不要把它当成安全执行不可信模型的沙箱或直接暴露到公网。

<a id="geometry"></a>
## 4. 几何、单位与梯度约定

下文用 `N` 表示原子数，`E` 表示有向边数，`D` 表示固定 CV 维数，`H` 表示 MetaD 历史容量，`K` 表示 OPES 核容量。

| 张量/量 | 约定 |
|---|---|
| `positions` | `[N,3]`，Cartesian，通常 Å |
| `cell` | `[3,3]`，晶格向量按行排列；与 ASE `atoms.cell.array` 一致 |
| `side_array` | `[E,2]`，零基 int64；第 0 列中心、第 1 列邻居；必须与位移逐边对应 |
| `pcvector` | `[E,3]`，从中心指向邻居的最小镜像位移 |
| CV | 单位由定义决定；全局量、逐原子量、reducer、周期区间必须显式声明 |
| `bias / forces / virial` | 常规单位为 eV、eV/Å、eV；virial 不是已经除体积的应力 |
| 浮点精度 | GPUMD 接口使用 CUDA float64；`cv_internal_dtype` 是可选内部计算精度，不改变外部 ABI |

### 4.1 周期位移与 detach

`PCVectorLB` 与 types filter 的实现可概括为：

```text
delta = positions[j] - positions[i]
fractional = delta @ inverse(cell.detach())
fractional = fractional - round(fractional).detach()
pcvector = fractional @ cell
```

最终乘法中的 cell 保留梯度。这里 detach 的位置关系到盒形变/virial 约定，不是可以任意替换的性能优化。不要把末尾 cell 也 detach，也不要仅因两段代码数值位移一致，就认定盒导数一致。

这条 ABI 不携带每条边的 image shift 或逐轴 PBC 标志。ASE 建边时会考虑结构 PBC，但 `PCVectorLB` 自身会按三维晶胞做 wrapping；因此部分 PBC、非周期结构、小晶胞多镜像邻居和高度倾斜晶胞必须单独验证。空邻居必须保持 `[0,2]`，不能变成 `[0]`。

### 4.2 force 与 virial

MetaD/WTMetaD 对封装后的标量偏置求导：`force = -dV/dpositions`；盒梯度按 `cell.T @ (-dV/dcell)` 组装，并将行优先展平结果按 `[0,4,8,1,2,5,3,6,7]` 重排，即 `xx, yy, zz, xy, xz, yz, yx, zx, zy`。

MetaD/WTMetaD 在相同的 `_evaluate_bias` 中应用内部几何与历史精度策略，然后相对原始外部 dtype 的坐标和晶胞求导。字典路径只求这两个输入的梯度，断开依赖返回相应的全零力或 virial。WT 的 `cast_history_internal_dtype=False` 保留历史张量 dtype。直接可微适配器和 AOTI 的 joint graph 使用同一个目标，分别保留后端的梯度实现。

力的有限差分保持物理历史/状态固定。virial 验证必须采用与盒形变定义一致的扰动（例如固定分数坐标同步形变 position/cell），不能用“固定 Cartesian position 仅扰动 cell”的另一种导数来误判。避开 cutoff、最小镜像切换、clamp 和盆地边界等非光滑点；这些位置另做左右边界测试。

<a id="layers"></a>
## 5. CV、switch、bias 计算层

### 5.1 CV 家族

| 家族 | 当前类 | 开发注意点 |
|---|---|---|
| 配位/结构序 | `CoordNum`, `Q4`, `Q6`, `Tetrahedral` | 邻居定义、归一化、局域/全局归约直接改变科学意义 |
| 晶胞 | `Volume`, `CellParam6d` | 仅依赖 cell 的模型要测试零 position 梯度 |
| 组与区域 | `GeoCenter`, `GroupVector`, `ZoneSelect`, `IdxSelection` | 原子索引应保存为 buffer；类型过滤后的 edges 必须一起传递 |
| 距离/扭转 | `Torsion`, `PeriodicTorsion`, `PairwiseDistanceMean` | 确认 cell 方向、跨边界定义及角度周期；不按类名推断输出单位 |
| 环境/分布 | `EnvSim`, `PairEntropy`, `Wasserstein1D` | 参考结构、核宽、积分网格与 reduction 都属于模型参数 |
| 描述符/ML-CV | `NEPDescriptor3b`, `NEPDescriptor3bOptimized`, `GaussianDiscriminator` | 描述符不等于完整 NEP 势；保留特征顺序、元素顺序和归一化信息 |

`CVPCAProjection` 在 `modify.py`，从既有 CV 数据构造并保存均值、标准差和投影矩阵。不要将每条新轨迹分别拟合的 PCA 坐标直接进行跨轨迹比较。

以上是源码能力目录，不表示每个类都经过每种设备、每种几何或 AOTI 的完整验证。GUI 还会按签名和白名单过滤目录，因此“Python 中能导入”不等于“GUI 有对应节点”。

### 5.2 switch 与 reducer

`LessThanCubic`、`MoreThanCubic`、`LessThanRational`、`LessThanRationalProtect` 可作为 CV 构造参数。`Mean`、`SoftMin`、`Minimum1D` 的数学含义不同；不要只根据“最小值”这个名称互换。不同 cutoff 和保护公式也不一定与 PLUMED 同名选项等价。

全局模型输出必须明确怎样从 `[N]` 或 `[N,F]` 变成 `[D]`：mean、sum、选择原子组、投影或拼接。图编辑器的 Collect CV 要求可确定的维数，不允许把随邻居数变化的张量直接当作固定 CV。

### 5.3 bias 家族

- `MetaDGaussianBias`：Gaussian 历史求和。当前 `forward` 接收 `cv, cv_traj, bias_traj`，普通 MetaD 不使用第三项。
- `WTMetaDGaussianBias`：额外按历史 bias 使用 `exp(-bias_traj / (kB*T*(gamma-1)))` 调节 hill 权重。
- CachedWeights 和 CachedHistory 保留完整求和。Cutoff、CV NeighborList 和 Grid 使用近似策略，状态与部署限制见第 10.4 节。
- `MetaDPDGaussianBias` / `FFWTPDMetaDGaussianBias`：周期版本。用 `pdl` 定义区间并记录 CV 顺序，manifest 将区间记为 `cv_wrap`。
- `FlexibleWallBias`：墙势；两侧中心重合可表达 umbrella，系数约定以实现和新手手册为准。

Gaussian 实现用 `scale` 的非零项选择参与偏置的 CV。显式 cutoff 类用 `cutoff_factor` 控制 Gaussian 求和范围。`MetaDProcedure` 的 `bias_cutoff` 和 `bias_upbound` 作用于总偏置。

<a id="procedures"></a>
## 6. 模型过程与数据接口

### 6.1 公共扩展点

| 基类 | 子类覆写 | 返回 |
|---|---|---|
| `MetaDProcedure` | `_cal_bias(pos, cell, side_array, cv_traj)` | `(scalar_bias, cv)` |
| `WTMetaDProcedure` | `_cal_bias(pos, cell, side_array, cv_traj, bias_traj)` | `(scalar_bias, cv)` |
| `CVOnlyProcedure` | `_cal_cv(pos, cell, side_array)` | CV tensor |
| `TorchPathSampling` | `_cal_commitor(pos, cell, side_array)` | `(status, commitor)` |
| `AddForce` | `_add_force(pos, cell)` | `(forces, virial_matrix)`，用于 TorchScript 部署 |
| `OPESProcedure` | `_cal_cv(...)`，以及第 7 节 hooks | 固定 `[D]` CV 和各 hook 结果 |

新增 CV 或偏置时覆写相应计算方法。`MetaDProcedure` 接收 `cv_internal_dtype`、`bias_cutoff`、`bias_upbound`，`WTMetaDProcedure` 另接收 `cast_history_internal_dtype`。`CVOnlyProcedure` 接收 `cv_internal_dtype`，`TorchPathSampling()` 无构造参数，`AddForce(cv_size=...)` 走直接 TorchScript 保存。

### 6.2 TorchScript 字典 ABI

Bias 输入除了三个结构 tensor，还有 `cv_traj[H,D]`、`bias_traj[H]`、标量 `saved_cv_nums`。有效历史为前 `count` 行；普通 MetaD 的过程不读取 `bias_traj`，但统一交接仍保留该项。CVOnly 和 Monitor 的 TorchScript 输入只要求三个结构张量。

Bias/CVOnly 输出必须包含：

| 键 | 形状/含义 |
|---|---|
| `cv_now` | GPUMD 消费为固定 `[D]`；离线 CVOnly 可保留逐原子结构 |
| `bias` | 标量 float tensor |
| `forces` | `[N,3]`，附加偏置力 |
| `virial` | `[9]`，第 4 节定义的顺序 |

TorchScript `forward` 会在输入字典中写入结果，并可能返回输入键本身。比较后端时检查约定输出，不要求 TorchScript 的额外输入键也出现在 AOTI 输出中。CVOnly 明确返回零 bias/force/virial，不执行偏置求导。

Monitor 输出是标量 `status` 和一维 `commitor[D]`；后者拼写只有一个 t，是已有 ABI，不能擅自改成 OPES 的 `committor`。status 的盆地含义由模型给出，MD 如何停止还由 C++ 配置和入口决定。

### 6.3 AOTI 有序张量 ABI v1

ABI 常量定义在 `pygas/base/artifact.py`。上层按名称组装输入与输出。

| route | 有序输入 | 有序输出 |
|---|---|---|
| `bias` / `cvonly` | `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums` | `cv_now, bias, forces, virial` |
| `monitor` | `positions, cell, side_array` | `status, commitor` |
| `opes` | `positions, cell, side_array, opes_step`，再接 8 个 state tensor | 先 8 个更新后的 state，再接 CV/偏置/诊断 |

当前代表性输入默认 `side_array=int64`、`saved_cv_nums=int32`、`opes_step=int64`；其他 dtype 以保存的 schema 为准。运行前把输入变为 contiguous。

重要：AOTI loader 在外部读取 count 并截取有效历史前缀，导出图消费动态长度历史。不能绕开 `ArtifactRunner` 后将未裁剪的容量数组直接交给原始 loader，指望它自行忽略无效尾部。CVOnly 的 AOTI 接口虽不使用历史，仍保留公共六输入布局。

### 6.4 PyDyn Python 对象、TorchScript 和 resident 执行

在 2026-12-04 核对 GitLab 上游 `main` 指向 `2cbc4b81117088bd4981a36db5fe0927cf76d487`，并从提交对象读取 `pydyn/forces/composite.py`、`pydyn/dynamics/driver.py`、`pydyn/dynamics/hooks.py`、`pydyn/checkpoint.py`、`pydyn/neighbors/shared.py` 和 `pyproject.toml`。提交证据取自该上游对象。[PyDyn 上游源码](https://gitlab.com/bigd4/pydyn/-/tree/2cbc4b81117088bd4981a36db5fe0927cf76d487)

PyDyn 的 `LinearCombinationForceModel` 和 `ForceEvaluator` 对物理力和偏置力求和并缓存结果。`pygas.pydyn.PyGASForceModel` 提供加性偏置的 `potential_energy`、`forces`、`virial`，通过 `SimulationHook` 接收几何变更和完成步事件。将同一偏置实例交给组合器和 `Simulation.hooks`，每条轨迹独立持有运行时及模型副本。普通邻居表走排序和桥接校验，带匹配声明的 PyDyn 内建共享视图可复用宿主已校验的边。`masked_pairs_v1` 的静态模型要求这一视图。

| 模型输入 | 后端与入口 |
|---|---|
| Python `nn.Module` | 可直接手写或由 `pygas.build_model(workflow, atoms=atoms)` 构造。省略 `backend` 时在内存脚本化，`backend="eager"` 执行原 Python 前向。 |
| `.pt`、`.pt2` 或 manifest | 文件按后缀或 manifest 声明选择实际后端。显式指定的后端需与产物一致。 |

`SamplingConfig` 支持 `cvonly`、`static`、`metad`、`wtmetad` 和 `opes`。MetaD 和 WTMetaD 显式配置 `deposit_interval`，OPES 的 `pace` 由模型定义。Python 接入使用 CUDA 和 Torch/CuPy 同设备张量，适用于内置非自旋 NVE、Nose–Hoover/Berendsen NVT 与 MTTK NPT。hybrid 中 PyDyn 调度可用的原生积分片段，偏置求值与提交通过 Python 钩子。PathSampling 和 FFS 使用 GPU-Sampling 的 monitor 路线。

PyDyn 的 `pydyn.dynamics.resident_api.RESIDENT_API_VERSION` 为 `1` 时，pyGAS 为 `LinearCombinationForceModel` 注册可选绑定。该绑定要求一个原始 NEP provider 与一个 `PyGASForceModel`，两者权重均为 `1.0`，所有力与诊断属性归同一组合器。两者使用同一 `SharedNeighborList` 的匹配视图，NEP 通过候选 CSR 接口求力。偏置是静态 `pairs_v1` TorchScript，支持内存模型和文件模型。自定义方法或视图、`retain_component_energy`、`debug_neighbor_checks`、eager、AOTI、动态历史、`masked_pairs_v1` 和多势组合使用 Python 或 hybrid 路线。PyDyn 另行检查积分算子、邻居、设备和扩展 ABI。`Simulation.prepare(backend="device")` 在 `native_fragments` 中列出实际运行的片段，`execution_type` 则同时反映 observer 等调度边界。

原生路径从准备阶段序列化的 ScriptModule 执行偏置 forward/backward，并读取同一设备上的静态历史张量。PyDyn 检查内建力模型和组合器的方法，管理原生流同步、物理力调用计数和组合力缓存。完成一段原生积分后，pyGAS 通过 `committed_values()` 取得该步的独立张量，校验并发布相应几何的 `cv_now`、标量 `bias`、`forces`、九项 `virial`，以及 CuPy 中的偏置力包。PyDyn、采样运行时和力包的步号同步，`revision` 始终等于完整步号加一。

PyDyn 按日志与 observer 的间隔划分执行段，先发布再调用它们。observer 修改坐标或晶胞后，pyGAS 检出几何变化并请求 `refresh_at_current_step()`，由 PyDyn 刷新当前步的力包。此过程保留该步的历史、修订号与日志记录。清除有效的 resident 计划时也进行同样的几何核对。

`BiasRuntime.evaluate` 读取已提交历史，`commit` 校验候选归属、修订号和连续步号。PyDyn 完成 MD 步后仅提交一次，沉积步保留积分时实际使用的力供后续半步和恢复。Grid 模型从零个预置 hill 构建，恢复时清除派生网格并重建。eager 前向会在 `no_grad` 外恢复求导，`inference_mode` 无法用于这类梯度求力。

`pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` 调用 PyDyn 的 `collect_component_state`，把坐标、动量、质量、晶胞、原子身份、PBC、恒温与恒压扩展、步钟、已提交采样状态和同一步的偏置力包保存到一个二进制检查点。文件使用同目录临时文件并通过 `os.replace` 发布。`load_checkpoint` 校验模型身份、积分器、上下文、步长、力组合权重与 `physical_id`，通过 `restore_component_state` 恢复带空 initializer 的新模拟。初始化时复用保存的力包。继续进入首个原生积分步时，PyDyn 用恢复的几何重建原生静态力缓存。内存模型要能稳定生成身份指纹，按段使用新的日志目录。逐位回放还需保持软硬件环境、积分执行路径和确定性的物理势行为。

旧版 `pydyn-pygas-pair-v1` JSON 格式由原来匹配的发行环境读取，例如 `pydyn.bias.load_checkpoint(sim, bias, path, physical_id=...)`。新版识别并提示恢复入口。保留原 JSON、关联二进制文件和原始模型。将原子结构用于新版时可启动新的采样轨迹；迁移完整续跑状态需要验证相同原子和扩展状态、步钟、历史及沉积步的偏置力包，并与旧环境连续计算对照。

非 OPES 路线把 bias、CV 和平均偏置力写入 `GASCVlog.txt`，完整步号写入 `GASCVsteps.txt`。MetaD/WTMetaD 的沉积行写入 `GASGaussian.txt`。OPES 的 `OPES_COLVAR` 和 `OPES_KERNELS` 使用 `#! FIELDS`，读取实际表头中的 CV 列名。

<a id="opes"></a>
## 7. OPES 状态机与重启

### 7.1 更新顺序和算法语义

当前独立实现针对单 walker 的 METAD / EXPLORE：

```text
当前结构 + 旧 state
  → 计算 CV、旧 state 下的概率与 bias、force、virial
  → 计算已施加 extra bias 的权重和 excluded/status
  → 根据首步标志、宽度统计窗口、PACE 决定更新
  → deposition → merge / recursive merge → 归一化与诊断
  → 返回新 state；容量失败返回可重试状态与失败标志
```

偏置形式为 `kBT * prefactor * log(P/Z + epsilon)`。METAD 与 EXPLORE 的 prefactor、kernel 权重和宽度处理不同，不能只改日志标签。首次更新跳过、更新前偏置与更新后 state 的配对也是重启等价性的一部分。

export 路径使用固定容量和 active mask，并通过 tensor 条件及可导出的循环表达压缩；TorchScript 有相应过程式实现。维护时必须对照两条路径的操作顺序，而不仅比较单次输出。

### 7.2 状态 ABI

`OPES_STATE_VERSION=1`；8 个 state tensor 按下列顺序传递，部署时使用 float64（包括以浮点保存的计数/标志）：

| 名称 | 形状 |
|---|---|
| `opes_kernel_centers` | `[K,D]` |
| `opes_kernel_sigmas` | `[K,D]` |
| `opes_kernel_heights` | `[K]` |
| `opes_state_scalars` | `[14]` |
| `opes_sigma0` | `[D]` |
| `opes_av_cv` | `[D]` |
| `opes_av_m2` | `[D]` |
| `opes_state_metadata` | `[18+4D]` |

`opes_state_scalars` 的零基槽位：

| 索引 | 含义 | 索引 | 含义 |
|---:|---|---:|---|
| 0 | active kernel 数 nker | 7 | neff |
| 1 | counter（初始为 1） | 8 | 累计 work |
| 2 | sum_weights | 9 | adaptive counter |
| 3 | sum_weights2 | 10 | first update flag |
| 4 | Zed | 11 | 压缩前累计 deposition 数 |
| 5 | KDE normalization | 12 | capacity exceeded flag |
| 6 | rct | 13 | state ABI version |

metadata 前 18 项依次保存：version、D、pace、kBT、barrier、biasfactor、prefactor、epsilon、kernel cutoff、compression threshold、explore、adaptive sigma、fixed sigma、no_zed、recursive merge、calc_work、adaptive stride、has_sigma_min。后面接 `sigma0, sigma_min, periodic_min, period` 四个 `[D]` 向量。不要只验证 shape 而忽略这些状态演化参数。

状态后面的有序输出为：`cv_now, bias, forces, virial, opes_probability, opes_rct, opes_zed, opes_neff, opes_nker, opes_work, opes_deposited, opes_merge_count, opes_last_height, opes_last_sigma, opes_logweight, opes_extra_bias, opes_excluded, status, committor`。

### 7.3 Hooks 与 checkpoint

- `_cal_extra_bias(pos, cell, side_array, cv)`：报告**已由其他机制施加**的偏置，参与权重，不再施加它的力。不能仅在这个 hook 写墙势就认为动力学受到墙约束。
- `_cal_excluded_region(cv)`：非零区域禁止沉积，不等于在那里自动清除已有偏置。
- `_cal_status(cv)` / `_cal_committor(cv)`：状态和诊断；`OPESRectangularRegion` / `OPESBasinStatus` 可辅助定义区域。
- `evaluate_cv(...)`：只计算 CV；`initialize_state(K)`：创建完整状态，不要手填少数几个计数器。

GPU-Sampling 的 checkpoint 格式 2 保存已完成步的模型状态、`next_step`、状态码和步号，并保留该步实际施加的 bias、原子力及九项 virial。沉积步先应用旧核计算出的力，再提交新核。恢复后的首次求力复用保存的偏置贡献，以后按已更新的核继续。验证时应比对恢复后第一个半步所用的力、下一条日志及随后的轨迹。

状态路径默认为 `OPES_STATE.pt`，与同一步的 `OPES_STATE.pt.xyz` 配对。自定义状态路径时，在完整文件名后追加 `.xyz`。命令里的第四个参数同时用于加载和后续保存。续算前把待保留的两份来源文件复制到新任务目录。加载时 C++ 按原子索引精确比较坐标和晶胞，原子身份、速度及独立的积分器和系综状态由调用者保持一致。旧版本的存档缺少已施加的偏置贡献，恢复时会警告并重算初始力，沉积步续算可能因此产生偏差。保存时机和文件替换见第 10.2 节。

容量耗尽时保留上一个完整的 checkpoint。扩大 TorchScript 的 `opes_max_kernels` 后可读入旧状态并补齐空槽。AOTI 的 K 固定在包中，需要按新容量重建包。`.pt ↔ .pt2` 续跑还要求科学参数、状态版本及原子状态相符。算法状态的 ABI 仍为 1，与 C++ checkpoint 的格式编号独立。

独立 OPES 仍有算法所需的 adaptive sigma；被移除的旧 `AdaptiveSigma` 类没有重新引入。这是两个不同功能，不能据旧类删除而误删 OPES 宽度统计。

<a id="artifacts"></a>
## 8. 模型产物、导出和 manifest

### 8.1 两条构建路径

TorchScript `.pt` 用 `torch.jit.script(model)` 与 `torch.jit.save` 生成。AOTInductor `.pt2` 由导出器通过有序张量接口生成。

```python
from pygas import export_model_bundle

export_model_bundle(
    model, example_inputs, output_stem,
    route="bias", formats=("torchscript", "aoti"),
    deployment_backend="aoti",
    neighbor_rc=neighbor_rc, max_neighbors=max_neighbors,
    scientific_metadata=scientific_metadata,
    build_source=build_source, workflow=workflow_path, structure=structure_path,
)
```

这些变量必须由任务显式提供。`formats` 接受后端名称序列，不接受字符串 `"dual"`；`dual` 是部分 CLI 模板选项对两个格式的简称。返回 `ArtifactBundle(torchscript, aoti, manifest)`，未请求的格式为 `None`；默认拒绝覆盖。

构建链路：复制 eager 模型 → adapter 检查 → `.pt` script/save/reload → AOTAutograd joint capture（bias/OPES）→ `torch.export.export(strict=False)` → `aoti_compile_and_package` → Python loader 数值自检 → 发布产物与 manifest。

直接 adapter 有 `torch.func.grad` 实现，但当前 bias/OPES 的实际打包路径采用 `_capture_bias_joint` / `_capture_opes_joint` 生成显式 ATen 前后向联合图，规避直接嵌套 grad/export 的已遇到问题。这条实现使用 PyTorch 私有 API；不能只将文档中的 `torch.func.grad` 当作完整内部架构。

OPES 在 PyTorch 2.13/cu129 下有额外的正确性约束：`_aoti_compile_configs()` 最后强制设置 `allow_buffer_reuse=False` 和 `inplace_buffers=False`，防止初始步等零值标量诊断被编译器复用到同一输出存储。顺序是“通用默认值 → 调用者 overrides → OPES 强制值”，因此调用者不能重新打开这两项；其他 route 不受影响。最终值写入 manifest 的 `aoti_compile_options`，便于部署审计。该防护不替代 eager/AOTI 严格自检，也不允许放宽 `1e-10` 容差或静默回退。

构建在临时目录内进行，普通编译/自检失败不发布半成品。最后逐个 `os.replace`，manifest 最后发布；这不是能抵抗进程崩溃、磁盘错误或并发写入的多文件事务。不要在旧任务运行中覆写同一 stem；正式发布使用新目录、哈希和完整 bundle 检查。

### 8.2 Shape 与导出限制

- 当前 AOTI 构建门禁是 Linux、CUDA example inputs、PyTorch 基础版本 2.13.0。
- N、D、OPES K 静态；E 动态范围 `0..N*max_neighbors`；MetaD 有效历史长度 `0..H`。
- 代表性捕获样本要求至少 2 条有向边、bias/CVOnly 历史容量至少 2；这是捕获条件，运行时仍测试 0/1 边和 0/1 历史。
- `aot_inductor.check_lowerbound=False` 用来支持 0/1 特殊维度；loader 仍应显式约束负值、容量和 shape，不能把关闭 lowerbound 理解为允许任意输入。
- `audit_unregistered_tensors` 检查未注册的直接 tensor 属性；嵌套普通 Python 容器里的 tensor 等情况还需开发者审计，不能宣称它是完整对象图审计器。
- 不允许 Python `.item()` 决定 export 图中可变的 OPES 分支/切片/循环。history 的主机端裁剪是明确的 loader 边界，不等于图内已消除所有同步开销。

### 8.3 Manifest v1

`schema="pygas-artifact-v1"`，`schema_version=1`，`abi_version=1`。

| 字段组 | 内容与用途 |
|---|---|
| `route`, `artifact_backends`, `deployment_backend` | 路线、生成格式、manifest 默认选择的执行格式 |
| `n_atoms`, `cv_size` | 模型几何/CV 静态尺寸 |
| `neighbor_rc`, `max_neighbors`, `max_edges`, `max_cv_nums` | 邻居与历史合同 |
| `opes_kernel_capacity`, `opes_state_version` | OPES 固定容量和版本 |
| `abi.input_names/output_names`, `abi.inputs/outputs` | 顺序、dtype、device、shape、动态范围等 tensor 描述 |
| `toolchain` | torch 版本、所需 LibTorch 基础版本、CUDA、Python/platform、C++ ABI、GPU/compute capability |
| `scientific` | CV 名称/顺序/单位/level/周期/reducer、识别到的偏置参数、OPES 初始化信息等 |
| `sources` | build source/workflow/structure 路径及 SHA-256；未提供时可为 null |
| `artifacts` | 各产物相对文件名、SHA-256 和字节数 |
| `git_commit`, `build_command`, `created_utc` | 来源版本、命令与生成时间 |
| `aoti_compile_options` | 影响部署正确性的已记录编译选项；当前 OPES 必含两个 `false`，其他 route 可为空 |

未填写 CV metadata 时会出现 `model_native_unspecified` 等占位信息；“有 manifest”不代表科学参数已完整记录。发布前应消除这种未决定义。构建脚本哈希也不会自动涵盖全部传递导入源码，需同时保留仓库 commit 和未提交 diff。

`.pt2` 内置 `pygas.*` metadata 保存部署相关信息，但不是外部完整 manifest 的副本。分发时保留配对的 `.pt2` 和 manifest；同时保留 `.pt` 作为兼容产物。

### 8.4 Python loader

`ArtifactRunner(path, device)` 支持 `.pt`、`.pt2` 或 `.manifest.json`；manifest 根据 `deployment_backend` 选产物，而不是按可用环境静默降级。

`.pt2` 路径核对文件路径/哈希、torch 完整版本、CUDA、C++ ABI、compute capability，再校验输入 dtype、device 类型、rank、静态/动态尺寸，裁剪历史并执行。`.pt` 继续 `torch.jit.load`，不要求给旧模型补 manifest。

`WTMetaDReweighting.from_artifact()` 对 `.pt` 保持模块反射，对 `.pt2`/manifest 读取科学 metadata，因此仅做 metadata 重加权不必在 CPU 上执行 CUDA `.pt2`。`from_pt()` 保留。

<a id="workflow"></a>
## 9. 图编辑器、配置与工作区

### 9.1 配置文件的职责

| 配置 | 职责 |
|---|---|
| Python 构造参数 | 用显式关键字设置模型过程和组件的参数 |
| `workflow.yaml` | 编辑器的规范图：version、mode、settings、nodes、edges |
| `GAScfg.yaml` | MD 消费端的容量、间隔、邻居与状态/日志配置，不重新定义模型内部 CV |
| `task.yaml` | `pygas-workspace-v2` 工作区输入、产物和交接信息 |
| `fes.yaml` / flooding config | 离线分析的网格、温度、列和时间轴 |

### 9.2 图编译

`build_catalog()` 用 AST 扫描四类模块，再按支持的构造/forward 签名过滤。图编译经过：节点与端口验证 → 必需节点与连接检查 → 拓扑排序 → 固定 CV 维数解析 → 静态类/方法渲染 → 构建脚本/模型交接路径生成。

当前图模式是 `metad / cvonly / opes`；Monitor 主要走独立模板/手写模型，不能宣称所有 route 都有相同图编辑功能。`switch` 常作为构造依赖，不是每步运行的普通 tensor 边；types filter 的位移和过滤后 `side_array` 必须共同下游传递。

图编辑器使用工作流 v2，缺省生成两种格式并选择 AOTI 部署，支持 `artifact_formats`、`deployment_backend`、`pt2_path`、`manifest_path`。该路径的后端必须属于生成格式，bundle 共用 stem。独立 `pygas compile` 的默认和显式输出选择另见第 9.4 节，不根据已保存 GUI artifact 设置自动生成额外格式；CPU/Windows 选择 TorchScript，AOTI 失败不回退。

`workflow.yaml` 是可编辑事实来源，`workflow.md` 是渲染；不要只改生成的 Python 再假定 GUI 已同步。手写脚本任务则保留其源码为事实来源，不强行伪造图。

### 9.3 工作区布局

图编辑器使用源码检出时，默认 work root 为所选仓库下的 `workspace/`。使用 wheel 自带资源时，默认 work root 为启动目录下的 `workspace/`，安装根目录用于读取模块与技能脚本。显式指定的 work root 可覆盖默认位置。

```text
workspace/<task>/
  task.yaml
  workflow.yaml / workflow.md    # 图任务才有
  input/                        # 保留来源结构、参考数据
  simulation/                   # build source、模型、GAScfg、run.in
  results/                      # 原始 GPUMD 日志、轨迹、checkpoint
  analysis/                     # CV-time、FES、验证/复现报告
```

使用 [manage_workspace.py](../agents/skills/pygas-manage-workspace/scripts/manage_workspace.py) 的 `init/status` 管理真实计算。必要参数包括结构、mode、cv-size、neighbor-rc、max-neighbors；这些值由任务决定，不从本文示例复制科学默认值。路径边界检查覆盖越出工作区、符号链接等情况，但不提供对不可信 Python 表达式的执行隔离。

### 9.4 独立 compile CLI 与纯 YAML 交换

`pygas compile CV.yaml [-m model.xyz] [-c GAScfg.yaml] [--pt name.pt] [--pt2 name.pt2] [--device cuda:0|cpu] [--overwrite]` 调用 [tools.compile_workflow.compile_workflow(...)](../pygas/tools/compile_workflow.py)。它负责代码构建闭包：读图、读取代表结构和编译相关 GAScfg、构造有效参数、保存完整静态类与导出入口、生成选定产物并执行 exporter 内部必要 selfcheck。编排层是 portable skill/agent，部署合约、配置准备、MD 和作业提交各自保留独立入口；compile 不修改输入 YAML/GAScfg，也不自动运行这些步骤。

| 边界 | 当前契约 |
| --- | --- |
| 输入路径 | `-m/-c` 缺省分别取调用目录 `model.xyz/GAScfg.yaml`；CLI 相对路径以调用目录为基准。 |
| 图定义 | 接收 `version: 2` 的完整图；CV 的定义、reducer、顺序、参数、metadata 和内部精度保留；原 YAML 不改写。 |
| N/D | N 来自选定结构，D 来自 collector 编译计划，必须与 GAScfg `n_atoms/cv_size` 相等。 |
| 运行容量 | GAScfg 提供 `neighbor_rc/max_neighbors/max_cv_nums/opes_max_kernels`；与 graph 显式 `cutoff/max_neighbors/max_cv_nums/opes_kernel_capacity` 冲突时拒绝。未声明 `max_cv_nums` 时取 GAScfg 的值。 |
| 设备绑定 | pt2 缺省 CUDA 是部署绑定；报告保留 original_device_expr 和有效设备，不修改图的 CV 科学定义。 |
| Tensor | 外部 positions/cell 使用 float64，side_array 为 int64，saved_cv_nums 为 int32；内部 float32 选择不被覆盖。 |
| 原子类型 | 结构 ordered atomic numbers 嵌入类型相关 CV；不排序、不映射为势函数 type indices。`EnvSim.atoms_path` 绑定选定结构。 |
| 依赖 | 图中的相对参考路径以 YAML 目录为基准；`EnvSim.ref_path` 及 `settings.dependencies` 文件记录来源/哈希；动态 ref_path 不可 literal 解析且未声明 dependencies 时拒绝。其他任意表达式的隐藏文件读取由使用者完整声明，编译器不声称通用静态发现。 |
| 输出 | 无格式标志只生成调用目录 `GASCVModel.pt`；显式 `--pt/--pt2` 决定格式与精确路径，允许不同 stem；各产物保持对应 manifest。 |
| 来源文件 | 主输出（pt2 优先）旁生成 `<stem>.build.py/.compile.json`；源码保留完整渲染类和导出入口，独立重跑时核对冻结输入以及必要 base/compiler/renderer/catalog 实现哈希（source entries 的 `pygas_*`）；输入或实现变更需重新 compile YAML。 |
| 覆盖/并发 | 默认拒绝覆盖全部产物与 sidecar，`--overwrite` 显式允许替换输出；同名输出不并行编译。 |

`--pt2` 执行项目当前 Linux/CUDA/PyTorch 2.13.0 导出门禁并记录 CUDA、C++ ABI、compute capability 和容量；加载端的严格匹配仍由 loader 检查。当前有状态 MetaD 缓存、CV neighbor-list 与 grid 模型拒绝 AOTI，不回退 `.pt`。compile 成功是构建证据，不是 C++ 部署、MD 或远端验证证据。

GUI 新 `POST /api/graph/export`（graph → YAML）和 `POST /api/graph/import`（YAML → graph）是纯数据交换端点。前端 **下载完整 YAML / Download full YAML** 下载 `workflow.yaml`；**导入本地 YAML / Import local YAML** 读取本地文件。保留 v2 图的完整 settings/nodes/params/edges 顺序与未知 metadata；不解析 repository/workspace 路径、不检查结构、不创建任务或运行模型。原服务器路径 Load/Save/Build 流程中，保存同时渲染构建脚本。全局字段增加外部 dtype/device、max_cv_nums、cast_history_internal_dtype、scientific_metadata，以及 OPES capacity/完整参数 JSON；未声明字段沿用原默认语义。

<a id="deployment"></a>
## 10. GPU-Sampling 对接

本章于 2026-12-04 从 GPUMD 仓库只读核对 `origin/GPU-Sampling@644f53e7b439968dfbd63530ad1f91c796093d8c`（2026-12-01），重点读取 `src/main_sampling/gas-model-runner.cu`、`gas-metad.cu`、`gas-opes.cu`。本地工作树位于 `aimlab` 且干净，核对直接读取目标 Git ref。部署测试及历史基线见第 14 章。[GPU-Sampling 提交](https://github.com/bigd4/GPUMD/commit/644f53e7b439968dfbd63530ad1f91c796093d8c)

目标版本变更时，按用户指定的分支和提交读取源码，核对关键字、配置解析、张量所有权、力和 virial、状态、日志、停止、重启和加载器。记录核对日期及影响证据的未提交差异。找不到目标版本时，将对应接口标记为待核对。

### 10.1 C++ 源码定位

以下路径相对于**GPUMD 仓库根目录**，不属于 pyGAS 安装包：

| 路径 | 责任 |
|---|---|
| `src/main_sampling/gas-model-runner.cuh/.cu` | 统一 `GASModelRunner`，内部成员分派 TorchScript/AOTI；目前不是两个独立公开 Runner 子类 |
| `src/main_sampling/gas-metad.cu` | bias/CVOnly 数据、历史、力和输出对接 |
| `src/main_sampling/gas-monitor.cuh/.cu` | 只记录 CV 的 `TorchCVMonitor`，以及处理 Path/FFS 停止判据的 `TorchMonitor` |
| `src/main_sampling/gas-opes.cu` | OPES 状态、checkpoint、日志和停止 |
| `src/main_sampling/run.cu` | `run.in` 关键字分派、每步调用和终止处理 |
| `src/main_sampling/gas-neighbor-list.cuh` | 共享 CUDA cell-list 邻居、周期小网格去重、边索引转换 |
| `tools/aoti-runner-smoke.cu` | 独立 `gas-aoti-smoke` loader 自检 |
| `doc/aoti.md`, `doc/opes.md` | 消费端部署与 OPES 说明 |
| `agents/skills/gpumd-gpu-sampling-wsl/` | 工具链预检、构建与比较脚本 |

普通 `dump_restart` 由 `trajectory_io` 支持的输出格式和自身间隔控制。`src/main_sampling/run.cu` 另为 OPES 写配对文本结构。OPES 状态触发终止时还会写普通名称 `restart.xyz`。容量失败时保留已有配对文件，由最后一个完整步恢复。

Runner 按后缀选择后端。`.pt` 使用 TorchScript 字典。`.pt2` 按包内名称排列连续张量，在当前 CUDA 流上执行，再按名称返回结果。AOTI 加载或执行失败时直接报错。

邻居 kernel 按 `max_neighbors` 限制写入，但继续计数；route 检测实际 count 超容量后报错，不能把被截断邻居视为有效完整输入。C++ 的 `from_blob` 可共享 GPUMD GPU buffer，不拥有底层数据；新增异步调用或缓存时必须保证 buffer 生命周期、布局和 CUDA stream 顺序，不能假定转成 tensor 就复制了数据。

Python `ArtifactRunner` 检查文件 SHA-256 和张量 schema。C++ 检查外部 manifest、包的版本和部署路线、N/D/容量、输入 dtype 和 CUDA 设备、历史范围及输出数量。文件 SHA-256、完整名称和各维 shape 应在部署前用 Python 检查。

### 10.2 配置和日志

在 `run.in` 中用实际路径替换 `MODEL` 和 `GAScfg.yaml`。

```text
GASMD MODEL GAScfg.yaml [GASGaussian.txt]
Monitor MODEL GAScfg.yaml
PathSampling MODEL GAScfg.yaml
FFSampling MODEL GAScfg.yaml
OPES MODEL GAScfg.yaml [OPES_STATE.pt]
```

方括号表示可选路径。`MetaD` 是 `GASMD` 的同义关键字。模型路径使用 `.pt` 或 `.pt2`，后者由 C++ 查找同 stem 的外部 manifest。

| 关键字 | 配置及输出 |
|---|---|
| `GASMD` / `MetaD` | `n_atoms`、`cv_size`、`neighbor_rc`、`max_neighbors`、`max_cv_nums` 与 `cv_storage_interval`、`cv_change_interval`、`cv_log_interval` 必须与任务匹配。`debug_interval=0` 关闭调试。续算的 `GASGaussian.txt` 每行保存历史 bias 与 CV 分量。 |
| `Monitor` | 加载 CVOnly，在初始步及 `cv_log_interval` 整数倍步骤评价 CV。读取 `neighbor_rc`、`max_neighbors`、`cv_log_interval` 和 `cv_log_path`，默认日志名为 `MonCVlog.txt`。当前 pyGAS 配置生成器的 `cvonly` 模式使用 `GASMD`，单独的 `Monitor` 命令可按目标 C++ 接口手写。 |
| `PathSampling`、`FFSampling` | 加载返回 `status` 和 `commitor` 的模型。默认的模型判定路线在 `target_stage<=1` 时以非零 status 终止。启用 `ffs_enabled` 时，可按配置中的 CV 界面重新计算事件。直接测试所选入口的界面与停止步。 |
| `OPES` | 使用 `opes_max_kernels`、`opes_state_interval`、`opes_state_path`、`opes_kernels_path`、`opes_stop_on_status` 和 `opes_stop_status`。带列名的时间序列默认写入 `OPES_COLVAR`，沉积日志写入 `OPES_KERNELS`。 |

`MetaCell` 和 `Observe` 等旧选项按所选消费端解析。修改开关前确认该版本如何解释字段的出现与取值。`GASCVlog.txt` 的列随路线、选项而变。生成任务配置时以 `write_gascfg.py --help` 的实际参数为准。

在支持 checkpoint 格式 2 的 C++ 宿主上，OPES 在全局周期步、每段 `run` 的末步以及 status stop 时写出状态和同一步的专属原子文件。`opes_state_interval=0` 关闭中途的周期存档，保留末步和停止时存档。C++ 先写临时文件，替换期间保留旧的 `<state-path>.xyz.previous`。若中断后新原子文件缺失或与二进制状态不符，尝试将旧状态与这份原子文件配对。恢复前后所用原子身份、速度和系综状态须一致。单份 OPES checkpoint 对应一个经典构型，各 PIMD bead 的独立偏置历史不在此格式中。[GPU-Sampling 的 OPES 文档](https://github.com/bigd4/GPUMD/blob/644f53e7b439968dfbd63530ad1f91c796093d8c/doc/opes.md)

### 10.3 工具链与兼容性

`.pt` 用于兼容的 TorchScript 环境，包括使用适配 LibTorch 的 CUDA 11.8 部署。最近一次 OPES 修复的 TorchScript-only 对照使用 CUDA 12.9 而未重测 CUDA 11.8，见第 14.9 节。Windows 或 CPU 上可按用途运行 Python 或 TorchScript 模型。

`.pt2` 需要按照目标 Linux CUDA 栈构建。AOTI 的 PyTorch/LibTorch 基础版本为 2.13.0。CUDA 主次版本、C++ ABI、GPU compute capability 和模型的静态尺寸与容量也须匹配。过去 cu129、cu132 的证据各自对应所用构建。目标节点另核对操作系统、glibc、libstdc++、驱动和动态库。

GPU-Sampling 的 CMake 使用 C++17。双后端构建可使用项目 skill 的 `build_dual_backend.sh`，它执行 AOTI 预检并构建独立的 smoke loader。仅 TorchScript 的构建从 `src` 配置 `-DUSE_GAS=ON -DENABLE_GAS_AOTI=OFF -DBUILD_GAS_AOTI_SMOKE=OFF`。WSL 下若打包器找不到 `-lcuda`，可设置该进程的 `LIBRARY_PATH=/usr/lib/wsl/lib`。

### 10.4 MetaD 加速模型的部署

`gas-metad.cu` 提供 float64 CUDA 的六项 bias 输入，读取 CV、bias、原子力和 virial。历史有效区间为前 `saved_cv_nums` 行。C++ 追加历史，达到容量后停止追加。两个精确缓存类依赖这种前缀不变的历史策略。使用会原地改写历史的宿主时，应主动使缓存失效。

`pygas.base.bias` 提供 CachedWeights、CachedHistory、Cutoff、CV NeighborList 和 Grid。前两类保持完整 Gaussian 求和。CachedHistory 的 `Settings.cast_history_internal_dtype=False` 使外层保留历史的原 dtype，避免每步全量转换。精度比较使用同一内部 dtype。沉积时仍需处理 O(H) 历史。改变历史前缀时，对两个精确缓存类调用 `reset_cache()`。交付给 GPU-Sampling 的 `.pt` 应从空派生缓存保存，随后用独立重载的实例验收。

AOTI 的 bias ABI 不含可变的缓存与网格状态。`export_model_bundle` 会在执行模型或写盘前拒绝 CachedWeights、CachedHistory、CV NeighborList 和 Grid 等有状态模块的 AOTI 请求，包括继承及嵌套实例。无状态 Cutoff 按标准导出流程检查。TorchScript-only bundle 通过独立模型副本的字典 `forward` 探测有状态模型的输出 schema，随后保存另一份未被探测预热的模型副本。

Grid 目前为实验二维非周期近似；构造拒绝停用或非有限 scale、非法网格参数；CV/新增hill越界先报错且不部分修改grid。初始网格绑定历史前缀，其单独插值的梯度不严格等于双线性插值能量导数。新类没有周期 WTMetaD 核，不能直接替换旧周期类；手写 build script 为入口，图编辑器尚无对应新节点。

`pygas/tools/benchmark_metad_model.py` 比较已保存模型在相同结构和历史前缀上的调用耗时。`prepare_metad_benchmark.py` 准备含历史前缀的 GPU-Sampling 输入，`run_metad_benchmarks.py` 对完整 MD 步重复计时。可用参数见各工具的 `--help`。

<a id="analysis"></a>
## 11. 轨迹分析、重加权与动力学

### 11.1 轨迹标注

[analyze_trajectory.py](../agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py) 按帧建立邻居、执行模型、写 extxyz/CSV，支持 `.pt`、`.pt2` 和 manifest。结构量写入 `Atoms.info`，逐原子量写入 `Atoms.arrays`；长度恰为 N 的一维结果必须显式 `--attach atom` 或 `structure`，不自动猜测。

默认 CV-time 图横轴是 frame，不自动等于 fs/ps。要求不同时间单位时必须从轨迹/模拟间隔明确转换。OPES 模型分析包含自身状态推进，并非自动加载真实 MD 的 exact checkpoint；仅重算 CV、固定历史偏置 replay 和完整状态 replay 是三个不同任务。

### 11.2 WTMetaD

当前入口是 `WTMetaDReweighting`：`from_parameters/from_pt/from_artifact` → hills 读取 → `compute_rbias` → FES；另有 `sum_hills_free_energy` 和 `benchmark_reconstruction`。结果类包括 `WTMetaDRBiasResult`、`WTMetaDFESResult`、`WTMetaDSumHillsResult`、`WTMetaDBenchmarkResult`。

```bash
pygas reweight MODEL.pt GASGaussian.txt fes.yaml
# MODEL.pt2 或 MODEL.manifest.json 可作为参数来源
```

不写 Gaussian 参数时使用当前目录 `GASGaussian.txt`。默认输出 `GASrGaussian.txt`、`GASFES.txt`、`FES.png`；CLI 可覆盖路径。多个 WTMetaD 子模块需要明确 `--bias-name`。FES 的 grid min/max/bins、周期范围、温度和 CV 顺序都必须对齐。


### 11.3 OPES 与 flooding

```bash
pygas opes-reweight OPES_COLVAR opes-fes.yaml
pygas opes-flooding OPES_COLVAR --config flooding.yaml
```

OPES 日志需要 `#! FIELDS` 列名；分析拒绝无表头输入，避免按位置读错列。重加权使用 `exp(beta * total instantaneous bias)`，含显式选择的 extra-bias 列；不把 rct/zed 当作 WTMetaD 的时变偏移量。结果记录 ESS、有限网格比例和分块比较，不只画一张 FES。

flooding 对真实 step 轴积分，支持不等间隔日志，拒绝重复/倒退步骤，并在首次到达目标状态停止积分。机械 smoke 证明日志/停止/checkpoint 可用，不证明过渡区无偏、barrier 合理或物理动力学收敛；速率结论仍需独立轨迹与科学假设验证。

<a id="extension"></a>
## 12. 如何扩展和修改代码

### 12.1 最小 CVOnly 开发样例

以下是**接口测试**，不是生产反应坐标：只取第一个原子的 x，不具平移不变性。保存为真实 Python 源文件后执行（TorchScript 需要取得类源码）。

```python
import torch
from pygas.base.combine import CVOnlyProcedure


class FirstAtomX(CVOnlyProcedure):
    def __init__(self):
        super().__init__()
        self.cv_size = 1

    def _cal_cv(self, pos, cell, side_array):
        return pos[0, 0].reshape(1)


model = FirstAtomX().double().eval()
inputs = {
    "positions": torch.tensor([[0.25, 0.0, 0.0]], dtype=torch.double),
    "cell": torch.eye(3, dtype=torch.double),
    "side_array": torch.empty((0, 2), dtype=torch.int64),
}
scripted = torch.jit.script(model)
output = scripted(dict(inputs))
torch.testing.assert_close(output["cv_now"], torch.tensor([0.25], dtype=torch.double))
assert output["forces"].shape == (1, 3)
assert torch.count_nonzero(output["forces"]).item() == 0
assert torch.count_nonzero(output["virial"]).item() == 0
```

生产模板参见 [CVOnly](../agents/skills/pygas-build-cv-model/assets/build_cvonly_cn.py)、[WTMetaD](../agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py)、[Monitor](../agents/skills/pygas-build-monitor-model/assets/build_path_cn.py)、[OPES](../agents/skills/pygas-opes/assets/build_alanine_phi_psi_opes.py)。不要直接继承其中示例的 cutoff、索引或盆地科学选择。

### 12.2 按修改类型定位

| 要改什么 | 需要同时检查 |
|---|---|
| 新 CV/switch | 对应 base 层、buffer、dtype/device、数学极限、导数、GUI catalog/端口/维数、模板和手册 |
| 新 bias | 历史前缀和空历史、周期/单位、clamp、force/virial、科学 metadata、重加权能否正确识别 |
| 新公共输入/输出 | combine/opes、artifact 常量/manifest、Python Runner、C++ Runner/route、validator、checkpoint、四方对照；必要时升级 ABI |
| OPES 更新规则 | 过程式与 tensor 路径、metadata/version、rollback、两向 cross-restart、固定 CV replay |
| CLI/GUI | parser、生成脚本、路径约束、v2 导入校验、前端控件、双语言新手说明 |
| 日志/分析 | header/列 schema、解析器、图表标签、单位/时间轴、独立 fixture |

不可训练 tensor 用 `register_buffer`，可训练权重用 `nn.Parameter`；不要在 `forward` 中从磁盘读参数或创建固定设备常量。多元素模型保留 atom/type/feature 的顺序。配置升级使用明确的版本字段，序列化后端按产物后缀和 manifest 选择。

<a id="testing"></a>
## 13. 测试体系与复现方法

### 13.1 仓库内回归

| 测试文件 | 实际关注点 |
|---|---|
| [test_skill_workflows.py](../tests/test_skill_workflows.py) | 模板构建→保存后验证→轨迹/重加权、umbrella/monitor、工作区、逐原子歧义 |
| [test_runtime.py](../tests/test_runtime.py) | Python 模型的后端选择、候选步提交、原生静态力包发布与步钟、日志、状态恢复、模型标识和缓存复用 |
| [test_pydyn.py](../tests/test_pydyn.py) | 独立导入、PyDyn 设备请求回退、沉积步与状态恢复、力包重放、旧 JSON 识别 |
| [test_metad_compatibility.py](../tests/test_metad_compatibility.py) | 普通与 well-tempered Gaussian 的偏置、力和 virial 与解析结果对照 |
| [test_compile_workflow.py](../tests/test_compile_workflow.py) | 独立 compile 的输入和产物与 v2 图构建路径 |
| [test_metad_cached_weights.py](../tests/test_metad_cached_weights.py)、[test_metad_cached_history.py](../tests/test_metad_cached_history.py) | 完整求和一致性、缓存刷新、reset 后保存/加载与新前缀；History 覆盖内部 FP32/FP64 |
| [test_metad_speedup.py](../tests/test_metad_speedup.py)、[test_metad_grid.py](../tests/test_metad_grid.py) | cutoff/邻居表对应核一致性、TorchScript 回读、Grid 更新/边界/scale 与无部分 mutation |
| [test_graph_workflow.py](../tests/test_graph_workflow.py) | 图类型/维数/生成、OPES 图、过滤邻居、PBC 梯度、路径安全、wheel 的任务目录、v2 导入导出、前端控件 |
| [test_opes.py](../tests/test_opes.py) | 更新公式/顺序、周期 merge、EXPLORE、flooding、adaptive width、metadata、rollback、TS restart |
| [test_opes_analysis.py](../tests/test_opes_analysis.py) | header、瞬时偏置权重、首达积分、不规则 step、错误输入和输出文件 |
| [test_artifact.py](../tests/test_artifact.py) | joint graph、动态历史、断开梯度、TS bundle/manifest、tensor 审计、metadata 重加权、哈希拒绝 |
| [test_export_opes.py](../tests/test_export_opes.py) | OPES joint graph、零 cell 梯度、TS/ordered ABI 的状态交叉 |

`test_export_opes.py` 验证捕获后的 joint module。生成 CUDA `.pt2` 和由 C++ 执行该包的结果须查看单独的部署报告。

```bash
python -m pytest tests -q
python -m pytest tests/test_graph_workflow.py tests/test_skill_workflows.py -q
python -m pytest tests/test_opes.py tests/test_opes_analysis.py -q
python -m pytest tests/test_artifact.py tests/test_export_opes.py -q
```

打包验证覆盖从 sdist 构建 wheel，核对两个归档内的技能、辅助脚本和 AimLab 示例。在空环境安装 wheel 后，从源码树之外启动 `pygas gui`，通过图编辑器的生成、构建和验证入口检查 `GAScfg.yaml`、`run.in.snippet` 与模型合约报告。

### 13.2 部署验证层级

1. 构建源代码可追踪；实际 `.pt` 保存后 reload；用真实 cutoff 邻居检查 CV/bias/force/virial 或 monitor/state。
2. 相同输入比较 eager、`.pt`、Python `.pt2`、独立 C++ `.pt2`；浮点默认 `rtol=atol=1e-10`，整数状态/形状/status/步号精确相等。
3. 边数 `0/1/2/正常/上界/溢出`，history `0/1/H`，非正交 cell、周期平移、多 CV、断开 position/cell 梯度。
4. 平滑样本中心有限差分，默认 `rtol=1e-5, atol=1e-8`；状态固定，区分位置导数与应变导数。
5. GPU-Sampling 实际 route smoke；OPES 还要 uninterrupted vs split、两向 `.pt ↔ .pt2`、容量失败与 paired checkpoint。
6. 长时间科学结果使用固定轨迹 replay 或统计比较；独立 MD 轨迹受混沌影响，不要求长时逐帧一致来证明算法等价。

这份清单用于相关开发改动及双后端部署。单后端交付运行该后端涉及的检查。目标环境和部署路线的验收状态以各自报告为准。

常用工具：

```bash
python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py --help
python agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py --help
python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py --help
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py --help
```

GPUMD checkout 中使用已构建的匹配运行环境：

```bash
GPU_SAMPLING_EXECUTABLE=/absolute/path/gpu-sampling python -m pytest tests/gpusampling -q
gas-aoti-smoke MODEL ROUTE N D MAX_EDGES MAX_HISTORY [OPES_CAPACITY]
```

将大写参数替换为模型文件、路线、静态尺寸和声明容量。测试 OPES 的 C++ 分段续算时，在 GPUMD 仓库查看 `python tests/gpusampling/test-opes/check_restart.py --help`。该测试可比较同格式、跨格式、旧 checkpoint 和无损二进制原子重启。完整 MD 和成对 checkpoint 的实测独立于 loader smoke。

### 13.3 性能与复现报告

至少预热后 5 轮，分别记录模型调用与端到端 MD 的每步 median/p95、显存和 artifact 大小；两后端使用同一科学输入、seed、势函数、初态与 commit。10,000 次调用用于观察 allocated-memory 增长；它不证明没有 CUDA allocator reserved-memory 变化或临时文件泄漏，后两项应另测。

现有报告的 p95 是**多轮平均每次耗时的分位数**，不是每个调用延迟的 p95。吞吐比 `T_old/T_new` 与耗时减少 `1-T_new/T_old` 也不是同一百分比。不要把 Python 调用耗时一概叫“纯 GPU kernel 时间”，或把两个 CUDA/模型算例的百分比直接相减。

`reproduction.json` 至少记录 schema、环境及涉及的源码提交与未提交差异、命令、输入/模型/势函数哈希、seed、维度和容量、容差、逐项误差、state/停止步判定、计时方法、原始轮次、资源观测及覆盖范围。Markdown 报告向读者说明结果。把新验证放入独立目录，保留原始报告。

原始计算保留在 `workspace/`，适合公开的小 fixture、比较脚本与预期不变量放进 `tests/`。发布前将可公开的报告摘要随版本保存；新 clone 不应依赖个人工作区才能知道验证结论。

<a id="evidence"></a>
## 14. 已有验证报告汇总

本节把关键结果写入受版本管理的开发文档；原始记录仍留在本机工作区。以下是**历史报告复核**，不是撰写本文时重跑了全部 GPU/PLUMED 实验。另一次运行应给新报告、环境和日期。

### 14.1 双后端与 cu129 的初期部署验证

迁移与 cu129 报告记录相同 pyGAS `14d6c3f` / GPUMD `3332787b` commit、RTX 4090/sm_89，但 torch CUDA 构建和性能算例不同。

| 验证 | 记录结果 | 证据范围 |
|---|---|---|
| cu129 pyGAS pytest | 历史迁移报告：64 passed；2026-09-18 当前提交态文件：65 passed，22 warnings，63.10 s（Windows torch 2.13 CPU） | Python 回归；不是 C++ 测试 |
| cu129 GPU-Sampling pytest | 8 passed，16.31 s | 既有 MetaD/Monitor 集成套件 |
| cu132 迁移 | 17 个 route 输入对照，最大绝对误差 `1.110223e-16` | 报告列出的输入/状态组合 |
| cu132 cross-backend state | schema/metadata exact；浮点最大误差 `1.110223e-16` | 不应把浮点误差称为全 tensor bitwise exact |
| cu132 有限差分 | force `1.614771e-14`；virial `3.892026e-14` | 已测平滑 fixture，不代表全部 CV |
| cu129 CVOnly | C++ 两格式加载、边数边界/越界通过；配对 MD CV/thermo 最大误差 0 | 22 原子 alanine 自检，100 预热 + 1000 计时步，5 轮/backend |
| 跨 CUDA 旧产物 | cu132 生成 `.pt` 在 cu129 与 eager 最大误差 0；cu132 `.pt2` 被版本门禁拒绝 | 一个旧 bias fixture，不是所有旧模型普遍保证 |

| 性能算例 | TorchScript | AOTI | 耗时减少 |
|---|---:|---:|---:|
| cu132 迁移报告模型调用 | 0.807841 ms/call | 0.137102 ms/call | 83.03% |
| cu129 CVOnly 模型调用 | 0.302293 ms/call | 0.155546 ms/call | 48.54% |
| cu129 CVOnly 完整 MD | 2.09310 ms/step | 1.92463 ms/step | 8.05% |

两份报告各自的 10,000-call allocated-memory 增长均为 0。83.03%、48.54%、8.05% 对应不同计时对象，不是相互矛盾的数据，也不代表所有任务都有同样收益。

2026-09-18 对本次 OPES buffer 防护另做了 cu129 真机发布门禁：WSL Ubuntu-22.04、PyTorch `2.13.0+cu129`、CUDA 12.9、RTX 4090/sm_89。新生成 dual bundle 后，manifest 的两项防护均为 `false`；eager、TorchScript 和 AOTI 连续推进覆盖 0/1/2/8 条边，OPES state、bias、force、virial 与诊断均通过 `rtol=atol=1e-10`，观测最大绝对误差为 AOTI state `1.0588e-22`、TorchScript logweight `8.8818e-16`；`.pt → .pt2` 与 `.pt2 → .pt` 两向状态续跑通过。此轮没有重编译 GPU-Sampling C++，所以不能扩写为新的 C++ route 或端到端 MD 通过记录。

本机原始路径（新 clone 缺失是预期行为）：

- `workspace/export-migration-validation/reproduction.json` 与 `reproduction.md`。
- `workspace/export-cu129-20260904/analysis/reproduction.json` 与 `reproduction.md`。
- `workspace/export-cu129-20260904/results/pygas-tests.log`、`gpu-tests.log`、逐轮 MD 目录。
- cu129 完整自检源为 `workspace/export-cu129-20260904/simulation/verify_stack.py`。

cu129 自检保留原结构非周期标记，不能据该孤立小分子结果宣称已经验证所有 partial-PBC 行为。目标远端 GPU/OS/LibTorch 尚未确认，不将本机 PASS 写成远端部署 PASS。

### 14.2 独立 OPES 的既有科学验证

历史报告日期 2026-09-01：`workspace/opes-alanine-validation/analysis/FINAL_VALIDATION_REPORT.md`。记录 pyGAS 当时 `opes` 分支基线 `39f12ad616c4fcca85abb4b26c7d21855af015de`、GPUMD 基线 `256ae010959f05fcf3f5d9cb0ef4caf703c11152`，参考 LAMMPS + PLUMED 2.9.4；不能把这些结果标成当前 cu129 重测。

| 项目 | 历史报告结果 |
|---|---|
| 冻结 CV、固定 sigma METAD | 最大 bias 差 `1.4569e-8 eV`，kernel 数相等 |
| 冻结 CV、adaptive sigma METAD | 最大 bias 差 `4.2938e-9 eV`，沉积宽度差 `<5.47e-14 rad` |
| 冻结 CV、EXPLORE | 最大 bias 差 `1.0990e-7 eV`，宽度/高度/kernel 数相等 |
| 500 ps alanine 独立轨迹 FES | 共同 72×72 周期网格，重叠区对齐 RMSE `0.05855 eV`，共同低自由能区 `0.03247 eV` |
| exact split restart | 当时测试保存的 OPES state 与 archive hash 一致；MD 文本存在约一 ULP 转换差异 |
| flooding | 停止/checkpoint 与实际 step 轴积分机械验证通过；不作为物理速率验证 |

固定 CV 数学一致性、跨 backend 一致性、跨引擎统计一致性是三类不同证据。保留各自容差，不把 PLUMED 输出精度下的 `1e-7` 差异拿来套 `1e-10` 后端单步门禁，也不能反过来放宽后端数值门禁。

### 14.3 2026-09-04 开发指南的检查记录

2026-09-04，在 pyGAS `dev` 的上述代码基线上（本次仅修改文档/维护规范）：

- 本机 cu129 wrapper 执行 `python -m pytest /mnt/d/data/software/pygas/tests -q`：**64 passed，22 warnings，96.72 s**。warning 是 TorchScript 弃用提示，本次没有修改旧 `.pt` 行为。
- 第 12.1 节最小样例从真实 Python 文件执行并通过，执行源码与文档代码块逐字比对一致。
- 检查开发指南、README 和两份新手手册共 51 个本地文件链接；开发指南目录锚点、代码围栏和表格列数检查通过。
- `git diff --check` 通过；GPU-Sampling 指定分支的源码/dirty-state 核对见第 10 章。
- 本次没有重新执行 GPU-Sampling 集成测试、AOTI 编译、远端部署或 PLUMED 长轨迹；第 14.1/14.2 节相关结果仍是注明来源的历史记录。

### 14.4 GPU-Sampling 远端同步复验（2026-09-18）

`GPU-Sampling-dev` 从本地 `3332787b` 与远端 `bdb44ee3` 合并为 `ecde6b56`。Git 对共同修改的 `src/CMakeLists.txt` 与 `src/measure/dump_restart.cu` 自动合并，无文本冲突；随后人工核对 targets、trajectory I/O、GAS runner 与 restart 路径。

- WSL Ubuntu-22.04、GCC 11.4、CUDA 12.9.1、LibTorch/PyTorch `2.13.0+cu129`、RTX 4090/sm_89：`gpu-sampling`、`gas-aoti-smoke`、`gpumd` 全部构建成功。
- 合并态 MetaD、Monitor、GPUNEB：**9 passed，17.10 s**。
- 合并态 `gas-aoti-smoke` 加载 cu129 CVOnly `.pt2`：`AOTI_SMOKE_OK`，4 outputs，bias 0。
- `USE_BXYZ=OFF` 的共享 `trajectory_io` CMake adapter 与 CTest：1/1 passed。
- BXYZ reader/codec 完整测试未通过环境门禁：本机缺少 `openssl/sha.h` 和 Python `zstandard`；测试未进入 codec 断言，因此记为**未验证**而非代码失败或通过。远端自带的 2026-09-14 验证记录不替代本机依赖补齐后的复验。

### 14.5 2026-10-10 fast 发布候选的现场验证

此轮使用 `123e432` + MetaD 加速 cherry-pick `eaf6c1a` + 本次缓存/网格/AOTI 门禁修补的候选源码。完整 `python -m pytest tests -q`：**132 passed，75.10 s**。其中有状态 AOTI 拒绝、仅 TorchScript bundle、缓存 reset 保存回读、Grid 越界不部分更新和标准无 cell 梯度模型的导出兼容均有回归；这不是 132 项 C++/CUDA 部署测试。

GPUMD 从指定 `GPU-Sampling-dev/ecde6b56aca6363635131fd9c226de17e9a5df55` 的提交态 `git archive` 独立构建，未混入 FFS 或 NHC 用户改动。环境为 WSL Ubuntu22.04/glibc2.35、Python3.10.12、PyTorch/LibTorch `2.13.0+cu129`、CUDA Toolkit12.9.1、C++11 ABI、RTX4090/sm89（GPU UUID `1fc55a54-c9c5-2576-816d-d7d64506fe5f`）。新 `gpu-sampling` SHA256：`243397a020d326879796bbb78b91d70706103b44342204e6e298ef37c07eeda2`。

- 使用原22原子 alanine fixture，保留原子顺序与非周期标记；测试 CV 为原子对0–1及1–2的直接距离（Å），sigma各0.3Å，weight0.0001eV，300K，bias factor10，cutoff3Å，max_neighbors32，history容量64。这是部署 fixture，不是生产科学参数或所有PBC/晶胞的验证。
- 静态源码构建→保存 `.pt`→reload→合约：原始WT、CachedWeights、CachedHistory、标准WT AOTI均通过。Python history长度0/1/2/重复2/32/64/回退1比较 CV、bias、forces、virial，容差 `rtol=atol=1e-10`；缓存最大误差0，AOTI观测 force最大绝对误差 `2.1684e-19`。同内部FP32/FP64的CachedHistory另覆盖10个case。
- 四条路线各运行30步NVE（seed20261010，0.5fs，每5步沉积，产生6 hills），再从各自的结构与历史重启10步；保存的CV、hills和thermo文本回读与原始WT的最大绝对差均为0。此结果限于短程fixture及输出精度，不推导长期轨迹稳定性或生产速度。
- 新独立 `gas-aoti-smoke` loader 加载原始WT、两个缓存 `.pt` 与标准WT `.pt2` 均返回 `AOTI_SMOKE_OK`；其源码同样来自指定提交。
- 指定提交的旧周期 TorchScript MetaD/邻居溢出集成测试：**2 passed，5.78 s**。
- CUDA11.8/旧LibTorch和远端计算主机此次未实测；精确缓存 `.pt` 不要求新增AOTI环境是源码/ABI结论，仍需目标机合约与MD门禁。有状态缓存/网格 `.pt2` 明确不支持；Grid为实验近似，Cutoff只验证导出图，未据此宣称它们的AOTI生产部署通过。本轮不报告加速倍数。

完整可复现构建源码、合约JSON、原始MD输出、模型/势函数/程序哈希和日志存于独立任务 `workspace/fast-release-20261010-smoke/`；GPUMD构建命令与日志位于 `workspace/fast-release-20261010-gpumd/analysis/`。它们是本机原始证据，公开clone的关键结果以本节为准，不能将缺少本机工作区视为重新通过验证。

### 14.6 2026-10-11 独立 compile 与完整 YAML 交换

本次候选以 `fast/bfdb38d` 为基线增加 compile CLI/API、完整图 YAML 纯导入/下载和 portable compile skill。此记录区分编译代码闭包与独立部署流程，未将第 14.5 节旧测试转为新功能通过记录。

本次已执行证据：

- 最终完整 CPU 回归 `python -m pytest tests -q`：**185 passed，213 项 Torch JIT 弃用 warning，99.87 s**。原始日志位于本机 `workspace/compile-workflow-20261011/full-tests.log`；该数量包含 Python/CLI/图回归，不等于 185 项 C++/CUDA 部署测试。
- GUI 纯导入/下载端点与 graph 回归：**37 passed**；JavaScript syntax 检查通过。浏览器实际渲染工具不可用，未验证交互渲染，不将 unit/syntax 结果写成浏览器通过。
- 本机 WSL cu129、PyTorch 2.13.0+cu129、RTX4090：真实执行 CVOnly `--pt portable.pt --pt2 node.pt2`，不同 stem 双产物生成成功，保存/reload selfchecks 均通过。代表结构为 22 原子 alanine fixture，CoordNum → mean 为一维 CV，cutoff 3 Å、max_neighbors 32、history 容量 16，代表有向邻居 182 条；这些是部署测试输入，不是生产科学默认值。
- 最终输入/实现 guard 更新后，重新生成 CUDA 双产物，再独立运行 `validate_model.py`：`portable.pt/node.pt2` 均 `ok=true`，N=22、D=1、M=182，四项 CV/bias/force/virial 输出为 CUDA float64。指定 GPU-Sampling-dev/ecde6b56 独立构建的 C++ loader 两次均返回 `AOTI_SMOKE_OK`：TorchScript backend 的字典有 10 项（包含保留输入键），AOTI backend 为 4 项 ABI 输出，bias 均为 0；整体复验命令退出码 0。这些检查属于独立步骤，不是 compile 自动启动部署验证。
- 新 portable skill 已通过 `skill-creator/scripts/quick_validate.py`；`agents/openai.yaml` 已用现有 PyYAML 解析，核对 interface、44 字符 short_description、含 `$pygas-compile-workflow` 的 default_prompt 与默认 implicit invocation；62 个仓库相对文件链接和 `git diff --check` 通过。

本机原始证据位于 `workspace/compile-workflow-20261011-smoke/analysis/`：`contract-final-pt.json`、`contract-final-pt2.json`、`cpp-final-pt.log`、`cpp-final-pt2.log`；同任务 `simulation/node.build.py` 和 `node.compile.json` 保存最终构建源码及来源记录。此轮没有真实远端主机部署、生产 MD 或性能比较；C++ loader 成功不替代新的端到端 MD/重启矩阵，GUI 浏览器实际渲染仍未验证。

### 14.7 2026-12-01 单源包的本地验证

单源验证从 pyGAS `59c5ce36` 和 PyDyn `sampling@a1e6cb70` 开始。Windows CPU 检查覆盖旧导入的类身份、图构建与编译、脚本与 wheel 资源、断开梯度及内部 FP32 / 外部 FP64 的 WT 历史策略。RTX 4090 / PyTorch 2.13.0+cu129 上，两碳 fixture 的 CVOnly、静态 umbrella、MetaD、WTMetaD、OPES 均通过 PyDyn eager 与内存 TorchScript 的 NVE 对照以及各后端精确分段续算。另以禁用 JIT 的真实 3 步 MD 核验 eager。独立 GPU-Sampling 对相同静态模型的两种文件分别加载并执行 20+10 步，固定输入的四项输出以及各阶段的两格式 CV/hills/thermo 文本最大绝对差均为 0。详细新旧版本对照、范围及原始结果见本地工作区 `workspace/single-source-refactor-20261201/`。这些结果针对工程 fixture。

单源包最终 CPU 回归 222 项通过，PyDyn 原宿主套件在隔离进程中 1740 项通过。Linux CPython 3.10 的最终 PyDyn wheel 内含邻居与两个原生执行扩展；在两仓之外安装后，300 原子 resident NPT 和 CUDA AOTI 均通过。PyDyn 的五类采样、四种系综、两种产物共 40 组同后端分段续算逐位一致，双向切换产物的最大绝对差为 `1.78e-15`。小体系 NVE 完整步旧/新 eager/新内存 TorchScript 中位数分别为 7.100/7.000/6.991 ms；300 原子 GaN NPT resident 旧/新中位数为 5.216/5.198 ms，差异小于轮间波动。环境为 RTX 4090 与 cu129，历史、势和邻居条件相同的组内比较才有意义。

### 14.8 2026-12-01 原有 MetaD 与 WTMetaD 的对照

以 pyGAS `59c5ce36` 与 PyDyn `sampling@a1e6cb70` 的冻结源码为基线。单源重构移动了模块，Gaussian 偏置、邻居计算和重加权源码按命名空间归一后相同。模型求导封装有改动，需将相同输入送入原模型和新模型。回归用例 [test_metad_compatibility.py](../tests/test_metad_compatibility.py) 独立计算普通与 well-tempered Gaussian 在每次沉积前的偏置及解析导数，同时核对非正交晶胞下的力、九项 virial、提交时机和历史内容。从旧文件继续使用的作业应保留原文件和匹配的历史；冻结的构建源码仍按原先的来源指纹重放。

最终 Windows CPU 回归共 228 项通过，包括 6 项解析导数回归。旧新 CPU 对照覆盖三组精度策略、0 到 8,192 个 hill、原始 `.pt` 加载、精确 WT 缓存、周期 CV、Cutoff / NeighborList / Grid 各自的旧策略、图构建和 WT 重加权。相同执行顺序下，所测输出、历史和日志一致。22 原子 NVE 的试验覆盖普通 MetaD 与 WTMetaD 的 `.pt`、`.pt2` 和精确缓存 WT `.pt`，并比较连续运行和载入旧历史后的逐步结果。该试验里，即使使用同一旧版本，从文本 hills 分段续算也会和连续运行产生微小差别。

比较速度时，同一块 GPU 先运行同版本配对取得波动参考，再用新旧版本交替运行相同 MD 输入，保持物理势、CV、历史长度、沉积和输出频率及后端一致。中位耗时、逐对原始数据、不确定度和分路线结论记录在本机 `workspace/metad-preservation-20261201/ACCEPTANCE.md`。性能验收在独立进程中执行，不在模拟步内加计时或对照逻辑。

本轮 RTX 4090 完整步计时使用外部单调时钟。对原有 PyDyn 内存 TorchScript 入口，300 原子 GaN 的普通 MetaD 独立确认实验（24 对）和 WT（10 对）给出的单侧 95% 减速上界分别是 2.42% 和 3.60%。对同一 GPU-Sampling 二进制加载新旧 pyGAS 产物，22 原子、从 4,096 条 hill 开始继续沉积的普通及 WT `.pt`、`.pt2` 和精确缓存 WT `.pt` 五条路线，最高上界为 3.26%。2,048 原子、100,000 条真实 hill 的 GaN NPT 对照上界为 4.52%。这些上界描述了各自负载和同一工具链的测量精度。

复现历史 GaN 轨迹时需固定建模源版本或原始产物。对 2,048 原子、100,000 条真实 hill 的固定构型，`59c5ce36` 和单源重构分别重建的模型在 CUDA 上给出逐位相同的 CV、bias、原子力和 virial。同一原归档 `.pt` 在两代加载器上也逐位一致。更早期归档的邻居模块以 `cell.detach()` 重建邻居向量，2026-09-03 的 `a7d6f54` 将最后一次矩阵乘法接回晶胞梯度；在该构型上归档与两代重建之间的最大偏置 virial 分量差为 1,806.13 eV。精确续算应沿用原归档模型。

### 14.9 2026-12-01 GPU-Sampling OPES 修复与部署对照

修复前的实测基线包括 `GPU-Sampling-dev@7529f413` 和较早的 `ecde6b56` 二进制。后者涉及的加载器和两碳 NVE 路线与 `7529f413` 一致，两提交在 `src/` 的差异属于 NHC 实现。修复以 `7529f413` 为基线构建，运行的三份 C++ 源码与后来提交的 `GPU-Sampling@644f53e7` 一致。两碳 NVE 在旧格式第 8 步沉积后恢复到第 20 步时，相对连续运行的 kernel 状态、CV 和原子位置分别出现约 `1.11e-8`、`2.88e-8` 和 `1.44e-8 Å` 的差值。在第 7 步未沉积时切分，通过 `1e-10` 容差。旧宿主用已沉积的核重算初始力，旧格式缺少原始偏置贡献，因此新宿主读取旧检查点时仍会给出提示并重算。

| 核对范围 | 修复后的实测结果 |
|---|---|
| 按格式 2 从第 7、8 步恢复 | 两碳 NVE 的同格式、双向跨格式恢复均通过。第 8 步四个组合的最终位置差为 0 Å，最大速度差为 2.17×10⁻¹⁹ Å/fs。还覆盖连续两段 `run`、非周期末步、错配构型、容量回滚扩容、状态终止和 BXYZ/ZBXYZ 结构恢复。 |
| 变胞状态 | Berendsen NPT 核对了完整步的几何和首次恢复。恢复整个系综仍需要宿主提供相应的积分器状态。 |
| 单独启用 TorchScript | CUDA 12.9、LibTorch 2.13.0 上，普通 MetaD、WTMetaD、缓存 WT 的 `.pt` 各跑 40 步，力、热力学、沉积与原子输出与双后端构建一致。OPES 第 8 步沉积后的 `.pt` 续算通过。`.pt2` 被明确拒绝。本机没有配套 CUDA 11.8 工具链供此轮重测。 |
| 替换 C++ 宿主后运行原 MetaD | 五条部署路线的实测输出一致。普通 MetaD `.pt` 和 WT `.pt2` 的完整步单侧 95% 减速上界分别为 1.88% 和 1.94%。 |

格式 2 保留原先九个字段及其顺序。写入时按 dtype 复用固定页主机缓冲区，为每个字段保留形状和 stride。双精度两碳样例的 17 个字段由两个底层 storage 保存，数值和逐字段存档一致，两版可互读。每步保存的压力输入测得优化后的配对耗时变化为 −3.60%，单侧 95% 减速上界为 +1.40%。在每种后端 10,240 步的对照中，修复版多保留了固定的 1,536 字节进程内 CUDA allocated memory，观察窗口内没有增长。CV、5,120 次沉积记录和末态原子文件与基线逐字节相同。

全程有邻居的 OPES `.pt2` 稳态另做 16 组四进程试验。两碳 NVE 每次运行 280 步，按 0.1 fs 步长计时第 84–280 步，196 个计时步都有非零偏置力。旧新数值逐项相同。完整步配对耗时变化 +1.42%，两种单调时钟的单侧 95% 上界分别为 +5.84% 和 +5.98%。现有数据尚无法排除这一负载有 5% 减速。先前混合轨迹的计时窗口有 305 步没有邻居，结果只描述该混合负载。各次原始数据可在本地任务 `workspace/metad-preservation-20261201/` 中追溯。

### 14.10 2026-12-04 接口精简回归

Windows CPU 全量测试为 221 项通过、2 项 PyDyn CUDA 测试跳过。源码隔离构建 sdist，再用 sdist 构建 wheel。通过安装后的入口在源码树外编译 v2 图、重载 TorchScript、运行合约检查和 AIMatterLab 的构建样例。Edge 验证了图导入、保存、构建和合约检查。

在 PyDyn `main@c087d70` 的历史验证中，WSL RTX 4090 测试了 eager、内存 TorchScript、独立 `.pt` 与 `.pt2`。WTMetaD 在完整步分段后复现坐标、动量、晶胞和 hill 历史，恢复后的首个力包无需新增模型求值。PyDyn hybrid 下静态偏置 `.pt` 与 `.pt2` 的能量、力、virial 和两步轨迹满足绝对误差 `1e-12`。2026-12-04 源码复核确认 `c087d70` 与 `2cbc4b8` 的 `pydyn/` 和 `pyproject.toml` 相同。GPU 测试入口见 [test_pydyn.py](../tests/test_pydyn.py) 和 [静态交接示例](../aimlab-tools/tests/pydyn-static/README.md)。

按 `origin/GPU-Sampling@644f53e7` 源码在 CUDA 12.6 与 LibTorch 2.13.0 上构建 C++ 端。静态偏置在代表性有效历史和邻居输入上比较 eager、TorchScript、Python AOTI 和 C++ AOTI，最大绝对差为 `1.39e-17`。两种产物都完成两步 `GASMD`，记录的 CV、热力学量和重启结构逐字节一致。常规 `GASMD` 路线在转发前拒绝邻居溢出。单独调用 C++ runner 可绕过该邻居计数检查，容量边界仍需在调用端保证。本轮未重做 resident 性能对照和生产采样。

### 14.11 PyDyn 外部 resident 绑定回归

Windows Python 3.11 和 PyTorch 2.13.0+cpu 上运行 `python -m pytest -q tests`，223 项通过，2 项 PyDyn CUDA 用例因缺少设备跳过。新增回归检查静态力包的独立所有权、原生完成步的步钟更新、同一步刷新、无效力包拒绝及保存后的恢复。原生积分和共享邻居使用 PyDyn 的联合设备用例验证。

2026-12-04，在 WSL2、RTX 4090、Torch 2.11.0+cu128 和 CuPy 13.6 上，将 PyDyn 公开注册接口 v1 与独立 pyGAS 接入分支联合验证。两个 wheel 的完整 GPU 采样回归共 234 项通过。其中 9 项专项覆盖磁盘和内存 TorchScript 的 resident NPT、跨执行路径的完整步恢复、默认流和共享非默认流上的观察器刷新、已提交力包与公开结果的独立存储，以及 eager、非单位权重、MetaD 等配置的 hybrid 路径。分别安装两个 wheel 后，也从源码树外验证了 PyDyn 普通 MD 和 pyGAS GUI 的配置保存、模型构建及验证。

300 原子 GaN 的 MTTK NPT 使用相同的 NEP、共享近邻和静态 umbrella 产物，分别在上游内嵌版本与外置 pyGAS wheel 上确认 `execution_type == "resident"`。5 对独立进程交替运行，每次预热 20 步，再计时 5 组各 40 个完整步。旧版与新版各自的中位数为 4.55 和 4.65 ms/步，逐对新旧耗时比的中位数为 1.010。220 步末坐标、动量与晶胞通过绝对容差 1e-10 对照。这组数据适用于所测静态 GaN 算例。

<a id="limitations"></a>
## 15. 已知限制与后续改进

以下限制仍影响相关计算和验证路径。

| 优先关注点 | 当前事实 / 建议验证 |
|---|---|
| C++ 与 Python 校验对齐 | 补全 manifest 解析、SHA-256、名称/schema 和 shape 校验；新增损坏/错配文件负例 |
| Bundle 发布可靠性 | 现为 staging 后逐文件 replace；如需崩溃/并发安全，使用带版本目录与单一发布指针的设计并测试失败恢复 |
| 私有 export API | AOTAutograd/FakeTensor/ShapeEnv 是版本敏感层；集中封装，升级 torch 前执行完整 route/gradient/restart 回归 |
| 科学 metadata | 占位单位/reducer、可空 source 哈希需要发布前完整性检查，不能依赖开发者记忆 |
| CV 覆盖 | 当前 pytest 不是所有 colvar 的导数/几何矩阵；逐类补数学极限、空边、FP32/64、script/export 测试 |
| 几何与 neighbor parity | 多镜像/partial-PBC/高倾斜/小 bin 数需目标 GPU 测试；types filter 后 edges 必须同步 |
| PathSampling / FFS | 事件规则随目标构建和配置变化。增加入口、边界、事件、日志和停止时机的组合测试 |
| 历史/容量同步成本 | count 的 `.item()`、邻居溢出检查、contiguous 和日志都有可能影响端到端性能；先 profile 再优化 |
| 复现实验可移植性 | 某些历史报告引用临时验证脚本，未全部进入 tests；逐步把小 fixture 和脚本正式版本化 |

独立 OPES 的实现范围为单 walker 的 METAD 和 EXPLORE。PLUMED MPI 多 walker、实验性 kernel neighbor list 和 `OPES_EXPANDED` 尚无对应实现。当前 C++ 重启测试范围见第 14.9 节。

常见排错顺序：格式/后缀 → 配对 manifest 与哈希 → Python/LibTorch/CUDA/ABI/GPU → N/D/dtype/device → 邻居/history/K 容量 → CV 顺序/单位/周期/reducer → 梯度/状态更新顺序 → 日志时序与分析输入。shape 或 state 错误不能通过放宽数值容差解决。

<a id="maintenance"></a>
## 16. Skills、文档维护与提交规范

10 个 portable skills 的责任分工：

| skill | 维护范围 |
|---|---|
| [pygas-workflow](../agents/skills/pygas-workflow/SKILL.md) | 总路由、完整流程编排与跨模块约定 |
| [pygas-compile-workflow](../agents/skills/pygas-compile-workflow/SKILL.md) | 保存图 YAML 的独立编译、输入/输出与代码闭包边界 |
| [pygas-build-bias-model](../agents/skills/pygas-build-bias-model/SKILL.md) | MetaD/WTMetaD/墙势模板 |
| [pygas-build-cv-model](../agents/skills/pygas-build-cv-model/SKILL.md) | CVOnly 与 level/reducer |
| [pygas-build-monitor-model](../agents/skills/pygas-build-monitor-model/SKILL.md) | status/commitor 和停止边界 |
| [pygas-check-gpumd-contract](../agents/skills/pygas-check-gpumd-contract/SKILL.md) | 保存产物验证、GAScfg/run.in 对接 |
| [pygas-manage-workspace](../agents/skills/pygas-manage-workspace/SKILL.md) | 目录、任务来源、产物配对与状态 |
| [pygas-analyze-trajectory](../agents/skills/pygas-analyze-trajectory/SKILL.md) | 逐帧模型调用、extxyz/CSV/图 |
| [pygas-reweight-metad](../agents/skills/pygas-reweight-metad/SKILL.md) | WTMetaD hills/rbias/FES/收敛 |
| [pygas-opes](../agents/skills/pygas-opes/SKILL.md) | OPES 算法/状态、PLUMED 对照与 flooding |

每个 skill 的 `SKILL.md`、references、assets、scripts 和 `agents/openai.yaml` 都属于维护范围，但按实际受影响内容修改，不进行无语义字符串替换。`agents/skills/` 随对应实现一起发布。维护 dev 功能的 Skill 时记录所需 API 或版本能力。辅助脚本可从源码目录调用，也可使用 wheel 中的安装路径。调用时明确脚本及任务数据路径。

`.agents/` 和本机已有且已被忽略的 `.codex/` 保存机器私有开发 Skill；本机路径、工具链选择和开发测试编排不复制进正式 Skills，不自动 stage、force-add、同步或发布。用户级安装副本是本机层，其修改/同步是 Git 之外的独立授权动作。迁移私有目录前检查目标仓库 ignore 规则；2026-10-13 同步为相邻 GPUMD 补上 `.agents/` 忽略项，现有 `.codex/` 忽略规则保留；其他 checkout 仍须核对自身规则，不能仅凭目录名认定私有文件不会发布。被私有 Skill 引用的未跟踪工具不自动成为不发布文件，仍按用户指定范围管理。正式和私有 Skill 的分层不要求把已有可迁移验证脚本或仓库测试代码搬出版本管理。

任务按阶段闭环：审阅/草稿、独立编译（选定产物与 exporter selfcheck）、模型构建、离线分析、GPUMD handoff、实际执行各自完成相关检查。独立 `pygas compile` 不调用外部部署 validator、改写 YAML/GAScfg、启动 MD 或提交作业，后续步骤由 Skill/agent 分别编排。复用已有科学选择和任务授权，只询问会改变科学含义的未决项；等待时继续独立工作。普通单后端使用不强制创建第二后端或跑完整实现矩阵；开发修改和双后端部署仍保留相关本机功能/GPU、状态边界、双向重启、性能和内存验收，缺必需证据不得宣称部署就绪。明确请求的完整 v2 双产物与 `.pt2` 硬门禁不变。

本机开发测试必须对应被修改的源码：验证未提交改动时，用包含授权源码和测试的隔离快照构建，并记录 commit、dirty 差异与二进制来源，不拿旧 clone 的二进制当新实现证据。模拟/本地 FFS 集成验收使用独立测试 campaign 与状态目录，不推进生产 campaign；准备配置不自动提交作业，已有 campaign/stage 提交授权可在范围内复用。系统包安装、科学属性覆盖、FFS 保护文件修改和发布保持明确授权要求。

2026-10-13 本轮仅修改代理指令、Skill 元数据/引用和模板首行说明，并同步两份新手手册；没有修改运行逻辑、张量 ABI、状态 schema 或可用命令实现。适用静态检查已完成：官方 `quick_validate.py` 对 12 个已修改 Skill 通过（pyGAS 正式 9、GPUMD 正式 1、本地开发 2），复用现有缓存 PyYAML 6.0.3，未安装依赖；22 个修改 Markdown 的本地链接/围栏、4 个模板去首 docstring 后与 HEAD 的 AST 等价及两仓库 `git diff --check` 均通过。另做 CPU 标注、dev AOTI/OPES 重启和 FFS 准备/隔离模拟三个只读决策场景审阅；这不是模型或 MD 运行证据，本轮未执行 GPU、MD、重启、性能或远端任务。用户级安装副本随后获得明确授权并已修改；两份副本的结构、引用、围栏和 UI 元数据检查通过，连同前述 12 个项目/本地开发 Skill，官方 `quick_validate.py` 共 14/14 通过。该本机更新不涉及安装依赖或发布。

同日 fast 合并到 pyGAS `dev@49bbead` 后，本次提交增量恢复此前正式指令修改并将 `pygas-compile-workflow` 纳入同一范围规则；保留 fast 编译/加速实现、10 个正式 Skill 表及第 14.5/14.6 节历史运行证据。本轮重新检查当前 10 个正式 Skill 与 UI 元数据（10/10 通过）、23 个修改 Markdown 的本地链接/围栏/冲突标记、4 个模板相对当前 HEAD 的运行 AST 等价及 `git diff --check`，均通过。此为静态指令/文档验收，没有把历史 132/185 项 CPU 回归或 GPU loader 结果记作本轮重跑。原 stash 保留，里面的 PyDyn 源码、独立手册、sampling_validation 和 `.pyc` 不属于本次提交。

本指南承担整体架构、接口和证据索引；[中文新手手册](pyGAS_User_Guide_CN.md) / [英文新手手册](pyGAS_User_Guide_EN.md) 承担用户工作流与科学说明。**每次修改代码都要核对并更新本指南的受影响章节，再交付或提交**；若确实不影响开发文档，在交付说明中记录核对结论。功能更新提交前还要同步两份新手手册的可用命令、产物、行为和限制；新增或调整 ABI、状态槽位、核心模块或测试口径不得只修改新手手册。

GPU-Sampling 相关更新按第 10 章核对指定分支，记录提交、日期及影响证据的未提交差异。跨仓库改动分别审查。分支和推送目标随任务授权确定。

提交前检查：

- 源码、模板、图生成与文档使用相同 API 名称和 shape；所选 `.pt` 或 `.pt2` 有保存后回读和对应合约的回归证据。
- 新失败路径有测试，不吞错、不静默 fallback，不把假设写成科学默认值。
- 测试报告标明环境、commit、容差、计时范围以及未验证项；未运行的 GPU 测试明确说明。
- 文档的仓库内链接可解析；普通 clone 能读到核心结论，不依赖 Git 忽略工作区。
- 检查 PyDyn 兼容版本、GPU-Sampling 目标分支及每个仓库的相关改动。

<a id="local-cu129"></a>
## 附录：本机 CUDA 12.9.1 工具链

以下是 2026-09-04 的**本机部署快照**，不属于其他开发者的必需绝对路径：

| 项目 | WSL 路径/值 |
|---|---|
| Python | `/home/tensor/gpu-sampling-py213-cu129/bin/python` |
| Torch / LibTorch | `2.13.0+cu129`；LibTorch 来自同一 wheel 的 `torch` 目录 |
| Toolkit | `/home/tensor/toolchains/cuda-12.9.1`；NVCC `12.9.86` |
| GPU-Sampling | `/home/tensor/GPUMD/build-py213-cu129/gpu-sampling` |
| 独立 loader | `/home/tensor/GPUMD/build-py213-cu129/gas-aoti-smoke` |
| 隔离命令 wrapper | `/home/tensor/toolchains/cu129.sh` |
| 已验证设备 | WSL Ubuntu 22.04、RTX 4090/sm_89 |

```bash
bash /home/tensor/toolchains/cu129.sh python /absolute/path/build_model.py
# 在包含 run.in 的模拟目录内：
bash /home/tensor/toolchains/cu129.sh /home/tensor/GPUMD/build-py213-cu129/gpu-sampling
```

wrapper 只选择当前子进程环境，不把旧构建脚本自动改为 dual，也不修改系统默认 CUDA。远端部署应重建匹配环境或提供经过验证的 runtime bundle；仅复制有本机动态库路径的可执行文件不是完整安装。完整本机安装、依赖锁和自检来源位于 `workspace/export-cu129-20260904/README.md`。
