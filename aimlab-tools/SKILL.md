---
name: pygas-aimlab-tools
description: 在 AIMatterLab 中使用 pyGAS 构建采样模型、验证保存模型、重建 WTMetaD 或 OPES 自由能面，以及核对 GPU-Sampling 和 PyDyn 的联用接口。
---

# 在 AIMatterLab 中运行 pyGAS 工具

本 skill 随 pyGAS 仓库源码 commit 一起提交，只覆盖本仓库声明的四个功能：构建 CV 工作流模型、验证序列化 bias 模型、WTMetaD 重加权、OPES 重加权。所有路径都是**仓库相对路径**，不使用开发者机器的绝对路径、账户或凭据。联用接口和最小目标验收见 [联用运行指导](runtime-composition.md)；生产调度不由本 skill 自动执行。

声明与生产调用映射的机器可读来源是 `manifest.json`；人类速查手册是 `manual.md`；测试总入口是 `tests/README.md`。**生产调用声明（`manifest.functions[].operation.command`）与接入检查用例（`tests.cases`）是两件事**：前者描述 Studio 引擎路由的真实生产 argv，后者只验证用户环境可用与声明计算可运行。

## 适用任务

- 运行 AIMatterLab 从已保存 CV 图渲染的 `build_bias.py`，生成所选采样模型和 manifest（`pygas.build`）；
- 在给定结构上验证已保存 pyGAS 模型的路由、张量形状、类型和有限性（`bias.validate`）；
- 用 WTMetaD 产物与 `GASGaussian.txt`、`fes.yaml` 重建 rbias 与重加权 FES（`pygas.reweight`）；
- 用有头 `OPES_COLVAR` 日志与 OPES `fes.yaml` 计算 OPES 重加权 FES（`pygas.opes-reweight`）；
- 在用户环境验证上述入口可安装、可导入、可运行并产出声明产物。

不适用：生产 MD/训练与调度、无目标证据的 AOTI 跨机部署通过声明、科学收敛性判断、代码正确性回归。

## 所需上下文

- 仓库根（本仓库 checkout）与任务运行目录（独立、全新；产物不要写回仓库）。
- Python >= 3.10 与 `manifest.json` 中 `environment.requirements` 列出的依赖；生产调用还要求 Studio 环境已注册 `{python}` 与 `{executable:pygas}`（`pygas.entrypoints.cli` 的 console script）。
- 结构文件：ASE 可读的 extxyz/`model.xyz`，包含非奇异模拟胞；`GAScfg.yaml` 的 `n_atoms` 必须等于结构原子数。
- 图的科学定义（CV/Switch/Bias 选择、参数、单位、周期性）必须来自已保存的工作流 YAML 或用户明确输入，不得由本 skill 擅自替换。
- 登记 pyGAS 源码提交，并核对目标 Python 中 `import pygas` 与环境登记的 `pygas` 命令对应的版本。使用 pyGAS 0.2 时，先确认 AIMatterLab 能从 `pygas/` 读取该提交的 CV 目录，再用任务结构验证图可以渲染。登记或加载目录失败时，可用 `pygas gui` 编辑工作流并通过 `pygas compile` 编译。[联用版本说明](runtime-composition.md#aimatterlab-图编排与-pygas-020)

## 安装入口

在隔离环境中安装本项目的 wheel，或在仓库根安装源码。需要运行仓库 pytest 时可选用 `.[test]`。

```text
python -m pip install -e .
```

安装校验（只验证环境可用，不运行科学计算）：

```text
python -c "import torch, numpy, ase, yaml; import pygas; print(torch.__version__, ase.__version__)"
pygas --help
```

源码调用可将仓库根加入 `PYTHONPATH` 后使用 `python -m pygas`。CPU 测试 wrapper 支持源码树和已安装的 wheel。

## 生产调用声明（operation.command）

`manifest.functions[].operation.command` 按 Studio 引擎契约给出真实生产 argv；token 规则：`{python}`、`{entrypoint}`、`{executable:<name>}`、`{skill:<name>}`、`{<输入 id>}`、`{<参数 id>}`；数组参数按元素展开，可选 flag 与值用独立 token、省略时两者一并省略。依据是随 Studio 工具接入 skill 分发的 `references/engine-contracts.json#/engines/<engine>`（本仓库引擎：`pygas.build`、`bias.validate`、`pygas.reweight`、`pygas.opes-reweight`），不引用 Studio 源码位置。

| 功能（engine） | 生产 argv（声明形式） | 真实实现依据 |
| --- | --- | --- |
| `pygas.build` | `{python} {build-bias-py}` | AIMatterLab 适配器启动从图渲染的 `build_bias.py`。`pygas compile` 可直接编译本地图 YAML，两种流程共用 pyGAS 的图渲染和模型导出能力 |
| `bias.validate` | `{python} {entrypoint} {bias-file} {structure-file} --mode {mode} --cutoff {cutoff} --cv-size {cv-size} --device cuda --history {validation-history} --kernel-capacity {kernel-capacity}` | `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py`；`entrypoint` 即该仓库内真实脚本；`mode` 的公开值由 Studio 按契约 parameter_transforms 归一化（声明不预映射）；`history-input`（输入）+`validation-history`（参数）与 `kernel-capacity`（参数）为可选绑定，省略时 flag 与值一并省略 |
| `pygas.reweight` | `{executable:pygas} reweight {bias-file} {gas-gaussian-txt} {fes-yaml}` | `pygas/entrypoints/cli.py` 的 `reweight`；固定名输入 GASGaussian.txt / fes.yaml 必须保留 basename |
| `pygas.opes-reweight` | `{executable:pygas} opes-reweight {opes-colvar} {fes-yaml}` | `pygas/entrypoints/cli.py` 的 `opes-reweight`；固定名输入 OPES_COLVAR / fes.yaml 必须保留 basename |

关键绑定语义：

- `bias.validate` 的 `bias_file`/`structure_file`/`validation_history` 是引擎契约（`references/engine-contracts.json#/engines/bias.validate`）的 **file parameters（字符串 basename）**：声明中既有对应 file 输入端口（任务资源），也有同名参数表达保留 basename 精确匹配 files entry；可选历史文件因此声明为 `history-input` 输入 + `validation-history` 参数。
- `pygas.build` 的 `family`/`cv_definition`/`cv_units`/`atom_selection`/`pbc_convention`/`cutoff`/`output_file` 在图渲染时写入 `build_bias.py`。AIMatterLab 的构建适配器接受 TorchScript 产物。需要 `.pt2` 或双格式时，在匹配工具链中调用独立的 `pygas compile`。
- `bias.validate` 的 `validation`（`atom_selection`/`fd_step`/`fd_atol`）由 Studio 启动后经独立数值检查步骤消费，不属于 `validate_model.py` argv；OPES stateful 有限差分校验未实现。
- `bias.validate` 生产 argv 固定 `--device cuda`，因此生产验证需要可用 CUDA GPU；`.pt2` 的工具链/CUDA/ABI/算力不匹配是硬错误，不能回退 `.pt`。
- `pygas.reweight` / `pygas.opes-reweight` 只认 `{executable:pygas}`（用户环境注册的真实可执行文件）；源码 checkout 的 `python -m pygas` 只是安装替代，不能当作生产声明。

### 核对实际启动和结果

1. 生产任务须提供从当前任务图渲染的 `build_bias.py`，以及该脚本读取的结构和引入的依赖。声明通过 `build-bias-py` 端口携带脚本并固定文件名。
2. 要交付模型及 manifest，使用 v2 图。仅生成 TorchScript 时，在图中显式选择 `artifact_formats: [torchscript]` 和 `deployment_backend: torchscript`。AIMatterLab 渲染后会把图保存为 `workflow.json`，与脚本和结构一起放入任务输入。
3. 本地 CPU 用例 `build.basic` 通过 `pygas compile` 检查编译和重载。工作台联用验收在登记的目标环境执行渲染好的脚本，并检查退出码、模型和 manifest。分别记录声明检查、环境安装、渲染与实际运行的状态。

## 功能、输入输出与参数

每个功能的输入/输出/参数以 `manifest.json` 为准；人类速查见 `manual.md`。要点：

- `pygas.build`：使用图渲染的 `build_bias.py` 生成 `.pt`，使用 v2 图时同时生成 `.manifest.json`。模型家族、CV 定义与单位、原子组、PBC、截断半径和输出路径在渲染时写入。
- `bias.validate`：输入为序列化 bias 模型、代表性结构（默认 `model.xyz`）及可选 history/manifest；输出为 stdout JSON 验证报告；参数为 bias 文件 basename、结构文件 basename、归一化 mode、cutoff、cv-size、可选 kernel-capacity 与 FD 控制对象。
- `pygas.reweight`：输入为 WTMetaD 产物、`GASGaussian.txt`、`fes.yaml`；输出为 `GASrGaussian.txt`、`GASFES.txt`、`FES.png`；参数为 bias 文件 basename。
- `pygas.opes-reweight`：输入为 `OPES_COLVAR`、`fes.yaml`；输出为 `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json`；无必需参数。

## 工作目录

- 生产运行目录是独立的任务输出目录（任意新目录，例如 `workspace/<task>/analysis`）；不要把产物写进仓库，也不要在仓库根堆积输出。
- 固定名输入（GASGaussian.txt、fes.yaml、OPES_COLVAR、build_bias.py）必须按引擎契约的保留 basename 放入运行目录；token 展开的资源路径应与这些 basename 一致。
- 测试 wrapper 以调用时的工作目录作为任务输出目录写出 `manifest.json` 声明的 `expected_outputs`。

## 测试入口

[运行示例](tests/README.md)提供四个独立 CPU 用例、命令和通过标准。每个 `run-test.py` 使用随源码分发的测试输入，在指定的空目录中运行，并将产物写入当前工作目录。生产命令由 `manifest.json` 的 `operation.command` 声明，代码回归由仓库 `tests/` 执行。

## 完成与失败判定

完成（该功能在用户环境可运行）需同时满足：

1. 命令退出码为 0；
2. manifest `expected_outputs` 中声明的产物都在任务输出目录存在且结构可解析；
3. 该用例 README 的逐项 `pass_criteria` 全部满足。

失败时保留完整 stdout/stderr、退出码、输入哈希与工作目录；按报错归因到安装/依赖、输入一致性（GAScfg、CV 维数、cutoff、列格式）、产物自检或环境能力，修复后重跑。缺少环境或资源时记录 `blocked` 及原因，不得把文档完成、声明检查通过或适配器一致性检查通过当作安装、功能或科学验证通过。

## 联用配置与最小联合验收

读取 [联用运行指导](runtime-composition.md)，核对所选环境是生成模型、验算模型还是在 MD 进程中消费模型。[build.pydyn-static](tests/pydyn-static/README.md) 用历史接口检查原始静态 bias `.pt` 的交接和两步 MD。使用 `pydyn.sampling` 的 PyDyn 版本依赖独立安装的 pyGAS，按所选后端运行相应的联合用例。GPU-Sampling 和包含其他力场的联合任务分别在各自目标环境测试。未运行记 `not_run`，缺条件记 `blocked`。
