---
name: pygas-aimlab-tools
description: AimLab 内部工具交付与操作 skill：pyGAS 的工作流编译、序列化 bias 契约验证、WTMetaD/OPES 重加权，以及真实力场/MD/采样接口约束和上游静态 artifact 到 PyDyn 的最小联合用例；用户完整组的环境配置与验收由 Studio 承接。
---

# pyGAS AimLab 工具交付与操作 skill

本 skill 随 pyGAS 仓库源码 commit 一起提交，只覆盖本仓库声明的四个功能：构建 CV 工作流模型、验证序列化 bias 模型、WTMetaD 重加权、OPES 重加权。所有路径都是**仓库相对路径**，不使用开发者机器的绝对路径、账户或凭据。联用接口和最小目标验收见 [联用运行指导](runtime-composition.md)；生产调度不由本 skill 自动执行。

声明与生产调用映射的机器可读来源是 `manifest.json`；人类速查手册是 `manual.md`；测试总入口是 `tests/README.md`。**生产调用声明（`manifest.functions[].operation.command`）与接入检查用例（`tests.cases`）是两件事**：前者描述 Studio 引擎路由的真实生产 argv，后者只验证用户环境可用与声明计算可运行。

## 适用任务

- 把已保存的 CV 工作流编译为 TorchScript bias 模型（`pygas.build`，生产启动组合层渲染的 `build_bias.py`）；
- 在给定结构上验证已保存 pyGAS 模型的 GASMD ABI 输出契约（`bias.validate`）；
- 用 WTMetaD 产物与 `GASGaussian.txt`、`fes.yaml` 重建 rbias 与重加权 FES（`pygas.reweight`）；
- 用有头 `OPES_COLVAR` 日志与 OPES `fes.yaml` 计算 OPES 重加权 FES（`pygas.opes-reweight`）；
- 在用户环境验证上述入口可安装、可导入、可运行并产出声明产物。

不适用：生产 MD/训练与调度、无目标证据的 AOTI 跨机部署通过声明、科学收敛性判断、代码正确性回归。

## 所需上下文

- 仓库根（本仓库 checkout）与任务运行目录（独立、全新；产物不要写回仓库）。
- Python >= 3.10 与 `manifest.json` 中 `environment.requirements` 列出的依赖；生产调用还要求 Studio 环境已注册 `{python}` 与 `{executable:pygas}`（`entrypoints.cli` 的 console script）。
- 结构文件：ASE 可读的 extxyz/`model.xyz`，包含非奇异模拟胞；`GAScfg.yaml` 的 `n_atoms` 必须等于结构原子数。
- 图的科学定义（CV/Switch/Bias 选择、参数、单位、周期性）必须来自已保存的工作流 YAML 或用户明确输入，不得由本 skill 擅自替换。

## 安装入口

在仓库根创建隔离环境后安装（`pyproject.toml` 定义了 `pygas` 控制台入口）：

```text
python -m pip install -e '.[test]'
```

安装校验（只验证环境可用，不运行科学计算）：

```text
python -c "import torch, numpy, ase, yaml; import base; print(torch.__version__, ase.__version__)"
pygas --help
```

若只使用源码 checkout 而不安装包，可用 `python -m entrypoints.cli ...` 并把仓库根加入 `PYTHONPATH`；本 skill 的测试 wrapper 采用该方式并把仓库根加入子进程 `PYTHONPATH`。

## 生产调用声明（operation.command）

`manifest.functions[].operation.command` 按 Studio 引擎契约给出真实生产 argv；token 规则：`{python}`、`{entrypoint}`、`{executable:<name>}`、`{skill:<name>}`、`{<输入 id>}`、`{<参数 id>}`；数组参数按元素展开，可选 flag 与值用独立 token、省略时两者一并省略。依据是随 Studio 工具接入 skill 分发的 `references/engine-contracts.json#/engines/<engine>`（本仓库引擎：`pygas.build`、`bias.validate`、`pygas.reweight`、`pygas.opes-reweight`），不引用 Studio 源码位置。

| 功能（engine） | 生产 argv（声明形式） | 真实实现依据 |
| --- | --- | --- |
| `pygas.build` | `{python} {build-bias-py}` | 适配器启动组合层渲染的 `build_bias.py`（`required_inputs=[build_bias.py]`）；仓库侧等价启动入口为 `entrypoints/cli.py`（`pygas compile`），与渲染/导出的 `tools/graph_workflow.py`、`tools/compile_workflow.py` 同路径 |
| `bias.validate` | `{python} {entrypoint} {bias-file} {structure-file} --mode {mode} --cutoff {cutoff} --cv-size {cv-size} --device cuda --history {validation-history} --kernel-capacity {kernel-capacity}` | `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py`；`entrypoint` 即该仓库内真实脚本；`mode` 的公开值由 Studio 按契约 parameter_transforms 归一化（声明不预映射）；`history-input`（输入）+`validation-history`（参数）与 `kernel-capacity`（参数）为可选绑定，省略时 flag 与值一并省略 |
| `pygas.reweight` | `{executable:pygas} reweight {bias-file} {gas-gaussian-txt} {fes-yaml}` | `entrypoints/cli.py` 的 `reweight`；固定名输入 GASGaussian.txt / fes.yaml 必须保留 basename |
| `pygas.opes-reweight` | `{executable:pygas} opes-reweight {opes-colvar} {fes-yaml}` | `entrypoints/cli.py` 的 `opes-reweight`；固定名输入 OPES_COLVAR / fes.yaml 必须保留 basename |

关键绑定语义：

- `bias.validate` 的 `bias_file`/`structure_file`/`validation_history` 是引擎契约（`references/engine-contracts.json#/engines/bias.validate`）的 **file parameters（字符串 basename）**：声明中既有对应 file 输入端口（任务资源），也有同名参数表达保留 basename 精确匹配 files entry；可选历史文件因此声明为 `history-input` 输入 + `validation-history` 参数。
- `pygas.build` 的 `family`/`cv_definition`/`cv_units`/`atom_selection`/`pbc_convention`/`cutoff`/`output_file` 在组合/渲染阶段写入 `build_bias.py`，**不进入 launch argv**；`output_file` 不得以 `.pt2` 结尾（Studio 适配器明确拒绝单 `.pt2` 构建）。
- `bias.validate` 的 `validation`（`atom_selection`/`fd_step`/`fd_atol`）由 Studio 启动后经独立数值检查步骤消费，不属于 `validate_model.py` argv；OPES stateful 有限差分校验未实现。
- `bias.validate` 生产 argv 固定 `--device cuda`，因此生产验证需要可用 CUDA GPU；`.pt2` 的工具链/CUDA/ABI/算力不匹配是硬错误，不能回退 `.pt`。
- `pygas.reweight` / `pygas.opes-reweight` 只认 `{executable:pygas}`（用户环境注册的真实可执行文件）；源码 checkout 的 `python -m entrypoints.cli` 只是安装替代，不能当作生产声明。

### 已知缺口（如实记录）

1. `pygas.build` 的生产启动程序是 Studio 组合层渲染出的 **非仓库跟踪** `build_bias.py` 任务资产；仓库内被跟踪的等价启动入口是 `entrypoints/cli.py`（`pygas compile`），二者复用同一渲染/导出实现，但不是字面同一文件。声明用输入端口 `build-bias-py` 承载该资产，并要求保留 basename `build_bias.py`。
2. 仓库内跟踪的 `tools/generated_build_pt.py` 是历史生成脚本（硬编码未跟踪的 `tools/cv_bias_gui/uploads/CH-8k_4.xyz`），不能作为可运行入口。
3. Studio 当前未实现通用安装/执行配置，本声明通过 Studio 适配器一致性检查不代表 Studio 已能自动配置或运行本工具；实际安装、功能测试与放行仍为 `not_run`。

## 功能、输入输出与参数

每个功能的输入/输出/参数以 `manifest.json` 为准；人类速查见 `manual.md`。要点：

- `pygas.build`：输入为组合渲染的 `build_bias.py` 任务资产；输出为模型 artifact（`.pt`，dual 导出时含 `.pt2`）与 `.manifest.json`；参数为渲染期科学选择（family、CV 定义/单位/原子组、PBC 约定、截距、输出文件）。
- `bias.validate`：输入为序列化 bias 模型、代表性结构（默认 `model.xyz`）及可选 history/manifest；输出为 stdout JSON 验证报告；参数为 bias 文件 basename、结构文件 basename、归一化 mode、cutoff、cv-size、可选 kernel-capacity 与 FD 控制对象。
- `pygas.reweight`：输入为 WTMetaD 产物、`GASGaussian.txt`、`fes.yaml`；输出为 `GASrGaussian.txt`、`GASFES.txt`、`FES.png`；参数为 bias 文件 basename。
- `pygas.opes-reweight`：输入为 `OPES_COLVAR`、`fes.yaml`；输出为 `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json`；无必需参数。

## 工作目录

- 生产运行目录是独立的任务输出目录（任意新目录，例如 `workspace/<task>/analysis`）；不要把产物写进仓库，也不要在仓库根堆积输出。
- 固定名输入（GASGaussian.txt、fes.yaml、OPES_COLVAR、build_bias.py）必须按引擎契约的保留 basename 放入运行目录；token 展开的资源路径应与这些 basename 一致。
- 测试 wrapper 以调用时的工作目录作为任务输出目录写出 `manifest.json` 声明的 `expected_outputs`。

## 测试入口

从仓库根按顺序执行（任一失败先停下排查，不要继续用旧产物凑通过）：

```text
python aimlab-tools/tests/build/run-test.py
python aimlab-tools/tests/validate/run-test.py
python aimlab-tools/tests/reweight/run-test.py
python aimlab-tools/tests/opes-reweight/run-test.py
```

每个 wrapper 建议在全新空目录中运行（例如先 `cd` 到新建的任务输出目录），它把声明产物写到当前目录。功能 → 用例目录、通过标准与失败处理见 `aimlab-tools/tests/README.md` 与各用例 README。测试只证明用户环境可用与声明计算可运行，不做代码正确性回归；完整回归仍在仓库 `tests/` 发布流程中。**wrapper 不能作为生产 `operation.command` 的替代实现。**

## 完成与失败判定

完成（该功能在用户环境可运行）需同时满足：

1. 命令退出码为 0；
2. manifest `expected_outputs` 中声明的产物都在任务输出目录存在且结构可解析；
3. 该用例 README 的逐项 `pass_criteria` 全部满足。

失败时保留完整 stdout/stderr、退出码、输入哈希与工作目录；按报错归因到安装/依赖、输入一致性（GAScfg、CV 维数、cutoff、列格式）、产物自检或环境能力，修复后重跑。缺少环境或资源时记录 `blocked` 及原因，不得把文档完成、声明检查通过或适配器一致性检查通过当作安装、功能或科学验证通过。

## 联用配置与最小联合验收

读取 [联用运行指导](runtime-composition.md)，按实际接口区分产物阶段与同进程运行单元，并由 Studio 为所选完整组配置版本化兼容环境。新增 [build.pydyn-static](tests/pydyn-static/README.md) 用真实上游静态模型和目标 PyDyn 环境检查原始 artifact 交接及两步 MD；原四个 CPU 用例不能替代该项，也不能代替原生 GPU-Sampling 的 gpumd-joint 或 HotPP 三方组合。测试未运行时保持 not_run，缺条件保持 blocked。
