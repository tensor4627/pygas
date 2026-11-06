---
name: pygas-aimlab-tools
description: AimLab 内部工具交付与操作 skill：pyGAS 的 CV 工作流编译（pygas.build）、序列化 bias 模型 GASMD ABI 验证（bias.validate）、WTMetaD rbias/FES 重加权（pygas.reweight）与 OPES 重加权 FES（pygas.opes-reweight）。
---

# pyGAS AimLab 工具交付与操作 skill

本 skill 随 pyGAS 仓库源码 commit 一起提交，只覆盖本仓库声明的四个功能：构建 CV 工作流模型、验证序列化 bias 模型、WTMetaD 重加权、OPES 重加权。所有路径都是**仓库相对路径**，不使用开发者机器的绝对路径、账户或凭据。GPU 采样运行（GPUMD/GPU-Sampling 联调）不在本 skill 范围内。

声明与测试映射的机器可读来源是同目录的 `manifest.json`；人类速查手册是 `manual.md`；测试总入口是 `tests/README.md`。

## 适用任务

- 把已保存的 CV 工作流 YAML 编译为 TorchScript bias 模型（`GASCVModel.pt` + manifest + 编译报告）；
- 在给定结构上验证已保存 pyGAS 模型的 GASMD ABI 输出契约；
- 用 WTMetaD 产物与 `GASGaussian.txt`、`fes.yaml` 重建 rbias 与重加权 FES；
- 用有头 `OPES_COLVAR` 日志与 OPES `fes.yaml` 计算 OPES 重加权 FES；
- 在用户环境验证上述入口可安装、可导入、可运行并产出声明产物。

不适用：MD 采样/训练、GPUMD 调度、AOTI `.pt2` 跨机部署验证、科学收敛性判断、代码正确性回归。

## 所需上下文

- 仓库根（本仓库 checkout）。下面的命令都在仓库根执行；运行产物写入调用者给的独立工作目录，不要写回仓库。
- Python >= 3.10 与 `manifest.json` 中 `environment.requirements` 列出的依赖。
- 结构文件：ASE 可读的 `model.xyz`/extxyz，包含非奇异模拟胞；`GAScfg.yaml` 的 `n_atoms` 必须等于结构原子数。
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

## 功能、输入输出与参数

仓库内与四个功能对应的真实实现：

| 功能（engine） | 真实实现 | 启动方式 |
| --- | --- | --- |
| `pygas.build` | `entrypoints/cli.py` 的 `compile` 子命令 → `tools/compile_workflow.py` | `pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt GASCVModel.pt --device cpu` |
| `bias.validate` | `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py` | `python <脚本> <bias.pt> <model.xyz> --mode bias --cutoff 2.5 --cv-size 1 --history-size 2 --device cpu` |
| `pygas.reweight` | `entrypoints/cli.py` 的 `reweight` 子命令 → `base/analysis.py` | `pygas reweight <bias.pt> GASGaussian.txt fes.yaml` |
| `pygas.opes-reweight` | `entrypoints/cli.py` 的 `opes-reweight` 子命令 → `base/opes_analysis.py` | `pygas opes-reweight OPES_COLVAR fes.yaml` |

- `pygas.build` 的 Studio 引擎契约输入是 `build_bias.py`（由 `tools/graph_workflow.py` 渲染的独立构建脚本）；本仓库的 `pygas compile` 使用同一渲染/导出实现。默认只输出调用目录的 `GASCVModel.pt`，同时写出同 stem 的 `.manifest.json`、`.build.py`、`.compile.json`；已有输出需要显式 `--overwrite`。`.pt2` 需要 Linux/CUDA 且匹配 PyTorch 2.13.0，本 skill 的最小测试不覆盖。
- `bias.validate` 的 Studio 引擎契约使用 `--device cuda`；最小测试用 `--device cpu` 验证 TorchScript ABI。`--history-size` 是验证用的示例历史容量，不是生产容量声明。
- `pygas.reweight` 需要真实 WTMetaD 产物参数；`GASGaussian.txt` 每行是（瞬时 bias, 按 CV 顺序的 hill 中心），`fes.yaml` 需 `grid_min/grid_max/grid_bins`。`rct_stride` 等键按 `base/analysis.py` 的真实解析使用，不发明键。
- `pygas.opes-reweight` 的 `fes.yaml` 只使用 `base/opes_analysis.py` 消费的键：`cv_columns`、`temperature`、`bins`、`lower`、`upper`，可选 `periodic`、`bias_column`、`extra_bias_columns`、`blocks`；`logweight_column` 不被读取。空 bin 的 `probability=0`、`F=+inf` 不得替换为有限值。
- 每个功能的 manifest 入口是 `aimlab-tools/tests/<function>/run-test.py`，参数为 `[]`（最小用例自带固定小资源）；真实科学参数由操作者的任务输入提供，见各用例 README。

## 工作目录

- 构建/验证/重加权的**运行工作目录是独立的产物目录**（任意新目录，例如 `workspace/<task>/analysis`）；不要把产物写进仓库，也不要在仓库根堆积输出。
- 测试 wrapper 以调用时的工作目录作为任务输出目录写出 `manifest.json` 声明的 `expected_outputs`。
- 输入资源可以是仓库内已跟踪文件，也可以是用户任务目录中的真实数据；本 skill 的最小测试只用仓库内资源与 `aimlab-tools/tests/` 内的小资源。

## 测试入口

从仓库根按顺序执行（任一失败先停下排查，不要继续用旧产物凑通过）：

```text
python aimlab-tools/tests/build/run-test.py
python aimlab-tools/tests/validate/run-test.py
python aimlab-tools/tests/reweight/run-test.py
python aimlab-tools/tests/opes-reweight/run-test.py
```

每个 wrapper 建议在全新空目录中运行（例如先 `cd` 到新建的任务输出目录），它把声明产物写到当前目录。功能 → 用例目录、通过标准与失败处理见 `aimlab-tools/tests/README.md` 与各用例 README。测试只证明用户环境可用与声明计算可运行，不做代码正确性回归；完整回归仍在仓库 `tests/` 发布流程中。

## 完成与失败判定

完成（该功能在用户环境可运行）需同时满足：

1. 命令退出码为 0；
2. manifest `expected_outputs` 中声明的产物都在任务输出目录存在且结构可解析；
3. 该用例 README 的逐项 `pass_criteria`（编号 3）全部满足。

失败时保留完整 stdout/stderr、退出码、输入哈希与工作目录；按报错归因到安装/依赖、输入一致性（GAScfg、CV 维数、cutoff、列格式）、产物自检或环境能力，修复后重跑。缺少环境或资源时记录 `blocked` 及原因，不得把文档完成或声明检查通过当作安装、功能或科学验证通过。
