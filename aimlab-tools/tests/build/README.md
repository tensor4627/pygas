# build.basic — pygas.build 最小可运行用例

## 用途

验证用户环境能通过仓库真实入口把一份已保存的 CV 工作流编译成 TorchScript bias 模型，并产出 manifest 与编译报告。只验证安装/依赖/入口/产物契约，不做代码正确性回归、GPU 采样或 AOTI 验证。

## 前置条件

- 已按 `aimlab-tools/manual.md` 安装或使用源码 checkout；Python >= 3.10，依赖 torch、numpy、ase、pyyaml。
- 本用例不需要 GPU、不需要网络；使用 CPU TorchScript 路径（`--device cpu`）。

## 运行

在**新的空任务输出目录**中执行（产物写到当前目录，不写回仓库）：

```text
python <仓库根>/aimlab-tools/tests/build/run-test.py
```

wrapper 实际执行的命令（路径由 wrapper 解析为绝对路径）：

```text
python -m entrypoints.cli compile <case>/workflow.yaml -m <case>/model.xyz -c <case>/GAScfg.yaml --pt <cwd>/GASCVModel.pt --device cpu
```

`python -m entrypoints.cli` 的实现是仓库 `entrypoints/cli.py` 的 `compile` 子命令 → `tools/compile_workflow.py`，与安装后的 `pygas compile` 是同一入口。wrapper 为子进程把仓库根加入 `PYTHONPATH`。

## 输入资源（本目录）

- `workflow.yaml`：一维 mean coordination CV、LessThanCubic switch、MetaDGaussianBias 的 metad 工作流（v1 图格式，来源为仓库 `tests/test_graph_workflow.py` 的已验证图结构）。
- `model.xyz`：2 原子 H2 extxyz，10 Å 立方胞、pbc。
- `GAScfg.yaml`：`n_atoms: 2`、`cv_size: 1`、`neighbor_rc: 2.5`、`max_neighbors: 4`、`max_cv_nums: 6`，与图/结构一致。

这些是小规模工程示例，不是科学选择建议。

## 预期产物（任务输出目录）

| 文件 | 说明 |
| --- | --- |
| `GASCVModel.pt` | TorchScript bias 模型，double 外部 dtype、`Dict[str, Tensor]` ABI |
| `GASCVModel.manifest.json` | `pygas-artifact-v1` manifest；`route=bias`，`artifacts.torchscript.path` 指向 `GASCVModel.pt` |
| `GASCVModel.compile.json` | 编译报告；`ok=true`、`route=bias`、`selfchecks.torchscript.saved_reload_selfcheck=passed` |

## 通过标准

1. wrapper（以及内部真实入口）退出码为 0；
2. 三个声明产物都存在且非空；
3. 编译报告 `ok=true`、`route=bias`、`selfchecks.torchscript.saved_reload_selfcheck=passed`；
4. manifest `route=bias` 且 TorchScript artifact 指向本目录的 `GASCVModel.pt`。

## 失败处理

保留完整 stdout/stderr 与退出码，按报错区分：依赖/安装缺失、图校验失败（`validate_graph` 报错）、GAScfg 与结构/工作流不一致、已有输出冲突（需授权后 `--overwrite`）。不以旧产物或手改 manifest 制造通过；本用例通过不代表 GPU-Sampling 加载或科学运行通过。
