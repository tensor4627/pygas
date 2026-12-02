# build.basic — pygas.build 最小可运行用例

## 用途

用一份随仓库分发的 CV 图检查本地 `pygas compile` 是否能生成并重新加载 TorchScript 模型。AIMatterLab 的 `pygas.build` 在任务中执行从图渲染的 `build_bias.py`，该启动路径需要用真实任务脚本单独验收。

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
python -m pygas compile <case>/workflow.yaml -m <case>/model.xyz -c <case>/GAScfg.yaml --pt <cwd>/GASCVModel.pt --device cpu
```

`python -m pygas` 与控制台 `pygas compile` 共用 `pygas.entrypoints.cli` 和 `pygas.tools.compile_workflow`。wrapper 使用可定位的源码根或已安装的 wheel。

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
| `GASCVModel.build.py` | 本地编译器保存的构建源码，带输入和源码指纹 |
| `GASCVModel.compile.json` | 编译报告；`ok=true`、`route=bias`、`selfchecks.torchscript.saved_reload_selfcheck=passed` |

## 通过标准

1. wrapper（以及内部真实入口）退出码为 0；
2. 三个声明产物都存在且非空；
3. 编译报告 `ok=true`、`route=bias`、`selfchecks.torchscript.saved_reload_selfcheck=passed`；
4. manifest `route=bias` 且 TorchScript artifact 指向本目录的 `GASCVModel.pt`。

## 失败处理

保留完整 stdout/stderr 与退出码，按报错区分：依赖/安装缺失、图校验失败（`validate_graph` 报错）、GAScfg 与结构/工作流不一致、已有输出冲突（需授权后 `--overwrite`）。不以旧产物或手改 manifest 制造通过；本用例通过不代表 GPU-Sampling 加载或科学运行通过。
