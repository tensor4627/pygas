# reweight.basic — pygas.reweight 最小可运行用例

## 用途

验证用户环境能运行 pyGAS 的 WTMetaD 重加权入口 `pygas reweight`（`pygas/entrypoints/cli.py` → `pygas.base.analysis.run_wtmetad_reweight_from_files`），从 WTMetaD `.pt` + `GASGaussian.txt` + `fes.yaml` 产出 rbias、重加权 FES 与 PNG。只验证安装/依赖/入口/产物契约，不做科学收敛验证。

## 前置条件

- 已按 `aimlab-tools/manual.md` 安装或使用源码 checkout；Python >= 3.10，依赖 torch、numpy、ase、pyyaml、matplotlib。
- 本用例不需要 GPU、不需要网络；`MPLBACKEND=Agg`。
- 仓库 Git 中没有已跟踪的 WTMetaD 产物，本用例用仓库已跟踪的真实构建模板 `agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py` 在临时目录生成最小 WTMetaD `.pt`（与仓库 `tests/test_skill_workflows.py` 使用同一模板与参数）。

## 运行

在新的空任务输出目录中执行：

```text
python <仓库根>/aimlab-tools/tests/reweight/run-test.py
```

wrapper 内部执行的真实命令（路径为绝对路径，临时模型目录结束后删除）：

```text
python <repo>/agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py <case>/model.xyz <tmp>/wtmetad.pt --sigma 0.1 --weight 0.01 --temp 300 --gamma 10
python -m pygas reweight <tmp>/wtmetad.pt <case>/GASGaussian.txt <case>/fes.yaml --rbias-out <cwd>/GASrGaussian.txt --fes-out <cwd>/GASFES.txt --png-out <cwd>/FES.png
```

与 Studio `pygas.reweight` 引擎契约一致的部分：同一 CLI 入口与 `reweight <bias_file> GASGaussian.txt fes.yaml` argv 形状；差异仅为本用例用临时生成的小模型与小资源。

## 输入资源（本目录）

- `model.xyz`：2 原子 H2 extxyz，用于构建模板读取结构。
- `GASGaussian.txt`：3 行 `(bias, cv0)` hill 数据，取自仓库 `tests/test_skill_workflows.py` 的重加权用例示例（`[[0.0,1.0],[0.01,1.1],[0.02,1.2]]`）。
- `fes.yaml`：`grid_min: [0.5]`、`grid_max: [1.5]`、`grid_bins: [10]`，同样取自仓库测试示例。

这些是小规模工程示例，不是科学选择建议；真实任务必须使用真实 hill 数据与用户确定的网格。

## 预期产物（任务输出目录）

| 文件 | 说明 |
| --- | --- |
| `GASrGaussian.txt` | `#! FIELDS bias rct rbias logweight cv0`；3 行（hill 数）× 5 列 |
| `GASFES.txt` | `#! FIELDS cv0 free_energy probability histogram`；10 行（grid_bins）× 4 列 |
| `FES.png` | 一维重加权自由能曲线图（PNG） |

## 通过标准

1. wrapper（构建模板与 CLI 两个真实入口）退出码为 0；
2. 三个声明产物存在且非空；
3. `GASrGaussian.txt`、`GASFES.txt` 首行以 `#! FIELDS` 开头，数值部分可被 `numpy.loadtxt` 解析且列数与头一致；
4. `GASrGaussian.txt` 为 3×5、`GASFES.txt` 为 10×4；
5. `FES.png` 以 PNG 魔数开头且字节数 > 0。

## 失败处理

保留完整 stdout/stderr 与退出码。区分：构建模板失败（torch/ase）、CLI 入口失败（模型不是 WTMetaD、`GASGaussian.txt` 列数不足、`fes.yaml` 网格键缺失/维度不一致、matplotlib 缺失）。不要伪造 hill 数据、手改 FES 或把失败运行当作已收敛结果；本用例通过不代表重加权收敛、FES 精度或生产网格有效。
