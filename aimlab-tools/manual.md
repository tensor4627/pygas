# 在 AIMatterLab 中使用 pyGAS

在 AIMatterLab 中，pyGAS 可用于构建采样模型、在代表结构上检查已保存的模型，以及从已有日志重建自由能面。使用这些功能前，先在目标环境中安装 pyGAS，再登记 Python 解释器和 `pygas` 命令。工具声明和测试用例见 [manifest.json](manifest.json)。

## 可用功能

| 功能 | 用途 | 主要产物 |
| --- | --- | --- |
| `pygas.build` | 运行 AIMatterLab 从已保存 CV 图生成的 `build_bias.py` | TorchScript `.pt`，使用 v2 图时同时生成配对 manifest |
| `bias.validate` | 在代表结构上加载模型，检查所选路由的输入和输出 | 标准输出中的 JSON 验证报告 |
| `pygas.reweight` | 从 WTMetaD 产物 + `GASGaussian.txt` 重建 rbias 与重加权 FES | `GASrGaussian.txt`、`GASFES.txt`、`FES.png` |
| `pygas.opes-reweight` | 从有头 `OPES_COLVAR` 计算 OPES 重加权 FES | `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json` |

如需把模型交给 PyDyn 或 GPU-Sampling，按目标运行环境完成安装和试跑。历史 PyDyn 静态用例可以检查原始 `.pt` 文件能否被对应版本读取。新版 PyDyn 的 Python 模型和 GPU-Sampling 的 AOTI 部署各自使用对应的目标用例。[联用运行指导](runtime-composition.md) · [历史 PyDyn 静态模型交接](tests/pydyn-static/README.md)

在「工具与资源 → 第三方工具包」登记 pyGAS 的源码目录和版本。工作台从该源码读取 CV 节点并渲染构建脚本，执行环境则通过登记的 Python 和 `pygas` 命令运行工具。使用 pyGAS 0.2 时，选择能识别 `pygas/` 源码布局的工作台版本。若工作台还无法读取节点目录，可以用 `pygas gui --open` 编辑图，再在终端用 `pygas compile` 编译。[联用版本说明](runtime-composition.md)

## 安装

在隔离的 Python 3.10 或更新环境中，安装本项目的 wheel，或在 pyGAS 源码目录执行以下命令。

```sh
python -m pip install -e .
```

安装时会解析 torch、numpy、ase、PyYAML 和 matplotlib。使用与目标 CUDA 匹配的 PyTorch。AIMatterLab 的模型验证入口固定在 CUDA 上运行。导出 `.pt2` 还需要 Linux 或 WSL、PyTorch 2.13.0 和对应的 CUDA 编译工具链。

环境自检（不运行科学计算）：

```text
python -c "import torch, numpy, ase, yaml; import pygas; print(torch.__version__, ase.__version__)"
pygas --help
```

## 准备输入

- 用 ASE 可读的结构文件，确保晶胞可逆。`bias.validate` 的默认结构文件名为 `model.xyz`。
- 选择 `pygas.build` 时，将构建脚本 `build_bias.py`、图快照 `workflow.json` 和图引用的结构作为同一任务的输入。要同时生成模型与 manifest，使用 v2 图。仅构建 `.pt` 时，选择 `artifact_formats: [torchscript]` 与 `deployment_backend: torchscript`。
- 模型验证准备 `.pt` 或 `.pt2`、代表性结构、`cutoff`、`cv_size` 和 `mode`。适配器将 `static`、`metad` 和 `wtmetad` 转为 `bias`，也接受 `cvonly` 和 `opes`。如需验证已有 MetaD 历史，提供 `validation-history`。选用 `.pt2` 时保留配对 manifest。
- WTMetaD 重加权可使用 `.pt`、`.pt2` 或 bundle manifest。给出 `.pt2` 路径时，分析程序从配对 manifest 读取 WTMetaD 参数，因此可在 CPU 上重建自由能面。
- `GASGaussian.txt`（`pygas.reweight`）：每行 `bias cv0 cv1 ...`，行数等于已沉积 hill 数；固定保留名 `GASGaussian.txt`，不得手工伪造轨迹。
- `fes.yaml`：`pygas.reweight` 用 `grid_min/grid_max/grid_bins`（可选 `rct_stride`、`cv_labels`、`max_free_energy`）；`pygas.opes-reweight` 用 `cv_columns`、`temperature`、`bins`、`lower`、`upper`（可选 `periodic`、`bias_column`、`extra_bias_columns`、`blocks`；`logweight_column` 不被读取）。固定保留名 `fes.yaml`。
- `OPES_COLVAR`（`pygas.opes-reweight`）：UTF-8，数值行之前有 `#! FIELDS ...` 头；可选 `#! SET` 元数据；数值行必须与头列数一致且全有限。固定保留名 `OPES_COLVAR`。

## 设置模型和验证参数

构建模型时，在 CV 图中记录模型家族、按序排列的 CV 及单位、从 0 开始编号的原子组、周期边界和以 Å 为单位的邻居截断。验证用截断应与模型和 `GAScfg.neighbor_rc` 一致。AIMatterLab 的构建任务使用 `.pt`。需要 `.pt2` 或双格式时，在兼容工具链中用独立的 `pygas compile` 导出，并保留配对 manifest 供目标加载与检查。

验证模型时，输入参数要使用任务中登记的文件名。需要测试已有历史时，填入 `validation-history`。验证 OPES 模型时，可以指定 `kernel-capacity`，省略时脚本使用 256。AIMatterLab 可另行核对支持的静态偏置导数，有限差分控制项由该检查读取。

重加权时，WTMetaD 另外选择偏置模型文件。其他数据按照上文所列的固定文件名提供。终端的完整参数可以用 `pygas <子命令> --help` 查询。生产任务参数见 [manifest.json](manifest.json)。

## 运行工作台任务或终端命令

在 AIMatterLab 中，`pygas.build` 启动已渲染的 `build_bias.py`。先在任务中保存 CV 图并生成构建脚本，再把脚本和它引用的结构、参考文件交给构建任务。

如果只想在终端编译一份已有图 YAML，运行以下命令。此命令读取给定结构和配置，并保存模型、manifest、构建源码和编译报告。

```sh
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt GASCVModel.pt --device cpu
```

本地安装检查 `build.basic` 使用上面的 CPU 编译入口。它验证 TorchScript 保存和重新加载。验证 AIMatterLab 的实际构建入口还需在目标环境中执行该任务的 `build_bias.py`。

下面的分析和验证命令可在本地单独执行。验证示例中的 2.5 Å 截断和 CV 维数仅对应示例，运行自己的任务时请替换为模型参数。

```text
pygas reweight bias.pt GASGaussian.txt fes.yaml
pygas opes-reweight OPES_COLVAR fes.yaml
python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py bias.pt model.xyz --mode bias --cutoff 2.5 --cv-size 1 --history-size 2 --device cpu
```

示例的 `--history-size` 指定本地验证使用的历史输入规模。AIMatterLab 提供 `validation-history` 时，用 `--history` 传入实际文件名。

可以运行四个独立 CPU 示例，或按目标程序运行联合用例。工作台的实际命令和文件绑定规则见操作 skill。[运行示例](tests/README.md) · [操作 skill](SKILL.md#生产调用声明operationcommand)

## 查看输出

- TorchScript `.pt` 采用张量字典接口。AOTI `.pt2` 采用有序张量接口并需要配对 manifest。GPU-Sampling 两种接口的几何浮点输入均使用 float64。
- `<stem>.manifest.json`：`route`、ABI 输入输出、`artifacts` 路径与 sha256、来源哈希；构建后先核对再部署。
- 验证报告（stdout JSON）：`ok`、`mode`、`n_atoms`、`cv_size`、`cutoff`、`n_edges`、`kernel_capacity`、`outputs` 张量摘要、`warnings`。
- `GASrGaussian.txt`：`#! FIELDS bias rct rbias logweight cv0 ...`，节点偏置轨迹。
- `GASFES.txt`：`#! FIELDS cv0 ... free_energy probability histogram`，扁平 FES。
- `FES.png` / `OPES_FES.png`：目视曲线，不是收敛证据。
- `OPES_FES.txt` 列：按 `cv_columns` 顺序的 CV 中心、`probability`、`free_energy_eV`；空 bin 保持 `inf`。
- `OPES_FES.npz` 键：`axes`、`probability`、`free_energy`、`log_weights`、`effective_sample_size`、`block_rmse`。
- `OPES_FES_summary.json`：`effective_sample_size`、`samples`、`finite_bins`、`total_bins`、`block_rmse_eV`、`weighting`、`rct_used`。

## 排查错误

1. 任务未能启动时，核对登记的 Python 和 `pygas` 路径，再确认构建脚本、结构和参考文件都在任务输入中。
2. 编译提示文件已存在时，先确认选择的输出目录。需要替换已有产物时，使用 `--overwrite`。
3. 加载模型失败时，先核对模型路由和 manifest，再核对目标的 PyTorch 或 LibTorch、CUDA、C++ ABI 和 GPU 架构。通过加载后，再检查代表结构的张量形状、有限性、边界和邻居截断。选定的 `.pt2` 不兼容时，需要在匹配环境中重新生成或加载该产物。
4. 重加权失败时，核对历史文件的列数和 CV 顺序。WTMetaD 的 `GASGaussian.txt` 第一列是偏置，后续各列是 CV，CV 列数应与网格维数相同。OPES 的 `OPES_COLVAR` 必须有对应的列名头。

保存实际命令、退出码和完整日志。若目标程序、数据或 GPU 缺失，在验收记录中写明受阻的环节和原因。
