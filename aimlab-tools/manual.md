# pyGAS 工具操作手册（AimLab 内部）

本手册是 `manifest.json` 的精简人类操作说明。机器可读声明以 `manifest.json` 为准；测试总入口见 `tests/README.md`。所有路径相对于 pyGAS 仓库根。

## 1. 用途

pyGAS 是 GPU-Accelerated Sampling 的 Python 层，本声明覆盖四个可独立运行的功能：

| 功能 | 用途 | 主要产物 |
| --- | --- | --- |
| `pygas.build` | 把已保存 CV 工作流 YAML 编译为 TorchScript bias 模型 | `GASCVModel.pt`、`GASCVModel.manifest.json`、`GASCVModel.compile.json` |
| `bias.validate` | 在给定结构上验证序列化模型的 GASMD ABI | 验证 JSON 报告 |
| `pygas.reweight` | 从 WTMetaD 产物 + `GASGaussian.txt` 重建 rbias 与重加权 FES | `GASrGaussian.txt`、`GASFES.txt`、`FES.png` |
| `pygas.opes-reweight` | 从有头 `OPES_COLVAR` 计算 OPES 重加权 FES | `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json` |

本手册不覆盖 MD/训练、GPUMD 调度、AOTI `.pt2` 跨机部署与科学收敛判断。

## 2. 安装

在仓库根，用隔离环境安装（`pyproject.toml` 定义 `pygas = entrypoints.cli:main`）：

```text
python -m pip install -e '.[test]'
```

依赖：Python >= 3.10、torch、numpy、ase、pyyaml、matplotlib。生产 GPU 采样需要 Linux/WSL2 与匹配 CUDA 的 PyTorch；AOTI `.pt2` 需要 Linux/CUDA 的 PyTorch 2.13.0 工具链。只使用源码 checkout 时也可用 `python -m entrypoints.cli ...` 并把仓库根加入 `PYTHONPATH`。

环境自检（不运行科学计算）：

```text
python -c "import torch, numpy, ase, yaml; import base; print(torch.__version__, ase.__version__)"
pygas --help
```

## 3. 输入准备

- 结构：ASE 可读的 `model.xyz`（extxyz 等），包含非奇异模拟胞；生产采样按真实体系准备，不要用示例结构代替。
- CV 工作流（`pygas.build`）：已保存的工作流 YAML；CV 定义、单位、周期性、Reduce/Collect 与 Bias 选择必须来自真实任务输入。`GAScfg.yaml` 至少含 `n_atoms`、`cv_size`、`neighbor_rc`、`max_neighbors`、`max_cv_nums`，且必须与工作流/结构一致。
- 序列化模型（`bias.validate`/`pygas.reweight`）：真实 `.pt`/`.pt2`/`.manifest.json` 产物；`bias.validate` 另需代表性结构与 `cutoff`、`cv_size`、`mode`。
- `GASGaussian.txt`（`pygas.reweight`）：每行 `bias cv0 cv1 ...`，行数等于已沉积 hill 数；不得手工伪造轨迹。
- `OPES_COLVAR`（`pygas.opes-reweight`）：UTF-8、数值行之前有 `#! FIELDS ...` 头；可选 `#! SET` 元数据；数值行必须与头列数一致且全有限。列名必须与 fes.yaml 的 `cv_columns`/`bias_column` 对应。
- `fes.yaml`：`pygas.reweight` 用 `grid_min/grid_max/grid_bins`（可选 `rct_stride`、`cv_labels`、`max_free_energy`）；`pygas.opes-reweight` 用 `cv_columns`、`temperature`、`bins`、`lower`、`upper`（可选 `periodic`、`bias_column`、`extra_bias_columns`、`blocks`）。

## 4. 参数

真实 CLI 参数（`pygas --help` / `python <脚本> --help` 是权威来源）：

- `pygas compile CV.yaml -m model.xyz -c GAScfg.yaml [--pt OUT.pt] [--pt2 OUT.pt2] [--device cpu|cuda:0] [--overwrite]`：省略 `-m/-c` 时用调用目录的 `model.xyz`/`GAScfg.yaml`；`--pt2` 需要 Linux/CUDA 与匹配工具链。
- `python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py MODEL STRUCTURE --mode {auto,bias,monitor,cvonly,opes} --cutoff C --cv-size N [--history HISTORY] [--history-size N] [--kernel-capacity N] [--device cpu|cuda]`。
- `pygas reweight MODEL.pt|.pt2|.manifest.json [GASGaussian.txt] fes.yaml [--rbias-out] [--fes-out] [--png-out] [--device] [--bias-name] [--rct-stride]`。
- `pygas opes-reweight OPES_COLVAR fes.yaml [--fes-out] [--npz-out] [--png-out] [--summary-out]`。

本声明的四个最小用例把参数固定为小规模示例值（见各用例 README），它们不是生产默认值或科学建议。

## 5. 运行

1. 选一个独立任务输出目录并进入；不要写回仓库。
2. 按需执行真实入口，例如：

```text
pygas compile /path/CV.yaml -m /path/model.xyz -c /path/GAScfg.yaml --pt GASCVModel.pt --device cpu
python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py bias.pt model.xyz --mode bias --cutoff 2.5 --cv-size 1 --history-size 2 --device cpu
pygas reweight wt.pt GASGaussian.txt fes.yaml
pygas opes-reweight OPES_COLVAR fes.yaml
```

3. 环境可运行性最小验证按 `tests/README.md` 的顺序运行四个 wrapper：

```text
python aimlab-tools/tests/build/run-test.py
python aimlab-tools/tests/validate/run-test.py
python aimlab-tools/tests/reweight/run-test.py
python aimlab-tools/tests/opes-reweight/run-test.py
```

## 6. 输出读取

- `GASCVModel.pt`：TorchScript，`Dict[str, Tensor]` ABI，外部 dtype 为 double；交给 GPU-Sampling/GPUMD 加载。
- `GASCVModel.manifest.json`：`route`、ABI 输入输出、`artifacts` 路径与 sha256、来源哈希；构建后先核对再部署。
- `GASCVModel.compile.json`：`ok`、`route`、`selfchecks`（saved-reload 自检）、`toolchain`、`compile_bindings`；编译自检通过不等于 GPU-Sampling 运行通过。
- `GASrGaussian.txt`：`#! FIELDS bias rct rbias logweight cv0 ...`，节点偏置轨迹。
- `GASFES.txt`：`#! FIELDS cv0 ... free_energy probability histogram`，扁平 FES。
- `FES.png` / `OPES_FES.png`：目视曲线，不是收敛证据。
- 验证报告 JSON：`ok`、`mode`、`n_atoms`、`cv_size`、`cutoff`、`n_edges`、`outputs` 张量摘要、`warnings`。
- `OPES_FES.txt` 列：按 `cv_columns` 顺序的 CV 中心、`probability`、`free_energy_eV`；空 bin 保持 `inf`。
- `OPES_FES.npz` 键：`axes`、`probability`、`free_energy`、`log_weights`、`effective_sample_size`、`block_rmse`。
- `OPES_FES_summary.json`：`effective_sample_size`、`samples`、`finite_bins`、`total_bins`、`block_rmse_eV`、`weighting`、`rct_used`。

## 7. 错误处理

- 退出码非 0：保留完整 stdout/stderr 与命令，按报错归因（依赖导入、GAScfg/结构不一致、CV 维数、列格式、已有输出冲突、设备能力）。
- 已有产物冲突：`pygas compile` 默认拒绝覆盖；只在用户明确授权替换时加 `--overwrite`。
- 模型 ABI 验证失败：按 route/键名/形状/有限性/周期性/cutoff 逐项核对，不要改容差绕过；`.pt2` 的工具链/CUDA/ABI/算力不匹配是硬错误，不能回退成 `.pt` 冒充通过。
- 重加权失败：核对 `GASGaussian.txt` 列数（bias + CV）与 fes.yaml 网格维数是否一致；不要伪造 hill 数据。
- 缺环境/缺资源：记录 `blocked` 与原因，不以声明检查通过代替安装或功能验证；不把短轨迹/空 bin 的工程结果报告为收敛或势垒结论。
