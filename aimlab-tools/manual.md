# pyGAS 工具操作手册（AimLab 内部）

本手册是 `manifest.json` 的精简人类操作说明。机器可读声明以 `manifest.json` 为准（`functions[].operation.command` 是生产调用，`tests.cases` 是环境/可运行性检查，二者分离）。所有路径相对于 pyGAS 仓库根。

## 1. 用途

pyGAS 是 GPU-Accelerated Sampling 的 Python 层，本声明覆盖四个可独立运行的功能：

| 功能 | 用途 | 主要产物 |
| --- | --- | --- |
| `pygas.build` | 组合渲染的 `build_bias.py` 编译 TorchScript bias 模型 | 模型 artifact（`.pt`；dual 导出含 `.pt2`）、`.manifest.json` |
| `bias.validate` | 在给定结构上验证序列化模型的 GASMD ABI | stdout JSON 验证报告 |
| `pygas.reweight` | 从 WTMetaD 产物 + `GASGaussian.txt` 重建 rbias 与重加权 FES | `GASrGaussian.txt`、`GASFES.txt`、`FES.png` |
| `pygas.opes-reweight` | 从有头 `OPES_COLVAR` 计算 OPES 重加权 FES | `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json` |

本手册增加有界联用验收指导，详见 [联用运行指导](runtime-composition.md) 和 [上游静态模型到 PyDyn](tests/pydyn-static/README.md)。不覆盖生产 MD/训练调度或科学收敛判断；AOTI 部署必须在其真实目标另行验收。

## 2. 安装

在仓库根，用隔离环境安装（`pyproject.toml` 定义 `pygas = entrypoints.cli:main`）：

```text
python -m pip install -e '.[test]'
```

依赖：Python >= 3.10、torch、numpy、ase、pyyaml、matplotlib。生产调用还要求 Studio 环境注册 `{python}` 与 `{executable:pygas}`（console script 的真实路径）。生产 GPU 采样需要 Linux/WSL2 与匹配 CUDA 的 PyTorch；AOTI `.pt2` 需要 Linux/CUDA 的 PyTorch 2.13.0 工具链。

环境自检（不运行科学计算）：

```text
python -c "import torch, numpy, ase, yaml; import base; print(torch.__version__, ase.__version__)"
pygas --help
```

## 3. 输入准备

- 结构：ASE 可读的 extxyz/`model.xyz`，包含非奇异模拟胞；生产采样按真实体系准备，不要用示例结构代替。`bias.validate` 的 `structure_file` 默认保留名是 `model.xyz`。
- 构建脚本（`pygas.build`）：Studio 组合层由 CV 图渲染的 `build_bias.py` 任务资产，必须保留 basename `build_bias.py`；其内的 CV/Bias 选择必须来自真实任务输入。
- 序列化模型（`bias.validate`/`pygas.reweight`）：真实 `.pt`/`.pt2`/`.manifest.json` 产物；`bias.validate` 另需代表性结构、`cutoff`、`cv_size`、归一化 `mode`（bias/cvonly/opes；适配器把 static/metad/wtmetad 归一化为 bias），可选历史文件（每行 bias + CV 顺序历史值，对应参数 `validation-history`、输入 `history-input`）与可选 artifact bundle manifest。
- `GASGaussian.txt`（`pygas.reweight`）：每行 `bias cv0 cv1 ...`，行数等于已沉积 hill 数；固定保留名 `GASGaussian.txt`，不得手工伪造轨迹。
- `fes.yaml`：`pygas.reweight` 用 `grid_min/grid_max/grid_bins`（可选 `rct_stride`、`cv_labels`、`max_free_energy`）；`pygas.opes-reweight` 用 `cv_columns`、`temperature`、`bins`、`lower`、`upper`（可选 `periodic`、`bias_column`、`extra_bias_columns`、`blocks`；`logweight_column` 不被读取）。固定保留名 `fes.yaml`。
- `OPES_COLVAR`（`pygas.opes-reweight`）：UTF-8，数值行之前有 `#! FIELDS ...` 头；可选 `#! SET` 元数据；数值行必须与头列数一致且全有限。固定保留名 `OPES_COLVAR`。

## 4. 参数

生产 argv 以 `manifest.json` 的 `operation.command` 与 Studio 适配器为准；真实 CLI/脚本参数以 `pygas --help`、各脚本 `--help` 为权威来源。

`pygas.build`（渲染期科学选择，不进入 launch argv）：

- `family`：模型家族；`cv-definition` / `cv-units` / `atom-selection`：CV 定义、单位与 0 基原子组；`pbc-convention`：周期性约定；`cutoff`：邻接截距 Å（与 `GAScfg.neighbor_rc` 一致）；`output-file`：产物 stem，且不得以 `.pt2` 结尾。

`bias.validate`（`--mode/--cutoff/--cv-size/--device cuda`）：

- `bias-file` / `structure-file`：任务输入文件的保留 basename（精确匹配 files entry）；`mode`：归一化 route（bias/cvonly/opes）；`cutoff`：验证截距 Å；`cv-size`：CV 维数；可选 `kernel-capacity`（OPES，省略时由 validate_model.py 使用默认 256，仅提供时追加 `--kernel-capacity`）；可选 `validation-history`：历史文件保留 basename（对应输入 `history-input`），提供时在 `--device cuda` 之后追加 `--history`；可选 `validation`：`{atom_selection, fd_step, fd_atol}` 有限差分控制对象，由 Studio 启动后经独立数值检查步骤消费，不进入 `validate_model.py` argv。

`pygas.reweight`：

- `bias-file`：WTMetaD 产物保留 basename；其余输入为固定名 `GASGaussian.txt`、`fes.yaml`。

`pygas.opes-reweight`：无必需参数；输入为固定名 `OPES_COLVAR`、`fes.yaml`。

## 5. 运行（生产调用）

Studio 引擎路由按下表 argv 启动（`{}` token 展开规则见 `manifest.json` 的 `operation.command` 与各端口默认行为）：

| engine | argv |
| --- | --- |
| `pygas.build` | `{python} {build-bias-py}` |
| `bias.validate` | `{python} {entrypoint} {bias-file} {structure-file} --mode {mode} --cutoff {cutoff} --cv-size {cv-size} --device cuda --history {validation-history} --kernel-capacity {kernel-capacity}` |
| `pygas.reweight` | `{executable:pygas} reweight {bias-file} {gas-gaussian-txt} {fes-yaml}` |
| `pygas.opes-reweight` | `{executable:pygas} opes-reweight {opes-colvar} {fes-yaml}` |

手工等价命令（源码 checkout 可执行；生产声明要求注册的 `pygas` 可执行文件与 `{python}`）：

```text
pygas reweight <bias.pt> GASGaussian.txt fes.yaml
pygas opes-reweight OPES_COLVAR fes.yaml
python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py <bias.pt> model.xyz --mode bias --cutoff 2.5 --cv-size 1 --history-size 2 --device cpu
pygas compile <CV.yaml> -m model.xyz -c GAScfg.yaml --pt GASCVModel.pt --device cpu
```

说明：`model.xyz` 的 `--history-size` 只是手工验证的示例历史容量，不是生产参数；生产声明在提供 `validation-history` 参数时用 `--history` 绑定其保留 basename，省略时 flag 与值一并省略。`pygas.build` 生产启动的是组合渲染的 `build_bias.py`；仓库内没有可运行的已跟踪 build 脚本，手工等价路径是 `pygas compile`。

原有单工具 CPU 验证按 `tests/README.md` 顺序运行四个 wrapper（它们不是生产 argv）；新增联合用例另按其说明执行：

```text
python aimlab-tools/tests/build/run-test.py
python aimlab-tools/tests/validate/run-test.py
python aimlab-tools/tests/reweight/run-test.py
python aimlab-tools/tests/opes-reweight/run-test.py
```

## 6. 输出读取

- 模型 artifact：TorchScript `.pt`（dual 导出时配对 `.pt2`），`Dict[str, Tensor]` ABI，外部 dtype 为 double；交给 GPU-Sampling/GPUMD 加载。
- `<stem>.manifest.json`：`route`、ABI 输入输出、`artifacts` 路径与 sha256、来源哈希；构建后先核对再部署。
- 验证报告（stdout JSON）：`ok`、`mode`、`n_atoms`、`cv_size`、`cutoff`、`n_edges`、`kernel_capacity`、`outputs` 张量摘要、`warnings`。
- `GASrGaussian.txt`：`#! FIELDS bias rct rbias logweight cv0 ...`，节点偏置轨迹。
- `GASFES.txt`：`#! FIELDS cv0 ... free_energy probability histogram`，扁平 FES。
- `FES.png` / `OPES_FES.png`：目视曲线，不是收敛证据。
- `OPES_FES.txt` 列：按 `cv_columns` 顺序的 CV 中心、`probability`、`free_energy_eV`；空 bin 保持 `inf`。
- `OPES_FES.npz` 键：`axes`、`probability`、`free_energy`、`log_weights`、`effective_sample_size`、`block_rmse`。
- `OPES_FES_summary.json`：`effective_sample_size`、`samples`、`finite_bins`、`total_bins`、`block_rmse_eV`、`weighting`、`rct_used`。

## 7. 错误处理

- 退出码非 0：保留完整 stdout/stderr 与命令，按报错归因（依赖导入、GAScfg/结构不一致、CV 维数、列格式、已有输出冲突、设备能力、`{executable:pygas}` 未注册）。
- 已有产物冲突：`pygas compile` 默认拒绝覆盖；只在用户明确授权替换时加 `--overwrite`。
- 模型 ABI 验证失败：按 route/键名/形状/有限性/周期性/cutoff 逐项核对，不要改容差绕过；`.pt2` 的工具链/CUDA/ABI/算力不匹配是硬错误，不能回退成 `.pt` 冒充通过。
- 重加权失败：核对 `GASGaussian.txt` 列数（bias + CV）与 fes.yaml 网格维数是否一致；不要伪造 hill 数据。
- 缺环境/缺资源：记录 `blocked` 与原因，不以声明检查通过代替安装或功能验证；不把短轨迹/空 bin 的工程结果报告为收敛或势垒结论。
- 已知缺口：`pygas.build` 的生产启动程序（组合渲染的 `build_bias.py`）不在本仓库跟踪；仓库内被跟踪的等价启动入口是 `entrypoints/cli.py`（`pygas compile`）。Studio 尚未实现通用安装/执行配置，声明与适配器一致性通过不等于 Studio 可自动运行。
