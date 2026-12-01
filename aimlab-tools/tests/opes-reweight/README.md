# opes-reweight.basic — pygas.opes-reweight 最小可运行用例

## 用途

验证用户环境能运行 pyGAS 的 OPES 重加权入口 `pygas opes-reweight`（`pygas/entrypoints/cli.py` → `pygas.base.opes_analysis.read_opes_log/reweight_opes_fes/save_opes_fes`），从有头 `OPES_COLVAR` + OPES `fes.yaml` 产出 FES 文本、npz、PNG 与 summary JSON。只验证安装/依赖/入口/产物契约，不证明 FES 收敛或势垒。

## 前置条件

- 已按 `aimlab-tools/manual.md` 安装或使用源码 checkout；Python >= 3.10，依赖 numpy、pyyaml、matplotlib。
- 本用例不需要 GPU、不需要网络；`MPLBACKEND=Agg`。

## 运行

在新的空任务输出目录中执行：

```text
python <仓库根>/aimlab-tools/tests/opes-reweight/run-test.py
```

wrapper 内部执行的真实命令（路径为绝对路径）：

```text
python -m pygas opes-reweight <case>/OPES_COLVAR <case>/fes.yaml
```

与 Studio `pygas.opes-reweight` 引擎契约一致的部分：同一 CLI 入口与 `opes-reweight OPES_COLVAR fes.yaml` argv 形状；差异仅为本用例的小规模示例日志/网格。

## 输入资源（本目录）

- `OPES_COLVAR`：16 行、`#! FIELDS step cv_0 bias` 头的示例日志（两条 `#! SET` 元数据），cv_0 覆盖 [-0.875, 0.875]，每行 `bias` 为有限值。格式按 `pygas.base.opes_analysis.read_opes_log` 的真实解析规则构造。
- `fes.yaml`：一维 CV、`temperature: 300`、`bins: [8]`、`lower/upper: [-1.0]/[1.0]`、`periodic: [false]`、`blocks: 2`；键集合取自 `pygas.base.opes_analysis.reweight_opes_fes` 真实消费的键（`logweight_column` 不被读取）。

这些是小规模工程示例，不是科学选择建议；真实任务必须使用真实 OPES 日志与用户确定的温度/网格。

## 预期产物（任务输出目录）

| 文件 | 说明 |
| --- | --- |
| `OPES_FES.txt` | 8 行（bins）× 3 列：cv_0 中心、probability、free_energy_eV；空 bin 保持 inf |
| `OPES_FES.npz` | `axes`、`probability`、`free_energy`、`log_weights`、`effective_sample_size`、`block_rmse` |
| `OPES_FES.png` | 一维 OPES 重加权自由能曲线图（PNG） |
| `OPES_FES_summary.json` | `effective_sample_size`、`samples=16`、`finite_bins`、`total_bins=8`、`block_rmse_eV`、`weighting`、`rct_used=false` |

## 通过标准

1. wrapper（真实 CLI 入口）退出码为 0；
2. 四个声明产物存在且非空；
3. summary 中 `samples=16`、`total_bins=8`、`rct_used=false`、`effective_sample_size>0`、`finite_bins>=1`；
4. `OPES_FES.npz` 可被 `numpy.load` 读取且包含上述 6 个键，`probability` 为一维 8 点、`log_weights` 覆盖 16 个样本；
5. `OPES_FES.txt` 可被 `numpy.loadtxt` 解析为 8 行 × 3 列；
6. `OPES_FES.png` 以 PNG 魔数开头且字节数 > 0。

## 失败处理

保留完整 stdout/stderr 与退出码。区分：日志格式失败（无 `#! FIELDS` 头、列数与头不一致、非有限值、空轨迹）、`fes.yaml` 失败（缺 `cv_columns/temperature/bins/lower/upper`、维度不匹配、`upper<=lower`、bins<=1）、matplotlib 缺失。不要通过改权重、忽略 rct/zed 语义或伪造日志制造通过；本用例通过只说明工程可运行，不能报告收敛、独立样本或势垒。
