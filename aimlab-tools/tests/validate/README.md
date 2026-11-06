# validate.basic — bias.validate 最小可运行用例

## 用途

验证用户环境能运行 pyGAS 的 GASMD ABI 验证入口：先构建一个最小 WTMetaD TorchScript 模型，再用仓库真实脚本 `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py` 在给定结构上验证 route/输出键/形状/有限性。只验证安装/依赖/入口/产物契约，不做 GPU 采样、AOTI 或科学验证。

## 前置条件

- 已按 `aimlab-tools/manual.md` 安装或使用源码 checkout；Python >= 3.10，依赖 torch、numpy、ase。
- 本用例不需要 GPU、不需要网络；`--device cpu`。
- 说明：仓库 Git 中没有已跟踪的 pyGAS 模型产物，因此本用例用仓库已跟踪的真实构建模板 `agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py` 在临时目录生成最小 WTMetaD `.pt`，再交给验证器；该构建模板也被仓库 `tests/test_skill_workflows.py` 使用。

## 运行

在新的空任务输出目录中执行：

```text
python <仓库根>/aimlab-tools/tests/validate/run-test.py
```

wrapper 内部执行的真实命令（路径为绝对路径，临时模型目录在结束后删除）：

```text
python <repo>/agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py <case>/model.xyz <tmp>/wtmetad.pt --sigma 0.1 --weight 0.01 --temp 300 --gamma 10
python <repo>/agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py <tmp>/wtmetad.pt <case>/model.xyz --mode bias --cutoff 2.5 --cv-size 1 --history-size 2 --device cpu
```

与 Studio `bias.validate` 引擎契约一致的部分：同一 `validate_model.py`、同一 `<bias> <structure> --mode --cutoff --cv-size` argv 形状；差异是本最小用例用 `--device cpu` 且 `--history-size 2` 只是验证用示例历史容量（Studio 适配器默认使用 `--device cuda` 且不传 `--history-size`）。

## 输入资源（本目录）

- `model.xyz`：2 原子 H2 extxyz，10 Å 立方胞、pbc；提供非奇异模拟胞与 H–H 1.0 Å 邻接。

## 预期产物（任务输出目录）

| 文件 | 说明 |
| --- | --- |
| `validate-result.json` | `validate_model.py` 的完整 JSON 报告：`ok`、`mode`、`n_atoms`、`cv_size`、`cutoff`、`n_edges`、`outputs` 张量摘要（shape/dtype/device/numel/finite）、`warnings` |

## 通过标准

1. wrapper（构建与验证两个真实入口）退出码为 0；
2. `validate-result.json` 存在且 `ok=true`、`mode=bias`；
3. `n_atoms=2`、`cv_size=1`、`cutoff=2.5`；
4. `outputs.forces.shape=[2, 3]`、`outputs.virial.shape=[9]`（GASMD ABI 形状契约）。

## 失败处理

保留完整 stdout/stderr 与退出码。区分：构建模板失败（torch/ase 导入、结构不可读）、验证器失败（模型 route/键/形状/有限性、结构周期性、`cutoff` 与 `cv_size` 不一致）。不要通过放宽校验或改写模型/报告制造通过；`bias.validate` 通过也不代表目标 GPU-Sampling 环境 smoke test 或 AOTI `.pt2` 通过。
