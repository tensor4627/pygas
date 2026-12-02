# pyGAS AimLab 工具测试总览

本目录是 `aimlab-tools/manifest.json` 声明的测试映射入口，只验证**用户环境可用与声明计算可运行**（安装/依赖/Python 模块/入口/产物），每个声明功能保留必要最小用例，联用模式另有对应目标用例；不承担代码正确性回归、科学精度或生产收敛验证。代码正确性由 pyGAS 仓库原有测试在发布时验证。

**生产调用与测试入口分离**：`manifest.functions[].operation.command` 描述 Studio 引擎路由的真实生产 argv（`{python}`/`{entrypoint}`/`{executable:pygas}`/输入与参数 token，见 `manifest.json` 与 `SKILL.md`），本目录 wrapper 只是环境/可运行性检查入口，**不能**作为生产调用声明或替代生产 argv；生产参数、固定输入名与已知缺口见 `manifest.json`、`SKILL.md` 和 `manual.md`。

## 功能 → 用例覆盖表

| 功能（engine） | 用例 ID | 用例目录 | 用例入口 |
| --- | --- | --- | --- |
| `pygas.build` | `build.basic` | `aimlab-tools/tests/build/` | `aimlab-tools/tests/build/run-test.py` |
| `bias.validate` | `validate.basic` | `aimlab-tools/tests/validate/` | `aimlab-tools/tests/validate/run-test.py` |
| `pygas.reweight` | `reweight.basic` | `aimlab-tools/tests/reweight/` | `aimlab-tools/tests/reweight/run-test.py` |
| `pygas.opes-reweight` | `opes-reweight.basic` | `aimlab-tools/tests/opes-reweight/` | `aimlab-tools/tests/opes-reweight/run-test.py` |

## 所需环境与设备

- Python >= 3.10。使用 pyGAS wheel，或在仓库根执行 `python -m pip install -e '.[test]'`。源码调用也可将仓库根加入 `PYTHONPATH` 后使用 `python -m pygas`。安装 wheel 后可在环境的 `share/pygas/aimlab-tools/tests` 查找四个 CPU 用例。
- 依赖：torch、numpy、ase、pyyaml、matplotlib（`pyproject.toml` dependencies）。
- 原有四个单工具用例走 CPU TorchScript/NumPy 路径（显式 `--device cpu`），单进程串行，不需要 GPU、不需要网络；新增 `build.pydyn-static` 另需真实 CUDA/PyDyn 目标。
- 生产 GPU 采样与 AOTI `.pt2` 需要 Linux/WSL2、匹配 CUDA 的 PyTorch 与 GPU-Sampling 环境；本目录最小用例**不**验证这些能力。
- 每个示例将产物写到当前工作目录。为每次运行选用 `workspace/` 下一个新的输出目录。

## 运行示例

激活安装了 pyGAS 的 Python 环境，然后从源码根目录运行图编译示例。

PowerShell

```powershell
New-Item -ItemType Directory -Force -Path workspace/aimlab-build | Out-Null
Push-Location -LiteralPath workspace/aimlab-build
try {
    python ../../aimlab-tools/tests/build/run-test.py
} finally {
    Pop-Location
}
```

Bash

```bash
mkdir -p workspace/aimlab-build
(cd workspace/aimlab-build && python ../../aimlab-tools/tests/build/run-test.py)
```

同样的步骤可用于 `validate`、`reweight` 或 `opes-reweight`。替换脚本所在的用例目录，并为该用例选择新的输出目录。`validate` 和 `reweight` 会自行构建所需的最小 WTMetaD 模型。

## 各功能原测试与资源位置

真实实现与仓库内原测试（本目录最小用例只引用这些真实入口，不复制套件）：

- `build.basic`：`pygas compile` 调用 `pygas/tools/compile_workflow.py` 和 `pygas/tools/graph_workflow.py`。仓库回归见 `tests/test_compile_workflow.py` 和 `tests/test_graph_workflow.py`。AIMatterLab 的 `pygas.build` 运行任务生成的 `build_bias.py`。它的启动参数见 [操作 skill](../SKILL.md#生产调用声明operationcommand)。
- `bias.validate`：`agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py`；最小模型来自 `agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py`；原测试 `tests/test_skill_workflows.py::test_bias_build_validate_annotate_and_reweight`、`tests/test_graph_workflow.py`。
- `pygas.reweight`：`pygas/entrypoints/cli.py`（`reweight`）→ `pygas/base/analysis.py`；原测试 `tests/test_skill_workflows.py`（reweight CLI）、`tests/test_artifact.py`（模型参数/manifest）。
- `pygas.opes-reweight`：`pygas/entrypoints/cli.py`（`opes-reweight`）→ `pygas/base/opes_analysis.py`；原测试 `tests/test_opes_analysis.py`。

测试资源位置：

- 每个用例的小资源（`model.xyz`、`workflow.yaml`、`GAScfg.yaml`、`GASGaussian.txt`、`fes.yaml`、`OPES_COLVAR`）就在该用例目录内，随本目录一起提交。
- 共享的真实程序资产用仓库相对路径引用，不复制、不搬家：`agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py`、`agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py`。

## 预期输出与通过标准

| 用例 | 任务输出目录中的产物 | 通过标准 |
| --- | --- | --- |
| `build.basic` | `GASCVModel.pt`、`GASCVModel.manifest.json`、`GASCVModel.compile.json` | 退出码 0；compile 报告 `ok=true`、`route=bias`、`selfchecks.torchscript.saved_reload_selfcheck=passed`；manifest `route=bias` 且 `artifacts.torchscript.path` 指向输出目录内 `.pt` |
| `validate.basic` | `validate-result.json` | 退出码 0；`ok=true`、`mode=bias`、`n_atoms=2`、`cv_size=1`、`cutoff=2.5`；`outputs.forces.shape=[2,3]`、`outputs.virial.shape=[9]` |
| `reweight.basic` | `GASrGaussian.txt`、`GASFES.txt`、`FES.png` | 退出码 0；两个文本首行 `#! FIELDS` 且数值列与头一致；`GASFES.txt` 10 行 × 4 列（cv0/free_energy/probability/histogram）；PNG 魔数正确且字节数 > 0 |
| `opes-reweight.basic` | `OPES_FES.txt`、`OPES_FES.npz`、`OPES_FES.png`、`OPES_FES_summary.json` | 退出码 0；summary `samples=16`、`total_bins=8`、`rct_used=false`、`effective_sample_size>0`、`finite_bins>=1`；npz 含 6 个声明键；FES 文本 8 行数值；PNG 魔数正确 |

各用例的逐项判据与命令细节见各自 `README.md`；本表与 `manifest.json` 的 `tests.cases[].pass_criteria` 一致。

## 结果记录位置

每次真实执行记录：工具 commit（`aimlab-tools/` 所在提交）、`manifest_sha256`/`declaration_sha256`、环境（OS、Python、torch/ase 等版本、是否安装包）、每条命令、退出码、产物路径与解析结果、日志位置。建议把每次运行目录、日志和本 checker 报告一起保存；本仓库内只保留声明与小资源，不提交运行产物。

## 未通过处理

1. 退出码非 0：保留完整 stdout/stderr，按报错归因到依赖/安装、输入一致性（GAScfg 与结构、CV 维数、cutoff、列格式）、已有输出冲突或环境能力。
2. 产物缺失或不可解析：核对工作目录是否正确、命令是否完整执行、文件是否被 `--overwrite` 拒绝覆盖；不要用旧产物或手工改写数据制造通过。
3. 环境缺依赖/设备：记录 `blocked` 及原因（例如无 torch、无 matplotlib、无 CUDA），不要以声明检查通过代替真实安装或功能验证。
4. `.pt2`、GPU-Sampling 原生联调、科学收敛：不在原四个 CPU 用例或新增 PyDyn 静态用例范围；它们需要另行记录 `blocked`/`not_run` 与证据，不能引用本目录结果声称通过。

## 新增实际消费者交接

| 功能 | 用例 ID | 说明 |
| --- | --- | --- |
| pygas.build | build.pydyn-static | [真实静态 artifact 到 PyDyn 两步 MD](pydyn-static/README.md) |

按 [联用运行指导](../runtime-composition.md) 取得明确版本的消费者和目标环境，独立执行该联合用例。它可以使用独立生产者与消费者 Python；目标 MD/力场/采样的完整依赖必须在同一运行单元满足。此项不是原四项 CPU 用例的延伸通过结果，也不证明 HotPP 三方组或 native AOTI。
