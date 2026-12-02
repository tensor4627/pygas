# pyGAS 联用接口与运行环境

本文件供在 AIMatterLab 中配置 pyGAS、PyDyn 和 GPU-Sampling 的用户使用。先根据运行方式选定生产模型和消费模型的环境，再核对二者的接口与版本。组合验证所需的环境、任务输入和结果应逐次登记。

## 源码身份与支持范围

验收时记录 pyGAS 源码提交、声明快照，以及所选 GPU-Sampling 或 PyDyn 消费者的实际源码提交。依据消费者源码核对接口，另行记录目标环境及联合用例结果。

### AIMatterLab 图编排与 pyGAS 0.2.0

使用 pyGAS 0.2 时，在 AIMatterLab 登记源码 checkout，并在目标环境安装与该源码配套的 pyGAS。支持新版布局的工作台从 `pygas/tools/catalog.py`、`pygas/tools/graph_workflow.py` 和 `pygas/base/` 读取节点、渲染接口与科学实现。AIMatterLab `d1cef05` 仅支持旧源码布局，搭配 pyGAS 0.2 时会在读取节点目录时受阻。遇到此情况，可以用 `pygas gui` 编辑图，再用 `pygas compile` 生成产物。

2026-12-02 在 AIMatterLab 适配分支 `codex/aimatterlab-pygas-compat` 核对了 pyGAS 0.2.0（实现提交 `a92ac25`）的源码检查、节点目录和 CPU 构建。用 [双原子示例](tests/build/workflow.yaml) 的 CV 图和结构生成 v2 TorchScript 任务，渲染并执行 `build_bias.py`，得到 `.pt` 和配对 manifest，随后在 CPU 上加载模型并检查输出。CUDA、AOTI 和目标 MD 仍需按下表验收。

| 方向与模式 | 真实入口、边界与条件 | 最小验收 |
| --- | --- | --- |
| AIMatterLab CV 图 → 已保存模型 | AIMatterLab 从所登记的 pyGAS 源码渲染 `build_bias.py`，`pygas.build` 在目标环境执行该脚本并生成 `.pt`。含 `.pt2` 的构建走下方独立 CLI | 在目标环境检查脚本退出码以及 v2 图生成的模型和 manifest |
| 本地图 YAML → 已保存模型 | `pygas compile` 读取图 YAML、ASE 结构和已有 `GAScfg.yaml`，默认保存 TorchScript `.pt`，可显式选择 `.pt2`。生产者可用独立 Python 环境 | `build.basic` 用 CPU 检查 CLI 编译和保存后重载 |
| 序列化产物 → Python 契约消费者 | `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py` 通过 `pygas.export.ArtifactRunner` 加载 `.pt`、`.pt2` 或 manifest 选择的产物，并在代表结构上调用 | `validate.basic` 使用 CPU TorchScript。生产 `bias.validate` 固定 CUDA，须在真实设备另验 |
| `.pt` → GPU-Sampling 原生 MD | 消费者 `src/main_sampling/gas-model-runner.cu` 使用 CUDA `torch::jit::load`，由采样 route 在 MD 步内调用；原生二进制需要匹配 LibTorch/CUDA，**不要求在原生进程中安装 Python pyGAS** | GPU-Sampling 交付中的 `aimlab-tools/tests/gpumd-joint/run-test.py` 对完整 bundle 实际运行；Python reload 不能替代此项 |
| `.pt2` + manifest → GPU-Sampling 原生 MD | 同一 native loader 的 AOTI 路线；导出阶段与原生消费可以分环境，但工具链和 artifact gate 必须同时满足 | 针对显式选择的 AOTI bundle 进行独立目标验收；无 `.pt` 自动回退 |
| Python 模型或产物 → 外部插件版 PyDyn | `pygas.build_model` 或手写模型交给 `pygas.integrations.pydyn.PyGASForceModel`，采样状态由 `pygas.runtime.BiasRuntime` 管理。装有 `sampling` extra 的兼容 PyDyn 与 pyGAS、CuPy、Torch 共用一个 CUDA 进程。模型对象默认走内存 TorchScript，显式 `backend="eager"` 直调 Python | 对应 PyDyn sampling 交付的联合用例显式覆盖所选后端，并记录从模型调用到已提交 MD 步的结果 |
| 上游静态 `.pt` → 历史 PyDyn 二步 MD | 历史 `pydyn.bias` 版 PyDyn 自带独立版本化的采样逻辑，消费脚本按原接口在 CUDA 进程加载模型 | `build.pydyn-static` 生成 umbrella `.pt`，交由对应版本的 `aimlab-tools/tests/runtime/run-test.py` 实际加载并运行两步 MD |

PyDyn `main` 从 `3643bc5` 起通过 `pydyn.sampling` 转发旧 API，`sampling` extra 依赖 `pygas>=0.2.0,<0.3`。安装时先使用本项目的 wheel 或 PyDyn 安装说明给出的配套 pyGAS Git 提交，再安装 PyDyn 的采样依赖。历史 `pydyn.bias/` 随各自消费者版本保留，来源见其 `pydyn/bias/integration_origin.json` 或 `upstream.json`。`build.pydyn-static` 核对历史 `pairs_v1` 静态 umbrella 的产物交接。动态 MetaD、OPES、masked 和 resident 各用自己的联合用例。[PyDyn 安装说明](https://github.com/tensor4627/pydyn/blob/3643bc5267eeeff069d0d73a0cbc4403aa15d230/README.md#prerequisites)

## 依赖与加载约束

| 阶段 | 必需条件与来源 |
| --- | --- |
| 编译与离线分析 | `pyproject.toml`：Python >=3.10，torch/numpy/ase/pyyaml/matplotlib；源码安装提供 `pygas` console script。普通 TorchScript 没有统一的 2.13.0 精确 pin，目标兼容仍须用真实产物验证 |
| AOTI 导出 | `pygas.export.export_model_bundle` 在请求 AOTI 时要求 Linux/WSL、CUDA 输入和 PyTorch 基础版本 2.13.0。需提供可用的编译工具链、明确的 max_neighbors/动态范围及代表输入 |
| Python AOTI 消费 | `ArtifactRunner` 核对选定 artifact 哈希、manifest 路径、完整 `torch.__version__`、CUDA 版本、C++ ABI、GPU compute capability；有序输入输出、dtype、shape、容量也须满足 |
| 原生 AOTI 消费 | 所审查 native loader 要求 package 基础版本与 LibTorch 同为 2.13.0，并检查 CUDA/ABI/设备和元数据；二进制须确实启用 AOTI。不能只比较文件扩展名或借用其他环境通过记录 |
| PyDyn 同进程运行 | 在同一环境配置 PyDyn、pyGAS、Torch、CuPy、CUDA 及所用物理力场。静态 resident 需符合目标版本的原生 ABI 和静态 TorchScript 要求。加入 HotPP 或其他力场后，在目标环境验证这一完整组合 |

训练、模型导出、Python 验证和 native MD 可以分别登记环境；**同一解释器里的实时依赖冲突不能用两个 venv 解决**。不得自动放宽 pin、切换源码分支、改写原环境登记或替换模型/后端。选定 `.pt2` 不兼容时保留失败，不改走 `.pt`。

## 数据、调用与状态约定

- bias/CV route 输入包括 `positions[N,3]`、`cell[3,3]`、有向 `side_array[E,2]`，以及适用的 `cv_traj`、`bias_traj`、`saved_cv_nums`。浮点外部 ABI 为 float64；边索引为 int64，历史计数按该 loader 的整数 ABI 传递。
- 输出包含 `cv_now[D]`、标量 `bias`、`forces[N,3]`、九个 virial 值；长度、shape、有限性与 route 必须检查。坐标/截距使用 Å，bias 为 eV，力为 eV/Å，virial 为能量单位；CV 的定义和单位由实际模型说明，不擅自换算。
- 原子数、原子/元素顺序、PBC 与 cell、CV 维数、neighbor_rc/max_neighbors 和容量应与模型及消费者配置一致。代表结构必须实际建立邻居表；Python 成功不证明 native 邻居容量或同步安全。
- MetaD/WTMetaD 的 hill 和 OPES 的核状态由消费者按已完成的 MD 步管理。支持 OPES format 2 的 GPU-Sampling（如 `GPU-Sampling@644f53e7`）在周期、停止或运行结束时保存二进制状态及对应的 `<opes_state_path>.xyz`。续算时将该原子文件用作 `model.xyz`，并在 `OPES` 行给出配对状态。旧版存档以同一步的 `restart.xyz` 配对，旧格式缺失沉积步的实际偏置力。PyDyn 使用自身的成对 checkpoint 清单和生成目录。应对所选消费者比较连续和分段运行两条路径。
- 模型受力和偏置是 MD 内部调用，不能每一步另行提交外部作业。共享设备、张量所有权、stream 同步和失败后的状态由所选消费者检查；本包不绕过其 hook、积分器或恢复限制。
- 监控 route 使用 `commitor` 与 `status`，不是 bias 的替代；本轮四个生产功能及新增静态交接不扩展为任意监控/路径采样的自动执行支持。

## 联合测试与执行指导

1. 取得对应的版本化 pyGAS 和消费者交付。先完成单工具依赖检查；缺程序、真实资源或设备记 `blocked`，未执行记 `not_run`。
2. 历史静态产物交接按 [最小交接用例](tests/pydyn-static/README.md) 执行 `build.pydyn-static`。分别指定生产者 Python、目标 Python、消费者 commit、环境身份及全新输出目录。生成后计算哈希，目标使用原字节加载并运行 MD。外部插件版 PyDyn 执行其对应的模型对象或产物联合用例。
3. GPU-Sampling 原生消费：使用对应消费者交付的 `gpumd-joint` 入口。输入 bundle 必须含真实 `run.in`、`model.xyz`、`GAScfg.yaml`、NEP 力场、选定 `.pt` 或 `.pt2`+manifest，并使用 `joint-case.json` 绑定源码/环境/二进制与所有输入哈希及有界输出判据。producer 可在独立环境准备 bundle；native 进程必须实际加载同一产物并运行，不能用本包 CPU 验证结果替代。
4. 若任务同时使用 HotPP 或其他力场、MD 和 pyGAS，在目标环境执行包含这三部分的联合用例。静态 EMT/PyDyn 用例只验证其自身组合。
5. 逐阶段保留源码/包与环境身份、命令、artifact 与 receipt 哈希、退出码和真实输出检查，使用 `passed / failed / blocked / not_run`。仅修改交付材料时，安装、GPU 和科学联合运行仍为 `not_run`。

用工具配置记录和实际执行回执确认所选环境与工具已就绪。声明检查核对字段和映射。最小联合用例核对该输入和环境能否执行，也应单独验证科学精度、收敛和生产适用性。
