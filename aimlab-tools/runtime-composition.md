# pyGAS 联用接口与运行环境

本文件随 `guidance.configuration` 交付，描述实际接口及用户配置所需条件；不是新的机器 schema，也不表示环境已经配置或联合测试已经通过。声明仍为严格 v1。开发者交付接口事实、使用指导和最小用例，Studio 对用户选中的完整工具组求依赖闭包、划分运行单元、配置版本化环境并执行联合验收。

## 源码身份与支持范围

验收时记录 pyGAS 源码提交、声明快照，以及所选 GPU-Sampling 或 PyDyn 消费者的实际源码提交。依据消费者源码核对接口，另行记录目标环境及联合用例结果。

| 方向与模式 | 真实入口、边界与条件 | 最小验收 |
| --- | --- | --- |
| 工作流 → TorchScript bias/CV | `pygas compile` 调用 `pygas.tools.compile_workflow` 和 `pygas.export.export_model_bundle`，生成遵循字典张量 ABI 的 `.pt`。生产者可用独立 Python 环境 | `build.basic` 检查编译与保存后重载 |
| 序列化产物 → Python 契约消费者 | `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py` 通过 `pygas.export.ArtifactRunner` 加载 `.pt`、`.pt2` 或 manifest 选择的产物，并在代表结构上调用 | `validate.basic` 使用 CPU TorchScript。生产 `bias.validate` 固定 CUDA，须在真实设备另验 |
| `.pt` → GPU-Sampling 原生 MD | 消费者 `src/main_sampling/gas-model-runner.cu` 使用 CUDA `torch::jit::load`，由采样 route 在 MD 步内调用；原生二进制需要匹配 LibTorch/CUDA，**不要求在原生进程中安装 Python pyGAS** | GPU-Sampling 交付中的 `aimlab-tools/tests/gpumd-joint/run-test.py` 对完整 bundle 实际运行；Python reload 不能替代此项 |
| `.pt2` + manifest → GPU-Sampling 原生 MD | 同一 native loader 的 AOTI 路线；导出阶段与原生消费可以分环境，但工具链和 artifact gate 必须同时满足 | 针对显式选择的 AOTI bundle 进行独立目标验收；无 `.pt` 自动回退 |
| Python 模型或产物 → 外部插件版 PyDyn | `pygas.build_model` 或手写模型交给 `pygas.integrations.pydyn.PyGASForceModel`，采样状态由 `pygas.runtime.BiasRuntime` 管理。装有 `sampling` extra 的兼容 PyDyn 与 pyGAS、CuPy、Torch 共用一个 CUDA 进程。模型对象默认走内存 TorchScript，显式 `backend="eager"` 直调 Python | 对应 PyDyn sampling 交付的联合用例显式覆盖所选后端，并记录从模型调用到已提交 MD 步的结果 |
| 上游静态 `.pt` → 历史 PyDyn 二步 MD | 历史 `pydyn.bias` 版 PyDyn 自带独立版本化的采样逻辑，消费脚本按原接口在 CUDA 进程加载模型 | `build.pydyn-static` 生成 umbrella `.pt`，交由对应版本的 `aimlab-tools/tests/runtime/run-test.py` 实际加载并运行两步 MD |

兼容的 PyDyn sampling 通过 `pydyn.sampling` 转发历史 API。该宿主的 `sampling` extra 声明 `pygas>=0.2.0,<0.3`。历史 `pydyn.bias/` 则随其消费者单独版本化，来源见消费者的 `pydyn/bias/integration_origin.json` 或 `upstream.json`。按所选接口登记实际源码、包版本和测试入口。`build.pydyn-static` 的证据范围是历史 `pairs_v1` 静态 umbrella。动态 MetaD、OPES、masked 和 resident 各用自己的联合用例。

## 依赖与加载约束

| 阶段 | 必需条件与来源 |
| --- | --- |
| 编译与离线分析 | `pyproject.toml`：Python >=3.10，torch/numpy/ase/pyyaml/matplotlib；源码安装提供 `pygas` console script。普通 TorchScript 没有统一的 2.13.0 精确 pin，目标兼容仍须用真实产物验证 |
| AOTI 导出 | `pygas.export.export_model_bundle` 在请求 AOTI 时要求 Linux/WSL、CUDA 输入和 PyTorch 基础版本 2.13.0。需提供可用的编译工具链、明确的 max_neighbors/动态范围及代表输入 |
| Python AOTI 消费 | `ArtifactRunner` 核对选定 artifact 哈希、manifest 路径、完整 `torch.__version__`、CUDA 版本、C++ ABI、GPU compute capability；有序输入输出、dtype、shape、容量也须满足 |
| 原生 AOTI 消费 | 所审查 native loader 要求 package 基础版本与 LibTorch 同为 2.13.0，并检查 CUDA/ABI/设备和元数据；二进制须确实启用 AOTI。不能只比较文件扩展名或借用其他环境通过记录 |
| PyDyn 同进程运行 | 按目标 PyDyn 的采样接口、Torch/CuPy/CUDA 和实际力场求兼容依赖。复用静态 resident 需符合该 PyDyn 版本的原生 ABI 和静态 TorchScript 要求。HotPP 或其他力场加入后，Studio 为完整组计算依赖闭包并执行其联合用例 |

训练、模型导出、Python 验证和 native MD 可以分别登记环境；**同一解释器里的实时依赖冲突不能用两个 venv 解决**。不得自动放宽 pin、切换源码分支、改写原环境登记或替换模型/后端。选定 `.pt2` 不兼容时保留失败，不改走 `.pt`。

## 数据、调用与状态约定

- bias/CV route 输入包括 `positions[N,3]`、`cell[3,3]`、有向 `side_array[E,2]`，以及适用的 `cv_traj`、`bias_traj`、`saved_cv_nums`。浮点外部 ABI 为 float64；边索引为 int64，历史计数按该 loader 的整数 ABI 传递。
- 输出包含 `cv_now[D]`、标量 `bias`、`forces[N,3]`、九个 virial 值；长度、shape、有限性与 route 必须检查。坐标/截距使用 Å，bias 为 eV，力为 eV/Å，virial 为能量单位；CV 的定义和单位由实际模型说明，不擅自换算。
- 原子数、原子/元素顺序、PBC 与 cell、CV 维数、neighbor_rc/max_neighbors 和容量应与模型及消费者配置一致。代表结构必须实际建立邻居表；Python 成功不证明 native 邻居容量或同步安全。
- MetaD/WTMetaD 的历史沉积和 OPES 的 kernel/state 由消费者按真实步序管理；不得每次 force evaluation 就重复沉积。OPES 精确续算须匹配状态与重启间隔及相应用例，两个普通步数用例不证明续算能力。
- 模型受力和偏置是 MD 内部调用，不能每一步另行提交外部作业。共享设备、张量所有权、stream 同步和失败后的状态由所选消费者检查；本包不绕过其 hook、积分器或恢复限制。
- 监控 route 使用 `commitor` 与 `status`，不是 bias 的替代；本轮四个生产功能及新增静态交接不扩展为任意监控/路径采样的自动执行支持。

## 联合测试与执行指导

1. 取得对应的版本化 pyGAS 和消费者交付。先完成单工具依赖检查；缺程序、真实资源或设备记 `blocked`，未执行记 `not_run`。
2. 历史静态产物交接按 [最小交接用例](tests/pydyn-static/README.md) 执行 `build.pydyn-static`。分别指定生产者 Python、目标 Python、消费者 commit、环境身份及全新输出目录。生成后计算哈希，目标使用原字节加载并运行 MD。外部插件版 PyDyn 执行其对应的模型对象或产物联合用例。
3. GPU-Sampling 原生消费：使用对应消费者交付的 `gpumd-joint` 入口。输入 bundle 必须含真实 `run.in`、`model.xyz`、`GAScfg.yaml`、NEP 力场、选定 `.pt` 或 `.pt2`+manifest，并使用 `joint-case.json` 绑定源码/环境/二进制与所有输入哈希及有界输出判据。producer 可在独立环境准备 bundle；native 进程必须实际加载同一产物并运行，不能用本包 CPU 验证结果替代。
4. 选择“HotPP/其他力场 + MD + pyGAS 采样”完整组合时，由 Studio 复用接口侧资源编排独立完整组用例。力场—MD 与采样—MD 两项配对通过不能推出三方通过；本包静态 EMT/PyDyn 用例不证明 HotPP 三方组合。
5. 逐阶段保留源码/包与环境身份、命令、artifact 与 receipt 哈希、退出码和真实输出检查，使用 `passed / failed / blocked / not_run`。仅修改交付材料时，安装、GPU 和科学联合运行仍为 `not_run`。

通用组依赖解析、自动配置和组级激活仍由 Studio 后续实现；v1 的声明检查只核对现有字段、闭包与功能映射，不解析本表或证明版本兼容。短例仅检查环境和声明计算可运行，不承担科学精度、收敛或生产适用性结论。
