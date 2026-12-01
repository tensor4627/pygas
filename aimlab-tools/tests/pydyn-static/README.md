# build.pydyn-static：上游产物到 PyDyn 静态采样

本用例验证 `pygas.build` 的历史 `pydyn.bias` 产物交接。上游 umbrella builder 保存 TorchScript，指定的 PyDyn 消费者加载原字节并执行 EMT + 静态 umbrella 两步 MD。外部插件版 `pydyn.sampling` 的模型对象、artifact 和完整执行路径由其对应联合用例验证。交接要求见 [联用运行指导](../../runtime-composition.md)。

## 资源与环境

- 本仓库资源：本目录 `model.xyz`（两 H、2.2 Å 间距、10 Å 全周期立方胞）和 `run-test.py`；builder 为 `agents/skills/pygas-build-bias-model/assets/build_umbrella_cn.py`。
- 生产者：已安装本版本 pyGAS 的 Python >=3.10，torch/ase 等声明依赖。builder 固定选择 TorchScript，不请求 CUDA 导出或 AOTI。
- 消费者：另行取得并登记的 PyDyn 版本化源码/交付，其 `aimlab-tools/tests/runtime/run-test.py` 必须支持 `--forcefield emt --sampling static --bias`、原 artifact 哈希核对和两步 MD。对应安装须满足其 CUDA、CuPy、Torch、ASE 和 vendored runtime 要求。PyDyn 新交付的 commit 应由 Studio 显式传入，不依赖机器上的隐含目录。
- 此联合用例在 Linux/WSL 和实际 CUDA 设备运行；普通 Windows 的无设备检查不计为联合通过。未取得目标程序、设备或资源时记 `blocked`，准备交付而未执行记 `not_run`。
- illustrative 固定参数：umbrella center=0.5、force_constant=0.1 eV、cutoff=3.0 Å、max_neighbors=32、history_capacity=16、cv_size=1；不是生产参数默认值。10 Å cell 满足静态用例的几何安全条件。

## 命令与顺序

使用生产者环境的 Python，从任意 cwd 调用绝对的本 wrapper 路径：

```text
python <pygas-repo>/aimlab-tools/tests/pydyn-static/run-test.py --consumer-repo <registered-pydyn-repo> --consumer-python <target-python> --consumer-commit <full-40-char-sha> --environment-id <registered-target-environment-id> --workdir <new-absolute-output-dir> --timeout 90
```

相对程序/资源均按 wrapper 所在位置解析。输出目录必须不存在且位于两个源码仓库之外；不会覆盖已有输出或改写源码。先用生产者 Python 调用真实 builder，固定 `.pt`；随后计算哈希并把同一文件传给 PyDyn wrapper。目标调用固定 `--forcefield emt --sampling static --bias-cutoff 3.0 --max-neighbors 32 --history-capacity 16 --steps 2`，显式对齐生产者选择，不依赖消费者默认容量；消费者负责自己的完整接口检查和超时。此调用是一个 MD 运行任务内部的静态偏置 hook，不是逐步外部提交。

本 builder 的普通 TorchScript 模式只保存 legacy `.pt`，不会生成 bundle manifest，因而此例不声称已验证 manifest 的容量字段。若使用另一种带 manifest 的产物，消费者的 max_neighbors/history_capacity 必须分别与该 manifest 的 max_neighbors/max_cv_nums 一致，不能复用这里的固定值推断兼容。

## 输出与通过标准

- `producer/static-bias.pt` 非空，`producer/source-info.json` 记录生产者 commit/Python 和真实 builder 命令。
- `consumer/joint-receipt.json` 来自真实目标 wrapper，`status=passed`，消费者退出码为 0；目标自身须检查实际完成两步、有限 E/F/virial、CV、checkpoint/状态及原 bias 哈希。目标 wrapper 缺失或 receipt 不符合时不通过。
- 外层 `joint-handoff-receipt.json` 保留完整目标 receipt、文件哈希、两个源码 commit、环境 ID、命令、退出码和日志位置；生产前后、消费前后 bias 哈希一致。
- 不变更消费者提交，不转换、重建或替换指定产物，不根据失败改选后端。

任一命令非零或输出检查失败记 `failed`；必要环境/资源缺失记 `blocked`（退出码 2）。wrapper 每个子阶段有界，保留 stdout/stderr；超时终止其拥有的 POSIX 进程组并记录失败。原始证据放在用户选择的隔离运行目录，公共交付不携带私有环境路径或账户。
