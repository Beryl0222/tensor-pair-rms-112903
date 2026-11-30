# 相机复信号接口

样例以两种布局保存同一极化输入，在部分像素丢失实或虚部。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## 复 RMS 归一化算子

`pair_rms` 实现可在 CPU 推理和训练中共同使用的复 RMS 归一化算子：

- **前向（推理）**：`bindings` 把每像素的物理排列解释成复数对；只有两部皆有效的对参加组尺度（缺一部的对没有归一值，也不进分母）；归一值按当次标定的复增益和偏置做复乘加得到内部值；组分档做定点编码（有符号整数、最近偶数舍入并饱和、乘尺度解码）。组是否可发取决于合格对数（`min_pairs`）、实际码字的解码幅值（`max_norm`）和解码复模误差（档 `tolerance`）。大跨度输入（如 1e100 与 1e-95 同组）经缩放计算，归一值与实部、虚部各自的伴随都保持可靠。
- **整组预算分配**：全帧所有像素组共享 `cell_cap`，联合优化——先最大化发出组 priority 之和，同分时最小化占用单元，再按组名及档名 UTF-8 字节序决胜（像素行号参与同名组比较）。不做"先独立选档再截断最后几个组"。
- **训练（校准）**：上游伴随按组的复通道顺序给出实部、虚部偏导，梯度定义在定点编码前的内部值上；按标定槽合并所有使用该槽的组贡献；各训练调用方按实际发出档位的解码误差门槛及声明的完整范围决定领取资格，可核对各训练请求缺的是哪一项贡献。
- **重跑**：更换有效位、布局或标定后（`set_valid` / `set_bindings` / `set_calibration`），重跑即得新一轮码字和重建值。

```python
from pair_rms import load_bundle, ComplexRmsNorm

op = ComplexRmsNorm(load_bundle("inputs/exchange.json"))

# 推理：整帧前向 + 整组预算分配
frame = op.run_request("b")
frame.codewords()      # {(像素行, 组): (档名, [(通道, 实码, 虚码), ...])}
frame.reconstructed()  # {(像素行, 组): {通道: 重建复数值}}

# 训练：按调用方门槛与完整范围审计，按标定槽合并梯度
report = op.train("b", "camera-cal")
report.complete        # 完整范围是否全部领到
report.missing         # 缺的是哪一项贡献
report.gradients       # 标定槽 -> 增益/偏置合并梯度（编码前的值）

# 全量审计：各训练请求缺哪项贡献
print(op.audit_summary())
```

已准备的测试检查交换包内容、NumPy 对这些输入的解读，以及算子的前向、预算分配、训练伴随与重跑行为。
