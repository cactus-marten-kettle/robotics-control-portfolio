# 室内定位和电机控制实验笔记

Tsukimi · 机器人工程 · [日本語](README.md)

这里放了毕业设计用的 ZigBee 定位代码、几段可以直接回放的记录，还有一个用 Python 写的永磁同步电机电流环仿真。下面的例子都不需要接开发板。

## P5 明明离 B 最近，为什么算到了中间？

![左图是三路实测值的定位结果，右图只把 B 的信号减弱了 12 dB](figures/positions.png)

三角形是锚点，叉号是实际放标签的位置，同色圆点是算出来的位置。圆越大，落在这个格子里的次数越多。左下角的 P5 用红色标出。44 行记录里有 28 行收齐三路信号，画的就是这 28 行。

我把每个候选位置的三路 RSSI 残差都减去它们的均值。这样三路一起减弱 20 dB，算出来的位置也不会变。只把 B 减弱 12 dB，红点就移到了右上角，P5 的误差中位数从 1.14 m 增至 2.56 m。

左图没有加任何衰减，P5 已经偏了 1 米多。下一次测量可以沿着 B 到中心的连线多采几个点，检查近距离下实测 RSSI 和路径损耗模型差多少。现在这五个点还不足以确定原因。

[原始读数](zigbee/measurements.csv) · [网格搜索](zigbee/grid.py) · [EKF 和其他解算器](zigbee/locate.py) · [实验条件](zigbee/README.md)

## 自己改两个参数试试

在仓库根目录运行，使用 Python 3.12。建议先新建并激活虚拟环境。

```bash
python -m pip install -r requirements.txt
python zigbee/grid.py --point 5
python zigbee/grid.py --point 5 --offset 0 -12 0
```

三个数字分别加到 A、B、C 的读数上，单位是 dB。看输出里的 free 一行。把参数换成 `--offset -20 -20 -20`，可以检查三路一起变弱的情况。去掉 `--point 5` 可以看所有点的总体中位数。

[电机仿真](pmsm/README.md)里，每个采样周期要从七个电压矢量里挑一个。控制器选好的指令下一拍才生效。把这段延迟考虑进去后，可以调节切换惩罚，看看跟踪误差和开关次数怎么变。

```bash
python pmsm/run.py --holdout
python pmsm/run.py --holdout --penalty 0.0005
```

同样的12组条件下，把惩罚从 0.0001 增加到 0.0005，三相桥臂变化次数的中位数从每秒 79,825 次降到 55,825 次，电流向量误差的中位数从 19.53 mA 增至 30.16 mA。第二组是看过留出结果后做的补充试验。

![未补偿与默认惩罚的对照](figures/motor.png)

## 另外三个小项目

- [机器人巡回流程](robot/README.md)只用 Python 标准库。运行 `python robot/run.py --route 13 --delay-ms 5000`，再把 5000 改成 5001，观察在哪一步超时。这里是赛后重建的流程，不含比赛固件。
- [直流电机 PID](servo/README.md)保留了课程实验的 16 行整定表和作图程序，没有附 LabVIEW 工程。
- [电机温度预测](thermal/README.md)有从报告附录找回的训练脚本。原报告用随机划分，原始训练数据没找回。合成数据只用于检查程序能否跑通。

上面的带参数示例不会改动原结果。运行 `python verify.py` 可以检查已有数据，`python verify.py --rebuild` 会重新仿真、回放和绘图，覆盖生成的表格与图片。

后续仿真与测试代码、制图和文档整理用到了生成式 AI。
