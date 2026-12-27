# AI4PS · 第39版 P0 统计复算包

先读 evidence.md 与 plan.md。解压到可写空目录，用安装了 NumPy 和 SciPy 的 Python 运行 `python replay.py`。原环境 Python 3.9.2、NumPy 2.0.2、SciPy 1.13.1。不要使用 -O。脚本核对输入校验值，重算表格并与 expected 下的冻结值逐字段比对。

1. stats.py 从无经纬坐标的候选匹配图、分档状态和目录分组重建全部最大匹配界、统计区间与构成，输出 levels、quality、effects、shares、intervals70、point_blocks 和 stats.json。
2. evidence.py 从第217轮按训练抽样和地理带汇总的命中数复算14项区间。对第39版已重放的数表 v39.csv 复核60项主比较点值、控制路径与原始分档端点，输出 chain.csv。
3. verify.py 复查控制量、分解恒等式、区间方向和条件反例，输出 movement.csv。verify246.log 记录此前第39版复算包的完整运行，v39.csv 是该次重放的冻结快照。

复算从冻结匹配图和分带统计开始。服务器上的二值掩码、逐候选坐标、拟合后的连续直径、训练数据和模型不在包内。远端掩码拟合与独立核验的脚本散列、运行和校验信息见 remote-check.json。该包不能从像素重新拟合或重做第39版的训练。只用于项目内部核验。
