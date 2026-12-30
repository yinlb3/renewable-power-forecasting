# Perez et al. 2018（FiLM）：特征仿射调制公式与零门控梯度性质

- **文献**：Perez E., Strub F., de Vries H., et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018（arXiv `1709.07871`）。
- **阅读层级**：官方 ar5iv HTML 前 100 KB 缓存（覆盖 **Sec.1–4.3 开头**，含式(1)–(2) 方法公式；Sec.4.3 的 Table 2/3 消融正文在 100 KB 截断处之后，未读取）+ 官方仓库元数据。
- **本地唯一资产**：
  - 源 HTML：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\src_film.html`。
  - 清洗文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\film.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\film.zh_llm.txt`。
- **官方代码**：`https://github.com/ethanjperez/film`（GitHub API 标 `NOASSERTION` 许可证；仓库主要为 Torch/Lua CLEVR 老框架代码与图像，本次未克隆落盘，公式以论文 HTML 缓存核对）。PDF 手工下载地址：`https://arxiv.org/pdf/1709.07871`。

## 1. FiLM 原始定义（Sec.2.1, 式(1)–(2)）

- 生成器函数 $f$ 和 $h$（可合并为一个共享参数的单一网络输出 `(γ, β)` 向量）根据条件输入 $x_i$ 预测逐特征调制参数：$\gamma_{i,c}=f_c(x_i),\ \beta_{i,c}=h_c(x_i)$。
- 对中间激活 $F$ 的调制是**仿射变换**：
  $$\mathrm{FiLM}(F_{i,c}\mid\gamma_{i,c},\beta_{i,c}) = \gamma_{i,c} F_{i,c} + \beta_{i,c}.$$
- 作用粒度：每个特征图/特征维度独立调制（缩放、翻转、关闭、配合 ReLU 阈值化），参数量少且计算开销不随输入分辨率增长。
- 论文 Sec.4.3 开头（已读部分）强调：在验证集消融时，**未经额外超参搜索**的多数架构消融与模型深度设置仍优于此前方法——原文把 FiLM 本身定位为对超参较稳健的结构。

## 2. 数学补充：恒等初始化与“额外零门控标量”的区别（通用推导）

- 若希望训练起点等价于未调制网络，标准恒等仿射初始化取 $\gamma \approx 0,\ \beta \approx 0$（或把公式写为 $(1+\gamma)F+\beta$ 并将 $\gamma,\beta$ 的线性层权重/偏置零初始化）：
  - 前向输出 $h = (1+\gamma)h_{num} + \beta = h_{num}$；
  - 但梯度为 $\partial h / \partial \gamma = h_{num}$、$\partial h / \partial \beta = 1$，**对生成器权重与条件输入的梯度不为 0**，条件支路从第一步即可学习。
- 若改成额外乘一个零初始化标量门 $g$：$h = (1 + g\cdot f_s)h_{num} + g\cdot f_b$：
  - 在 $g=0$ 时，$\partial h / \partial f_s = g\cdot h_{num} = 0$、$\partial h / \partial f_b = g = 0$；
  - 因此**第 1 步梯度只流向门 $g$，完全不能流进 $(f_s,f_b)$ 所在的调制网络及上游条件编码器**；此后若 $g$ 仍很小，条件编码器梯度会持续被乘上 $|g|$ 而缩小。
- 这是纯代数性质：直接乘零门能保护初始前向输出，但代价是**推迟并衰减条件编码器的梯度进入**；concat 拼接无此门控因子，因此短 epoch 训练下 concat 更容易发挥条件信息。

## 3. 引用边界

- 若论文引用 FiLM 原文，公式写 `γF+β`；说明自己加了零门控保护时，把它作为**自有结构改动**描述，不要写成 FiLM 原文定义。
- Table 2/3 具体消融数字未在本次 HTML 缓存内，引用具体消融百分比前需下载 PDF 补核。

作者：yinlb；整理日期：2026-12-30