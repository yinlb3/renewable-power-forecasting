# Rahimi & Recht 2007（Random Features）：随机特征强基线的理论来源（摘要级）

- **文献**：Rahimi A., Recht B. *Random Features for Large-Scale Kernel Machines.* NeurIPS (NIPS) 2007, pp. 1177–1184。
- **阅读层级**：**仅官方 NeurIPS 摘要页全文已读**（摘要原文已完整缓存）；本地尚未取得论文 PDF（本机直连外网 PDF 超时，平台 `web_fetch` 不支持二进制 PDF），**本笔记不做全文页码级声明**。
- **本地唯一资产**：
  - 官方摘要页 HTML：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\src_rahimi2007.html`。
  - 摘要清洗文本：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\rahimi2007.txt`。
  - 无证据切片文件（摘要极短，无需生成 digest 切片）。
- **官方页面与 PDF 手工下载地址**：摘要页 `https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html`；PDF `https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf`。

## 1. 官方摘要核实要点

- 目标：为加速核机器训练，把输入映射到**随机低维特征空间**，再应用快速线性方法（随机特征 + 线性读出）。
- 核心设计准则：变换后特征空间的内积近似等于用户指定的**平移不变核（shift-invariant kernel）**在原始空间的内积；论文探讨两类随机特征构造。

## 2. 理论意义与对本研究的准确引用方式

- 经典意义在于：固定随机非线性映射 + 可训练（线性或简单）读出器，在核近似意义上有理论保证，因此在**样本量有限或分布简单**的任务中成为很强的轻量基线。
- **引用时的严格区分**：Rahimi & Recht 的随机特征是由输入 $x$ 经随机投影/随机非线性变换得到；若我们的随机对照只是“给每个提示哈希分配固定随机向量再过线性层”，二者形式不同——引用本文献只能作为“随机特征/随机编码加简单读出是经典强基线”的宏观理论背景，不能写成“复现了 Rahimi & Recht 的核近似实验”。

## 3. 待办

- 用户浏览器下载上述 NeurIPS PDF 后，放入唯一共享 PDF 目录，再补充正文的核函数类型、随机映射公式与近似误差界页码。

作者：yinlb；整理日期：2026-12-30