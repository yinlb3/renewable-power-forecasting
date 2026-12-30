# Su et al. 2021（BERT-whitening）：句向量各向异性的白化校正与实现边界

- **文献**：Su J., Cao J., Liu W., Ou Y. *Whitening Sentence Representations for Better Semantics and Faster Retrieval.* arXiv:2103.15316（2021）。
- **阅读层级**：官方 ar5iv HTML 全文前 100 KB（已清洗缓存）+ 官方 GitHub 源码快照核对。**覆盖 Sec.1–3.4 全部方法与公式、Algorithm 1、Sec.4 开头及 Table 1 前半**；Table 1 后半及后续消融节未在本次 HTML 截取内（不冒充已读后半）。
- **本地唯一资产**：
  - 源 HTML：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\src_bert_whitening.html`。
  - 清洗文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\bert_whitening.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\bert_whitening.zh_llm.txt`。
  - 官方代码本地单份克隆：`D:\Project\renewable-power-forecasting-main\cache\ref_code\bert_whitening`（commit `2bfea5a4a454a7c4625f3e2d1375109dce5363d5`，关键文件 `demo.py`、`eng/utils.py`、`chn/utils.py`）。
  - 许可证：**官方仓库未声明 LICENSE 文件**（GitHub API 与本地目录均无 `LICENSE`）——仅限本地学习算法思想，**不得把源码文件复制进我们的 MIT 仓库**；公式自己实现不受代码版权复制约束。README 另给第三方 PyTorch 移植地址 `autoliuweijie/BERT-whitening-pytorch`（MIT），本机亦在 `cache/ref_code/bert_whitening_pt` 存有稀疏代码副本（commit `b5cfbd606bd19fc3b3adf9e074dc0bfd830ef597`）。

## 1. 核心假设（Sec.3.1, 式(1)）

- 作者直接引用 Li et al. (2020) 的判断：BERT 句向量里**已包含足够语义，只是未被正确使用**；若按普通欧氏坐标算余弦相似度效果差，问题可能出在向量坐标基各向异性（anisotropic）而非标准正交基。
- 这直接支持“**原始句向量高度相似/挤在窄锥里，不代表其内部没有可区分的差异信息**”。

## 2. 白化与降维公式（Sec.3.2–3.3, 式(2)–(9), Algorithm 1）

- 变换：$\tilde{x}_i = (x_i - \mu) W$，其中 $\mu = \frac{1}{N}\sum_i x_i$，协方差 $\Sigma = \frac{1}{N}\sum_i (x_i-\mu)^T(x_i-\mu)$（论文行向量记法，实现时用样本均值和协方差矩阵对应维度即可）。
- 对 $\Sigma$ 做特征/SVD 分解 $\Sigma = U \Lambda U^T$，白化矩阵 $W = U \Lambda^{-1/2}$，满足 $W^T \Sigma W = I$。
- **Whitening-k（Algorithm 1）**：取 $W$ 的前 $k$ 列，即 $W_k = (U \Lambda^{-1/2})[:, :k]$，再令 $\tilde{x}_i = (x_i-\mu)W_k$；作者证明这等价于 PCA 主成分降维。
- 工程细节（式(10)–(11)）：作者给出增量均值与协方差递推公式，内存占用只需存 $\mu$ 与 $\Sigma$，复杂度 $O(N)$ 扫描。

## 3. 官方代码关键实现与“演示写法陷阱”（`demo.py` 核对）

- `compute_kernel_bias(vecs)`：`mu = vecs.mean(axis=0, keepdims=True)`，`cov = np.cov(vecs.T)`，对协方差做 `np.linalg.svd`，`W = u @ np.diag(1/np.sqrt(s))`，返回 `W[:, :256], -mu`（默认保留 256 维）。
- `transform_and_normalize(vecs, kernel, bias)`：计算 `(vecs + bias).dot(kernel)` 后按行做 **L2 归一化**。
- **必须修正的防泄漏点**：官方 `demo.py` 在示例中把 `train` 与 `test` 向量拼进 `all_vecs` 后一起传入 `compute_kernel_bias([v for vecs in all_vecs for v in vecs])`（同时还包含其余测试集 `datasets` 全部向量）！在我们监督预测任务中照搬会把测试提示分布泄入变换矩阵。**正确做法：只用训练集提示向量拟合 `mu` 和 `kernel`，把固定 `(kernel, bias)` 应用到 val/test；特征值 `s` 加小正下限（如 `1e-6` 或 `1e-4 * max(s)`）防止近零方差维度除零放大噪声。**

## 4. 已读范围内实验证据（Sec.4 与 Table 1 前半）

- 原始无监督均值池化 BERT 句向量在 STS-B 上的报告值仅 **46.35**（平均），CLS 向量更只有 **16.50**（Table 1 上半已核），远低于平均 GloVe 的 **58.02**——直观证明未经处理的 BERT 句向量直接做余弦检索很差，但白化/后处理正是为修复这一几何问题而设计。
- 具体的 Whitening-256 / BERT-flow 对比行位于本次 HTML 截断边界后，未在本次缓存中读取，故不在本笔记写具体白化后 Spearman 数字。

## 5. 待补 PDF 与手工下载

- 待用户浏览器下载开放 PDF 后放唯一目录核对后半消融：`https://arxiv.org/pdf/2103.15316`（下载地址也已记入中文下载清单）。

作者：yinlb；整理日期：2026-12-30