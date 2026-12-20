> ⬅️ 上一章：[第 07 章：承上启下的算力咽喉 —— 粗排架构演进（双塔到 COLD）与知识蒸馏](./第07章-粗排架构演进COLD与知识蒸馏.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md)

# 第 08 章：精排第一维 —— 特征交叉演进（LR、FM、Wide&Deep、DeepFM 与 DCNv2）

经过多路召回（亿级 → 数千）与粗排初筛（数千 → 两三百），推荐漏斗进入了算力最密集、特征视野最开阔的核心战场——**精排（Fine-Ranking）**。此时候选规模已降至数百个，系统终于能为每个候选拉取全量用户画像、物品细粒度属性、场景上下文与实时统计特征，做毫厘必争的概率预估。

现代工业级精排模型由三大支柱撑起：
1. **高阶特征交叉（本章）**：让静态画像与统计特征自动碰撞出非线性组合规律；
2. **用户行为序列建模（第 09 章）**：从历史交互长河中动态唤醒与当前候选最契合的瞬时兴趣；
3. **多目标与多场景联合建模（第 10 章）**：在同一套网络里协同预估点击、时长、互动与转化。

围绕最底层的**特征交叉**，工业界十五年间沿着痛点驱动走出了清晰的演进主线：

```mermaid
flowchart LR
    G1["第一代：LR + 人工交叉<br/>痛点：维度爆炸且零共现无泛化"] --> G2["第二代：FM 自动二阶交叉<br/>突破：隐向量内积 + O(kn) 化简<br/>痛点：止步二阶"]
    G2 --> G3["第三代：Wide & Deep → DeepFM<br/>突破：记忆与泛化联合 + 共享 Embedding<br/>痛点：MLP 拟合乘法低效"]
    G3 --> G4["第四代：DCN v1 → DCN v2<br/>突破：显式高阶交叉 + 低秩 MoE 矩阵<br/>当前工业精排绝对主力"]
    G4 --> G5["拓展方向：向量级交叉<br/>代表：xDeepFM (CIN) / AutoInt"]
```

---

## 8.1 为什么精排的灵魂是特征交叉？从 LR + 人工交叉说起

单独看某一个单维特征，往往只能描绘模糊的群体均值；真正引爆点击与转化的，几乎总是多维特征同时命中时的**组合效应**。比如单看“性别 = 男”或“商品 = 口红”，点击率都很平庸，但把 `情人节前两天 × 年轻男性 × 大牌口红礼盒` 交叉在一起，转化率会瞬间飙升十倍；同理，`周五深夜 × 刚发薪的程序员 × 静音机械键盘` 也是典型的三阶强组合。

在深度学习接管精排之前，工业界普遍采用**逻辑回归（LR）**：将类别特征独热编码（One-Hot）、数值特征分桶离散化，拼成超高维稀疏向量 $\mathbf{x} \in \mathbb{R}^n$ 后做线性加权过 Sigmoid：

$$
\hat{y}_{\text{LR}}(\mathbf{x}) = \sigma\left( w_0 + \sum_{i=1}^{n} w_i x_i \right)
$$

纯线性模型假设各特征贡献彼此独立可加，连最基础的条件翻转（异或困境）都无法表达。以“时段 × 饮品”为例：早 8 点推咖啡点击高、推助眠茶点击低；深夜 23 点推助眠茶点击高、推咖啡点击低。若用线性分 $z = w _ 0 + w _ {\text{早}}x _ {\text{早}} + w _ {\text{深}}x _ {\text{深}} + w _ {\text{咖}}x _ {\text{咖}} + w _ {\text{茶}}x _ {\text{茶}}$ 拟合，“早 + 咖 高于 早 + 茶”要求 $w _ {\text{咖}} \gt w _ {\text{茶}}$ ，而“深 + 茶 高于 深 + 咖”又要求 $w _ {\text{茶}} \gt w _ {\text{咖}}$ ，两式直接矛盾，准确率永远锁死在 50%，唯有引入乘积项 $x _ {\text{早}} \cdot x _ {\text{咖}}$ 才能破局。

早期工程师靠**人工挑选特征域做笛卡尔积**喂给 `LR`，但很快撞上两堵南墙：
1. **组合维度爆炸**：50 个基数 $10^4$ 的特征域若穷举二阶交叉，特征数飙升至 $\binom{50}{2} \times 10^8 \approx 1.2 \times 10^{11}$ （千亿维），三阶更突破京级，人力和内存双双崩溃；
2. **二阶多项式的零共现盲区**：即便让机器自动学习完整的二阶多项式 $\hat{y} = \sigma\big(w _ 0 + \sum _ i w _ i x _ i + \sum _ {i \lt j} w _ {ij} x _ i x _ j\big)$ ，对交叉权重 $w _ {ij}$ 求交叉熵偏导立刻露出破绽：

$$
\frac{\partial \mathcal{L}}{\partial w_{ij}} = (\hat{y} - y) \cdot x_i x_j
$$

   只要特征 $i$ （如 `年轻后端程序员`）和特征 $j$ （如 `新款静音机械键盘`）在历史日志里**从未在同一条样本中共现过**， $x _ i x _ j$ 就恒等于 0，梯度恒为 0， $w _ {ij}$ 永远死锁在初始值 0 上，对未见组合毫无泛化能力。

为了减轻手工拼特征的负担，2014 年 Facebook 曾提出经典的 **`GBDT + LR`** 两阶段范式：先在数十维连续统计特征上训练梯度提升决策树（`GBDT`），利用树从根节点到叶节点的分裂路径自动寻找如“近 7 天点击率大于 0.08 且历史转化数大于 3”的多阶非线性组合，再将样本命中的叶子节点编号转为独热向量喂给 `LR`。这一方案在稠密连续特征上大放异彩，但一旦面对搜广推最核心的**亿级高维稀疏 ID 特征**（用户 ID、商品 ID、搜索词 ID）便立刻束手无策——决策树在高维稀疏空间分裂极易过拟合且树深有限，两阶段异构拼接更无法端到端联合回传梯度。真正要在亿级稀疏空间攻克特征交叉，必须转向低维隐向量（`Embedding`）分解范式。

---

## 8.2 FM（因子分解机）：隐向量解耦与 `O(kn)` 线性化简完整推导

为了同时斩断“ $\mathcal{O}(n^2)$ 参数爆炸”与“零共现无法学习”两大死结，Steffen Rendle 在 2010 年提出了经典的 **因子分解机（FM）**。

### 8.2.1 核心直觉：用隐向量内积替代孤立的交叉权重

二阶多项式之所以学不动未共现特征对，是因为把每个交叉权重 $w _ {ij}$ 当成了彼此绝缘的孤岛。`FM` 借鉴矩阵分解思想，取消独立的 $w _ {ij}$ 权重表，改为**给每个特征** $i$ **分配一个** $k$ **维稠密隐向量** $\mathbf{v} _ i \in \mathbb{R}^k$ （即现代语境下的 `Embedding`， $k \ll n$ ），令二阶交叉权重等于两者隐向量的内积 $\hat{w} _ {ij} = \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle$ ：

$$
y_{\text{FM}}(\mathbf{x}) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j
$$

对照图 8-1 的原论文结构图与图 8-2 左侧原理图可以清晰读懂 `FM` 的数据流向：底部输入层将超高维稀疏向量按物理属性划分为多个特征域（Field 1 至 Field $n$ ，如每个域仅一个非零位 `1`）；每个激活的稀疏特征一方面沿黑色实线直连右侧 `+` 节点完成一阶线性记忆，另一方面沿红色竖线从参数表中查出对应的稠密向量（Dense Embeddings），在中间交互层两两送入内积节点 `×` 捕捉跨特征域的二阶组合规律，最终汇总过输出单元预测。

<p align="center"><img src="../assets/papers/fm_model.png" alt="FM 网络结构图" width="78%"/></p>
<p align="center"><sub>图 8-1：FM 模型结构图 —— 稀疏特征查表映射为稠密 Embedding，同时驱动一阶线性加权（+）与二阶成对内积交互（×）</sub></p>

<p align="center"><img src="../assets/stage2/ch08-fm-deepfm-arch.svg" alt="FM泛化原理与DeepFM统一架构" width="92%"/></p>
<p align="center"><sub>图 8-2：左：多项式零共现死结 vs FM 隐向量内积泛化；右：DeepFM 共享底层 Embedding 的统一架构</sub></p>

这一低秩分解替换带来双重质变：
1. **参数量从平方骤降至线性**：只需维护一张 $n \times k$ 的隐向量表 $\mathbf{V}$ ，参数量从 $\mathcal{O}(n^2)$ 直降至 $\mathcal{O}(kn)$ （当 $n = 10^6, k = 16$ 时，存储从 2 TB 暴降至 64 MB）；
2. **参数共享打破零共现死结**：所有含特征 $i$ 的交叉项共同训练同一个 $\mathbf{v} _ i$ 。哪怕 `程序员` 和 `机械键盘` 从未直接共现，只要前者常与 `深夜技术博客` 共现、后者常与 `数码测评/深夜` 共现，梯度就会把 $\mathbf{v} _ {\text{程序员}}$ 与 $\mathbf{v} _ {\text{机械键盘}}$ 牵引到相近的隐空间方向，线上首次相遇时内积天然大于零，实现跨样本语义泛化。

### 8.2.2 一步不跳完整推导：将 `O(kn²)` 双重求和化简为 `O(kn)`

按定义直接计算 `FM` 二阶项需两层特征循环，复杂度高达 $\mathcal{O}(kn^2)$ 。下面是笔面试最高频的白板手推题——用五步恒等变换将其无损降至 $\mathcal{O}(kn)$ ：

**第 1 步（利用对称性：严格上三角 = 全矩阵减主对角线的一半）**
因 $\langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j$ 关于 $i, j$ 对称，上三角之和等于下三角之和：

$$
\sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \left( \sum_{i=1}^{n} \sum_{j=1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j - \sum_{i=1}^{n} \langle \mathbf{v}_i, \mathbf{v}_i \rangle x_i^2 \right)
$$

**第 2 步（将内积按隐空间维度** $f = 1, \dots, k$ **展开）**

$$
= \frac{1}{2} \left( \sum_{i=1}^{n} \sum_{j=1}^{n} \sum_{f=1}^{k} v_{i,f} v_{j,f} x_i x_j - \sum_{i=1}^{n} \sum_{f=1}^{k} v_{i,f}^2 x_i^2 \right)
$$

**第 3 步（交换有限求和次序，将** $\sum _ {f=1}^{k}$ **提至最外层）**

$$
= \frac{1}{2} \sum_{f=1}^{k} \left[ \left( \sum_{i=1}^{n} \sum_{j=1}^{n} (v_{i,f} x_i)(v_{j,f} x_j) \right) - \sum_{i=1}^{n} v_{i,f}^2 x_i^2 \right]
$$

**第 4 步（解耦独立双求和，化为单求和的平方——整套推导的灵魂）**
对内层 $j$ 求和时， $(v _ {i,f} x _ i)$ 与 $j$ 无关可直接提出；随后括号 $\left(\sum _ {j=1}^{n} v _ {j,f} x _ j\right)$ 又与 $i$ 无关再次提出：

```math
\begin{aligned}
\sum_{i=1}^{n} \sum_{j=1}^{n} (v_{i,f} x_i)(v_{j,f} x_j) &= \sum_{i=1}^{n} (v_{i,f} x_i) \left( \sum_{j=1}^{n} v_{j,f} x_j \right) \\
&= \left( \sum_{i=1}^{n} v_{i,f} x_i \right) \left( \sum_{j=1}^{n} v_{j,f} x_j \right) = \left( \sum_{i=1}^{n} v_{i,f} x_i \right)^2
\end{aligned}
```

**第 5 步（回代合并，口诀：“二分之一倍的【和的平方】减去【平方的和】”）**

$$
\sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left[ \left( \sum_{i=1}^{n} v_{i,f} x_i \right)^2 - \sum_{i=1}^{n} v_{i,f}^2 x_i^2 \right]
$$

嵌套双循环彻底消失！对单样本实际命中的 $m$ 个非零特征（常仅 30～80 个），查表求和仅需 $\mathcal{O}(km)$ ，在线推理仅几微秒。

### 8.2.3 梯度解析、全零初始化死锁陷阱与 FFM 的局限

对任意参数分量 $v _ {i,f}$ 求偏导可得：

$$
\frac{\partial y_{\text{FM}}(\mathbf{x})}{\partial v_{i,f}} = x_i \left( \sum_{j=1}^{n} v_{j,f} x_j \right) - v_{i,f} x_i^2 = x_i \sum_{j \neq i} v_{j,f} x_j
$$

公共和 $S _ f = \sum _ j v _ {j,f} x _ j$ 前向已缓存，故单参数反向更新仅需 $\mathcal{O}(1)$ 。同时，该梯度式揭示了一个高频面试陷阱：**为什么逻辑回归权重** $\mathbf{w}$ **可全初始化为 `0`，而 `FM` 隐向量矩阵** $\mathbf{V}$ **绝不能全初始化为 `0`（甚至不能初始化为同一非零常数）？**
- 在一阶线性项中，偏导 $\frac{\partial y}{\partial w _ i} = x _ i$ 仅取决于输入特征自身，哪怕初始 $w _ i = 0$ ，只要样本特征非零，第一步就能获得非零梯度正常迈步；
- 但在 `FM` 二阶项中， $v _ {i,f}$ 的梯度 $x _ i \sum _ {j \neq i} v _ {j,f} x _ j$ **完全正比于所有共现伙伴隐向量** $v _ {j,f}$ **的加权和**！若将矩阵 $\mathbf{V}$ 全置为 `0`，第一步对任意特征与维度都有梯度恒等于 `0`，所有隐向量将永久死锁在原点（鞍点死锁），二阶交叉模块彻底瘫痪！
- 退一步，若将 $\mathbf{V}$ 全部初始化为同一个非零常数 $c$ （例如全填 `0.1`），则同一特征 $i$ 在全部 $k$ 个隐空间维度 $f = 1, \dots, k$ 上的初始值与每步梯度完全对称相等，更新多少轮都有 $v _ {i,1} \equiv v _ {i,2} \equiv \dots \equiv v _ {i,k}$ ，原本 $k$ 维的正交语义空间直接坍缩在一条一维对角直线上！因此工程实现中必须采用**零均值、小标准差（如** $\sigma = 0.01$ **）的独立随机高斯分布**初始化 $\mathbf{V}$ ，从第一步就打破维度与特征间的对称性。

> [!NOTE]
> **🧮 举例手算：3 个非零特征亲手验证原始两两内积与 `O(kn)` 化简公式完全等价**
>
> 设 $k = 2$ ，某样本命中 3 个非零特征：
> - 特征 1（程序员）： $x _ 1 = 1.0, \quad \mathbf{v} _ 1 = [0.8, 0.4]^\top$
> - 特征 2（周五深夜）： $x _ 2 = 1.0, \quad \mathbf{v} _ 2 = [0.6, 0.5]^\top$
> - 特征 3（近 1 小时数码浏览分）： $x _ 3 = 2.0, \quad \mathbf{v} _ 3 = [0.5, -0.2]^\top$
>
> **方法一（按原始定义枚举 3 对内积）**：
> - 对 $(1, 2)$ ： $(0.8 \times 0.6 + 0.4 \times 0.5) \times 1.0 \times 1.0 = \mathbf{0.68}$
> - 对 $(1, 3)$ ： $(0.8 \times 0.5 + 0.4 \times (-0.2)) \times 1.0 \times 2.0 = \mathbf{0.64}$
> - 对 $(2, 3)$ ： $(0.6 \times 0.5 + 0.5 \times (-0.2)) \times 1.0 \times 2.0 = \mathbf{0.40}$
> - 三对累加： $0.68 + 0.64 + 0.40 = \mathbf{1.72}$ 。
>
> **方法二（按 `O(kn)` 公式：先算** $\mathbf{u} _ i = x _ i \mathbf{v} _ i$ **，再算和的平方减平方的和）**：
> 得 $\mathbf{u} _ 1 = [0.8, 0.4]^\top$ ， $\mathbf{u} _ 2 = [0.6, 0.5]^\top$ ， $\mathbf{u} _ 3 = [1.0, -0.4]^\top$ 。
> - 第 $f = 1$ 维： $(0.8 + 0.6 + 1.0)^2 - (0.8^2 + 0.6^2 + 1.0^2) = 5.76 - 2.00 = \mathbf{3.76}$
> - 第 $f = 2$ 维： $(0.4 + 0.5 - 0.4)^2 - (0.4^2 + 0.5^2 + (-0.4)^2) = 0.25 - 0.57 = \mathbf{-0.32}$
> - 汇总乘 $\frac{1}{2}$ ：
>
> $\displaystyle y _ {\text{FM-2nd}} = \frac{1}{2} \times (3.76 - 0.32) = \mathbf{1.72}$
>
> 结果分毫不差，但当非零特征有 100 个时，方法二只需 100 次向量加法而非 4950 次内积！

**顺带一提：为什么竞赛常客 `FFM` 极少进工业线上主干？**
`FFM` 给每个特征 $i$ 针对全部 $F$ 个特征域各配一套专属隐向量 $\mathbf{v} _ {i, F(j)}$ ：不仅内存暴涨 $F$ 倍，更因下标耦合了内层变量 $j$ 的所属域而破坏了第 4 步提取公因式的条件，复杂度退回 $\mathcal{O}(km^2)$ 。而 `FM` 本身也止步二阶——要迈向高阶组合，推荐系统跨入了深度学习时代。

---

## 8.3 记忆与泛化的合流：Wide & Deep 与 DeepFM

早期团队尝试直接用纯 `MLP` 替换老版 `LR + 人工交叉`，却发现线上点击率反而下跌。2016 年 Google 在 **Wide & Deep** 论文中点破了背后的核心哲学：**推荐系统必须同时兼顾记忆能力与泛化能力**。

- **记忆能力（Memorization）**：死死记住历史日志中的高频精确共现特例；
- **泛化能力（Generalization）**：靠低维稠密 `Embedding` 的语义平滑传递，跨越表面 ID 差异对未见组合做合理外推。

> [!NOTE]
> **📌 直观实例：只有泛化没有记忆为何会闹出“买苹果手机推华为手机壳”的线上笑话？**
>
> 在纯 `Deep` 模型中，海量商品 ID 被压缩进平滑的低维稠密向量空间。“iPhone 16 Pro 手机壳”与“华为 Mate 70 手机壳”同属旗舰机配件、受众高度重叠，两者的 `Embedding` 在隐空间挨得极近。当刚买了 `iPhone 16 Pro` 的用户刷新推荐时，纯靠低维向量平滑交互的 `Deep` 网络只看得到“刚买高端新机 → 匹配高热度手机壳”的粗粒度共性，看不见物理开孔尺寸互斥的硬边界，极易把近期更热的华为手机壳推上榜首，酿成**过度泛化**事故。
>
> 引入 `Wide` 侧与 `Deep` 侧联合训练后，双路形成了精妙的**残差互补分工**：`Deep` 侧提供“买新机推配件”的宽泛泛化底盘；`Wide` 侧仅凭稀疏交叉项 `已购=iPhone 16 Pro × 候选=iPhone 16 Pro 专用壳` 的强正权重与错配项的负向残差纠偏，用极小代价守住了精确匹配底线。

### 8.3.1 Google Wide & Deep：联合训练与双优化器内幕

Google 将负责记忆的线性模型（Wide 侧）与负责泛化的深度网络（Deep 侧）并联，对最终 Logit 相加后做**联合训练（Joint Training）**（见图 8-3）：

$$
\hat{y}_{\text{WD}}(\mathbf{x}) = \sigma\left( \mathbf{w}_{\text{wide}}^\top \big[\mathbf{x}, \boldsymbol{\phi}(\mathbf{x})\big] + \mathbf{w}_{\text{deep}}^\top \mathbf{a}^{(L)} + b \right)
$$

其中 $\boldsymbol{\phi}(\mathbf{x})$ 是 Wide 侧人工构造的笛卡尔积交叉特征， $\mathbf{a}^{(L)}$ 是 Deep 侧底层 `Embedding` 拼接后经多层 `ReLU` 全连接输出的高层表征。

<p align="center"><img src="../assets/papers/wide_and_deep.png" alt="Google Wide & Deep 架构对照图" width="88%"/></p>
<p align="center"><sub>图 8-3：Google Wide & Deep 架构对照（纯 Wide 记忆 vs 纯 Deep 泛化 vs 联合训练残差互补）</sub></p>

这里藏着两个大厂面试**极高频追问**的底层细节：
1. **联合训练 vs 离线集成（Ensemble）**：独立集成时两模型互不知情，`DNN` 为背住特例必须做得极宽；联合训练共享损失同步回传，Wide 侧用几个稀疏权重吃掉特例残差，解放 Deep 侧用紧凑网络专心学泛化。
2. **为什么 Wide 侧用带** $L _ 1$ **的 `FTRL`，Deep 侧用 `AdaGrad / Adam`？**
   Wide 侧笛卡尔积词表动辄几十亿维，九成以上是偶发噪声。`FTRL` 的精确 $L _ 1$ 截断能把低频噪声权重置为**数学上的精确 `0.0`**，上线导出字典时直接丢弃，省下 85% 以上内存；若给 Wide 侧误换 `Adam`，动量惯性会把亿级噪声涂抹成 `1.3e-6` 这类非零微小浮点数，直接打爆线上节点内存（OOM）！反之，Deep 侧稠密矩阵若误用 `FTRL` 则会导致神经元大片死亡。

### 8.3.2 华为 DeepFM：免人工交叉与全局共享底层 Embedding

`Wide & Deep` 的尾巴在于 Wide 侧仍靠手工拼 $\boldsymbol{\phi}(\mathbf{x})$ 且需双优化器。2017 年华为 **DeepFM** 直接用免人工的 `FM` 替换 Wide 侧，并**让左侧 `FM` 与右侧 `DNN` 彻底共享同一套底层 `Embedding` 表**（见图 8-2 右侧与图 8-4），单优化器端到端联训：

$$
\hat{y}_{\text{DeepFM}} = \sigma\big( y_{\text{FM}} + y_{\text{Deep}} \big)
$$

<p align="center"><img src="../assets/papers/deepfm_architecture.png" alt="华为 DeepFM 原论文架构图" width="80%"/></p>
<p align="center"><sub>图 8-4：华为 DeepFM 底层共享同一套稠密 Embedding，同时驱动左侧 FM 显式二阶交叉与右侧 DNN 隐式高阶交叉</sub></p>

共享 `Embedding` 带来三大红利：**免去两阶段预训练**、**百亿参数表存储与查表延迟减半**，以及**低阶与高阶梯度同源互哺**。但它也留下一个隐性束缚：**`FM` 算内积强制要求全部特征域的 `Embedding` 维度** $k$ **完全相等**——给 2 值的“性别”和亿级“商品 ID”强配相同维度，在超大规模工业模型中极易顾此失彼。

---

## 8.4 显式高阶交叉主力：从 DCN v1 到 DCN v2

既然万能近似定理说多层 `MLP` 能逼近任意函数，把三阶以上交叉全交给 `MLP` 不就行了，为什么工业界还要专门发明 `DCN` 这类显式高阶交叉网络？

### 8.4.1 打破万能近似迷思：纯 `ReLU` 网络拟合乘法为何低效？

Google 团队在受控实验中用标准 `ReLU` 网络拟合最简单的二元乘法 $f(u, v) = u \cdot v$ ，结果参数效率极低（见图 8-5）：因为 `ReLU` 网络本质是**加性超平面切割出的分段线性折线**，用直愣愣的折线去拼光滑弯曲的乘法马鞍面，哪怕在窄区间内也需消耗几十倍冗余神经元；且一旦线上特征值越出训练区间，折线只能沿边缘斜率线性延伸，外推误差瞬间失控。

<p align="center"><img src="../assets/plots/ch08_multiplicative_cross_vs_relu_error.png" alt="二阶乘法曲面与 ReLU 网络逼近残差热力图" width="88%"/></p>
<p align="center"><sub>图 8-5：真实乘法马鞍曲面（左）与浅层 ReLU 网络分段线性逼近的明显误差热力图（右），印证了显式乘法交叉算子的必要性</sub></p>

### 8.4.2 DCN v1 与致命的“秩-1 标量倍坍缩”（严格归纳证明）

2017 年 Google **DCN v1** 首先解除了等维束缚——各特征域按基数自由配维，首尾拼成总长 $d$ 的初始向量 $\mathbf{x} _ 0 \in \mathbb{R}^d$ 后堆叠 $L$ 层显式交叉层（见图 8-6）：

$$
\mathbf{x}_{l+1} = \mathbf{x}_0 \mathbf{x}_l^\top \mathbf{w}_l + \mathbf{b}_l + \mathbf{x}_l
$$

每层仅含两个列向量 $\mathbf{w} _ l, \mathbf{b} _ l \in \mathbb{R}^d$ ，堆叠 $L$ 层显式覆盖 $L+1$ 阶交叉，且按右结合先算内积标量 $(\mathbf{x} _ l^\top \mathbf{w} _ l) \in \mathbb{R}$ 再数乘 $\mathbf{x} _ 0$ ，单层复杂度仅 $\mathcal{O}(d)$ 。

<p align="center"><img src="../assets/papers/cross_network.png" alt="Google DCN v1 单层计算图" width="76%"/></p>
<p align="center"><sub>图 8-6：DCN v1 交叉层每层都与原始输入向量 x₀ 做显式乘性交互并保留残差连接</sub></p>

然而，正是标量内积 $(\mathbf{x} _ l^\top \mathbf{w} _ l)$ 埋下了 `DCN v1` 的致命硬伤。下面用**数学归纳法**（令静态偏置 $\mathbf{b} _ l = \mathbf{0}$ ）一步不跳证明：

- **归纳起点（** $l = 0$ **）**：

$$
\mathbf{x}_1 = \mathbf{x}_0 (\mathbf{x}_0^\top \mathbf{w}_0) + \mathbf{x}_0 = \underbrace{\big(1 + \mathbf{x}_0^\top \mathbf{w}_0\big)}_{\text{一维实标量 } \alpha_1(\mathbf{x}_0)} \cdot \mathbf{x}_0
$$

- **归纳假设**：设第 $l$ 层满足 $\mathbf{x} _ l = \alpha _ l(\mathbf{x} _ 0) \cdot \mathbf{x} _ 0$ ，其中 $\alpha _ l(\mathbf{x} _ 0) \in \mathbb{R}$ 是标量。
- **归纳递推（** $l \to l+1$ **）**：

```math
\begin{aligned}
\mathbf{x}_{l+1} &= \mathbf{x}_0 \big(\alpha_l(\mathbf{x}_0) \mathbf{x}_0\big)^\top \mathbf{w}_l + \alpha_l(\mathbf{x}_0) \mathbf{x}_0 \\
&= \underbrace{\alpha_l(\mathbf{x}_0)\big(1 + \mathbf{x}_0^\top \mathbf{w}_l\big)}_{\text{新标量 } \alpha_{l+1}(\mathbf{x}_0)} \cdot \mathbf{x}_0
\end{aligned}
```

**几何结论**：无论堆叠多少层，输出恒为 $\mathbf{x} _ L = \left[\prod _ {l=0}^{L-1}(1 + \mathbf{x} _ 0^\top \mathbf{w} _ l)\right] \mathbf{x} _ 0$ ！因外积矩阵 $\mathbf{M} _ l = \mathbf{x} _ 0 \mathbf{w} _ l^\top$ 的**秩** $\mathrm{Rank}(\mathbf{M} _ l) \le 1$ ，输出被死死囚禁在 $\mathbf{x} _ 0$ 张成的一维射线上，所有维度被迫同比例涨跌（即便加回偏置 $\mathbf{b} _ l$ ，动态交叉项仍全部锁死在 $\mathbf{x} _ 0$ 的标量倍上，末尾仅多出静态常数平移）。

### 8.4.3 工业精排主力霸主：DCN v2（满秩矩阵、低秩 MoE 与串并联拓扑）

2021 年 Google **DCN v2** 只做了一刀手术就彻底释放了自由度——把列向量 $\mathbf{w} _ l$ 升级为 $d \times d$ 的**权重矩阵** $\mathbf{W} _ l \in \mathbb{R}^{d \times d}$ ，外积改为**逐元素哈达玛积** $\odot$ （见图 8-7）：

$$
\mathbf{x}_{l+1} = \mathbf{x}_0 \odot \big( \mathbf{W}_l \mathbf{x}_l + \mathbf{b}_l \big) + \mathbf{x}_l
$$

<p align="center"><img src="../assets/stage2/ch08-dcnv2-lowrank-cross.svg" alt="DCN v1 方向坍缩与 DCN v2 低秩多专家架构对比" width="92%"/></p>
<p align="center"><sub>图 8-7：DCN v1 标量倍共线锁死 vs DCN v2 矩阵逐维调制与低秩 MoE 加速结构</sub></p>

此时 $\mathbf{W} _ l \mathbf{x} _ l + \mathbf{b} _ l \in \mathbb{R}^d$ 是完整的 $d$ 维调制向量，每一维都拥有专属的一整行独立交叉权重，输出得以在整个 $\mathbb{R}^d$ 空间自由旋转伸缩！

> [!NOTE]
> **🧮 举例手算：二维极简向量一眼看清 `DCN v1` 方向锁死 vs `DCN v2` 自由旋转**
>
> 设 $d = 2$ ，输入 $\mathbf{x} _ 0 = [1, 2]^\top$ ，令 $\mathbf{b} _ 0 = \mathbf{0}$ ，考察第 1 层输出 $\mathbf{x} _ 1$ ：
>
> - **在 `DCN v1` 下**：任取 $\mathbf{w} _ 0 = [3, -1]^\top$ ，内积标量 $\mathbf{x} _ 0^\top \mathbf{w} _ 0 = 1 \times 3 + 2 \times (-1) = 1$ ，于是：
>
> $\displaystyle \mathbf{x} _ 1 = (1 + 1) \times [1, 2]^\top = [\mathbf{2}, \mathbf{4}]^\top$
>
> 无论换成何种权重，第二维永远死死等于第一维的 2 倍（ $x _ {1,2} / x _ {1,1} \equiv 2$ ），绝无可能让第一维放大、第二维归零！
>
> - **在 `DCN v2` 下**：设矩阵 $\mathbf{W} _ 0$ 第一行为 $[2, -0.5]$ 、第二行为 $[-1, 0]$ ，先算出调制向量 $\mathbf{W} _ 0 \mathbf{x} _ 0 = [1, -1]^\top$ （第一维正向放大，第二维反向抵消），再做哈达玛积加残差：
>
> $\displaystyle \mathbf{x} _ 1 = [1, 2]^\top \odot [1, -1]^\top + [1, 2]^\top = [1, -2]^\top + [1, 2]^\top = [\mathbf{2}, \mathbf{0}]^\top$
>
> 输出从 $[1, 2]^\top$ 自由旋转到了 $[2, 0]^\top$ ，彻底挣脱共线枷锁！

#### 1. 把 `O(d²)` 算力压回工业红线：低秩分解 + 多专家混合（MoE）

工业精排拼接总维数 $d$ 常达 1024～2048，直接存满秩 $\mathbf{W} _ l$ 开销达 $\mathcal{O}(d^2)$ 。Google 观察到收敛后的 $\mathbf{W} _ l$ 奇异值谱天然**高度低秩**，遂将其拆为 $K$ 个并行低秩专家（如 $K = 4$ ，秩 $r = 32 \ll d$ ），由门控 $G _ k(\mathbf{x} _ l)$ 动态融合：

```math
\begin{aligned}
\mathbf{x}_{l+1} &= \mathbf{x}_0 \odot \left( \sum_{k=1}^{K} G_k(\mathbf{x}_l) \cdot \mathbf{E}_k(\mathbf{x}_l) + \mathbf{b}_l \right) + \mathbf{x}_l \\
\mathbf{E}_k(\mathbf{x}_l) &= \mathbf{U}_l^{(k)} g\left( \mathbf{V}_l^{(k)\top} \mathbf{x}_l \right), \qquad \mathbf{U}_l^{(k)}, \mathbf{V}_l^{(k)} \in \mathbb{R}^{d \times r}
\end{aligned}
```

**推理加速铁律：括号必须右结合！** 务必先算 $\mathbf{V} _ l^{(k)\top} \mathbf{x} _ l$ 压成 $r$ 维短向量，再左乘 $\mathbf{U} _ l^{(k)}$ 升回 $d$ 维——复杂度从 $\mathcal{O}(d^2)$ 骤降至 $\mathcal{O}(2Kdr)$ （在 $d=1024, K=4, r=32$ 下直省 **75% 参数与算力**，离线 `AUC` 几乎无损）。

#### 2. 串联（Stacked）与并联（Parallel）两种工业拓扑的深度对比

Google 在 `DCN v2` 论文中给出了将显式交叉网络（Cross Network）与隐式全连接网络（Deep Network）组装成精排主干网的两种标准工业拓扑，两者在表征流向与工程特性上各有侧重：
- **串联拓扑（Stacked）**：先让底层拼接向量 $\mathbf{x} _ 0$ 依次穿过 $L$ 层显式交叉网络产出高阶多项式组合特征 $\mathbf{x} _ L$ ，再将 $\mathbf{x} _ L$ 整体喂入多层 `DNN` 做非线性光滑映射（即 $\hat{y} = \sigma(\mathbf{w}^\top \mathrm{DNN}(\mathbf{x} _ L) + b)$ ）。其研究直觉是：既然纯 `ReLU DNN` 凭空拼凑乘法底座非常吃力，那就由前置交叉层先把二阶、三阶显式乘积特征基构造好，再让后置 `DNN` 站在显式交叉特征基的肩膀上学习高阶任意非线性决策面；在特征间存在强层级逻辑依赖的数据集上，串联拓扑往往能榨出略高一丝的离线精度上限。
- **并联拓扑（Parallel）**：承袭 `Wide & Deep` 与 `DeepFM` 的双路分治思想，将 $\mathbf{x} _ 0$ 同时分喂给左侧显式交叉网络与右侧 `DNN`，在顶层将两路输出首尾拼接为 $[\mathbf{x} _ L, \mathbf{h} _ {\text{DNN}}]$ 后过线性层预测。其核心工程优势在于：**梯度路径更短且互不干扰**（显式有界阶多项式与隐式平滑逼近各自独立向底层 `Embedding` 回传梯度，不易出现深层串联的梯度震荡），且左右两条无数据依赖的计算分支在现代 GPU 多流调度下更易并发执行、压低端到端延迟，因而是工业界高并发精排最稳妥的主流默认选型。

### 8.4.4 元素级 vs 向量级交互：为什么 xDeepFM 与 AutoInt 难撼 DCN v2？

按特征交互的最小操作单元划分，`MLP` 与 `DCN v2` 属于跨任意维度的**元素级（Bit-wise）交互**；而学术界另一条重要支线坚持认为单个特征域的 $D$ 维 `Embedding` 是一个完整的语义原子，交叉必须按相同维度逐位对齐在“域与域之间”发生，即**向量级（Vector-wise）显式高阶交互**，代表作正是图 8-8 的微软 **xDeepFM** 与图 8-9 的北大 **AutoInt**。

<p align="center"><img src="../assets/papers/xdeepfm.png" alt="微软 xDeepFM 原论文架构图" width="82%"/></p>
<p align="center"><sub>图 8-8：xDeepFM 架构图 —— 由 Linear 线性层、CIN 压缩交互网络与 Plain DNN 三路并联组成，CIN 负责向量级显式高阶交叉</sub></p>

<p align="center"><img src="../assets/papers/autoint_overview.png" alt="AutoInt 多头自注意力特征交叉架构图" width="80%"/></p>
<p align="center"><sub>图 8-9：AutoInt 架构图 —— 将各特征域 Embedding 视为独立 Token，利用多头自注意力自适应学习高阶交叉关系</sub></p>

对照图 8-8 中间的虚线框可以清晰看懂 `xDeepFM` 核心组件**压缩交互网络（`CIN`）** 的精巧构思：设共有 $M$ 个特征域、每域等维 $D$ ，初始输入排成矩阵 $\mathbf{X}^0 \in \mathbb{R}^{M \times D}$ ；在第 $k$ 层，将上一层产出的 $H _ k$ 个特征向量矩阵 $\mathbf{X}^k \in \mathbb{R}^{H _ k \times D}$ 与初始矩阵 $\mathbf{X}^0$ 沿特征域维度两两做哈达玛积，在保持 `Embedding` 维度 $D$ 严格逐位对齐的前提下，先膨胀出一个形状为 `[Batch, H_k, M, D]` 的**四维中间大张量**，随后用 $H _ {k+1}$ 个尺寸为 $H _ k \times M$ 的卷积核在特征域平面上做线性加权压缩，产出下一层状态 $\mathbf{X}^{k+1} \in \mathbb{R}^{H _ {k+1} \times D}$ ，最后对各层做 `Sum Pooling` 送往输出单元。`CIN` 在理论上堪称 `FM` 向任意高阶向量级交叉最严整的推广；而图 8-9 的 `AutoInt` 则将 $M$ 个域向量视为序列 Token，用多层多头自注意力加权组合高阶特征。

然而在真实的工业高并发精排线上，**`DCN v2` 几乎全面击败了 `xDeepFM (CIN)` 与 `AutoInt`**：`CIN` 每层构造并归约 `[Batch, H_k, M, D]` 四维大张量会产生海量碎片化的非连续显存读写，无法直接映射为 GPU Tensor Core 满血运行的二维稠密矩阵乘（`GEMM`），线上推理延迟高达 `DCN v2` 的 **5～10 倍**，离线 `AUC` 却并无优势；`AutoInt` 同样受困于全域强制等维以及百域场景（ $M = 200$ ）下 $\mathcal{O}(M^2 D)$ 的平方级注意力开销。彻底免除等维束缚、全程仅由紧凑二维低秩矩阵乘加构成的 `DCN v2` 稳居工业界帕累托最优霸主。

| 代表模型 | 最高交叉阶数 | 交互粒度 | 各域等维限制 | 核心交叉复杂度 | 工业线上定位 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **LR + 人工交叉** | 人工指定（2～3 阶） | 稀疏 ID | 无 | $\mathcal{O}(m)$ | 强记忆兜底；人力重、零共现无泛化 |
| **FM** | 显式 2 阶 | 向量级 | 强制等维 $k$ | $\mathcal{O}(km)$ | 隐向量泛化 + 线性化简；常作轻量排序或召回组件 |
| **Wide & Deep** | Wide 人工 + Deep 隐式 | 混合 | 无 | $\mathcal{O}(m + \mathrm{MLP})$ | 奠定记忆与泛化联合范式；需维护双优化器 |
| **DeepFM** | FM 显式 2 阶 + Deep 隐式 | 2 阶向量 + 高阶元素 | 强制等维 $k$ | $\mathcal{O}(km + \mathrm{MLP})$ | 共享 Embedding 免人工交叉；中小型精排经典基线 |
| **xDeepFM (CIN)** | 显式 $L+1$ 阶 + Deep 隐式 | 向量级 | 强制等维 $D$ | $\mathcal{O}(LMHD + \mathrm{MLP})$ | 理论优雅，但四维中间张量延迟过高，线上极少用 |
| **DCN v1** | 显式 $L+1$ 阶 + Deep 隐式 | 元素级 | 无需等维 | $\mathcal{O}(Ld + \mathrm{MLP})$ | 存在秩-1 标量倍共线坍缩，已被 v2 取代 |
| **DCN v2 (低秩 MoE)** | 显式 $L+1$ 阶 + Deep 隐式 | 元素级 | **无需等维** | $\mathcal{O}(2LKdr + \mathrm{MLP})$ | **当前工业精排特征交叉绝对主力** |

搞定静态与统计特征交叉后，精排只发挥了一半功力——用户过去半年点过的成百上千件历史商品绝不能粗暴求平均！下一章（第 09 章），我们进入精排第二维：拆解 `DIN`、`DIEN` 到万级长序列 `SIM` 与 `TWIN` 如何按当前候选精准唤醒历史记忆。

---

## 本章核心知识自测与大厂高频面试题

### 题 1：【笔面试必考手推】请推导 `FM` 二阶项从 `O(kn²)` 化简至 `O(kn)` 的过程，并回答：为什么 `FM` 隐向量矩阵不能全初始化为 `0`？为什么 `FFM` 不能这样化简？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. 核心五步化简推导**：
- 对称补全减主对角线：
  $\displaystyle \sum _ {i=1}^{n-1}\sum _ {j=i+1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j = \frac{1}{2}\left(\sum _ {i=1}^{n}\sum _ {j=1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j - \sum _ {i=1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ i \rangle x _ i^2\right)$
- 展开 $k$ 维内积并将 $\sum _ {f=1}^{k}$ 提至最外层：
  $\displaystyle = \frac{1}{2}\sum _ {f=1}^{k}\left[\sum _ {i=1}^{n}\sum _ {j=1}^{n}(v _ {i,f}x _ i)(v _ {j,f}x _ j) - \sum _ {i=1}^{n} v _ {i,f}^2 x _ i^2\right]$
- 因 $(v _ {i,f}x _ i)$ 与 $j$ 无关，拆分双求和得完全平方：
  $\displaystyle = \frac{1}{2}\sum _ {f=1}^{k}\left[\left(\sum _ {i=1}^{n} v _ {i,f} x _ i\right)^2 - \sum _ {i=1}^{n} v _ {i,f}^2 x _ i^2\right]$
- 仅遍历单样本 $m$ 个非零特征，前向复杂度 $\mathcal{O}(km)$ ；反向传播利用缓存公共和 $S _ f = \sum _ j v _ {j,f}x _ j$ ，单参数梯度 $\frac{\partial y}{\partial v _ {i,f}} = x _ i S _ f - v _ {i,f}x _ i^2 = x _ i \sum _ {j \neq i} v _ {j,f}x _ j$ 仅需 $\mathcal{O}(1)$ 。

**2. 为什么隐向量矩阵** $\mathbf{V}$ **绝不能全初始化为 `0`**：
由梯度式可知， $v _ {i,f}$ 的梯度完全依赖共现特征隐向量 $v _ {j,f}$ 。若全置为 `0`，第一步所有隐向量梯度恒为 `0`，永久死锁在原点；若全置为同一非零常数，则同一特征的 $k$ 个维度梯度对称相等，隐空间退化为 1 维，故必须用零均值小方差独立随机高斯分布初始化。

**3. 为什么 `FFM` 无法沿用**：
`FFM` 内积为 $\langle \mathbf{v} _ {i, F(j)}, \mathbf{v} _ {j, F(i)} \rangle$ ，首项下标依赖内层循环变量 $j$ 所属特征域 $F(j)$ ，无法作为公因式提到 $\sum _ j$ 之外，复杂度退回 $\mathcal{O}(km^2)$ 且参数膨胀 $F$ 倍。

</details>

---

### 题 2：【大厂面试高频】`Wide & Deep` 为什么要给 Wide 侧配 `FTRL`、Deep 侧配 `AdaGrad / Adam`？`DeepFM` 共享底层 Embedding 有什么收益与局限？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. `Wide & Deep` 混搭双优化器的原因（及全用 `Adam` 的线上事故）**：
- **Wide 侧**输入是几十亿维稀疏笛卡尔积 ID，九成以上是偶发噪声。带 $L _ 1$ 正则的 `FTRL` 能将低频噪声权重精确截断为数学上的 **`0.0`**，上线导出字典时直接剔除，省下 85% 以上内存；
- 若给 Wide 侧改用 **`Adam`**，动量惯性会把亿级噪声涂抹成 `-2.4e-7` 等非零微小浮点数，无法剔除，引发线上节点 **OOM 内存爆炸** 与噪声过拟合；
- 反之 **Deep 侧**是稠密连续矩阵，若用强截断的 `FTRL` 会造成隐层神经元大片归零死亡。

**2. `DeepFM` 共享底层 Embedding 的收益与隐性局限**：
- **三大收益**：免去手工交叉与两阶段预训练（支持在线实时流式更新）；百亿级 Embedding 表存储与查表延迟减半；低阶 `FM` 短路径梯度与高阶 `DNN` 梯度同源互哺加速收敛。
- **隐性局限**：`FM` 两两内积强制要求全部特征域 Embedding 维度 $k$ 完全相等，基数悬殊时（如性别 vs 亿级商品 ID）易致小域过拟合或大域欠拟合，升级至无需等维的 `DCN v2` 可彻底解决。

</details>

---

### 题 3：【笔面试必考手推】证明 `DCN v1` 输出只是初始向量 `x₀` 的标量倍，并说明 `DCN v2` 如何解决以及低秩分解的推理结合律细节。

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. `DCN v1` 秩-1 标量倍坍缩证明**（令 $\mathbf{b} _ l = \mathbf{0}$ ）：
- $l = 0$ ： $\mathbf{x} _ 1 = \mathbf{x} _ 0(\mathbf{x} _ 0^\top \mathbf{w} _ 0) + \mathbf{x} _ 0 = (1 + \mathbf{x} _ 0^\top \mathbf{w} _ 0)\mathbf{x} _ 0 = \alpha _ 1(\mathbf{x} _ 0)\mathbf{x} _ 0$ ；
- 设 $\mathbf{x} _ l = \alpha _ l(\mathbf{x} _ 0)\mathbf{x} _ 0$ ，则 $\mathbf{x} _ {l+1} = \mathbf{x} _ 0(\alpha _ l \mathbf{x} _ 0)^\top \mathbf{w} _ l + \alpha _ l \mathbf{x} _ 0 = \alpha _ l(1 + \mathbf{x} _ 0^\top \mathbf{w} _ l)\mathbf{x} _ 0$ 。
- 由归纳法知任意层输出恒共线于 $\mathbf{x} _ 0$ 。即便加回非零偏置 $\mathbf{b} _ l$ ，展开后动态交叉项仍 100% 锁死在 $\mathbf{x} _ 0$ 一维射线上，仅末尾多出静态常数平移。

**2. `DCN v2` 破局与低秩右结合加速**：
- 用权重矩阵 $\mathbf{W} _ l \in \mathbb{R}^{d \times d}$ 替代列向量，改为逐元素哈达玛积 $\mathbf{x} _ {l+1} = \mathbf{x} _ 0 \odot (\mathbf{W} _ l \mathbf{x} _ l + \mathbf{b} _ l) + \mathbf{x} _ l$ ，释放每个维度的独立调制自由度；
- 利用 $\mathbf{W} _ l$ 高度低秩的谱特性，拆成 $K$ 个低秩专家 $\mathbf{U} _ l^{(k)} g(\mathbf{V} _ l^{(k)\top}\mathbf{x} _ l)$ ，推理时严格**右结合先算** $\mathbf{V} _ l^{(k)\top}\mathbf{x} _ l$ **降维、再左乘** $\mathbf{U} _ l^{(k)}$ **升维**，将复杂度从 $\mathcal{O}(d^2)$ 压至 $\mathcal{O}(2Kdr)$ （约省 75% 算力）。

</details>

---

### 题 4：【基础概念自测】既然 `MLP` 有万能近似定理，精排为什么不能删掉 `DCN v2` 把算力全拿去加宽 `MLP`？为什么 `xDeepFM (CIN)` 也没能取代 `DCN v2`？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. 为什么加宽 `ReLU MLP` 无法高效替代显式乘法交叉**：
- **算子归纳偏置错配**：交叉的核心是乘法与点积，而 `ReLU MLP` 是加性超平面拼出的分段线性折线，硬拼光滑乘法马鞍面需消耗数十倍冗余神经元，在 20～45 ms 预算下性价比极低；
- **分布外泛化脆弱**：面对大促等连续特征数值越界，`ReLU` 折线只能沿边缘线性外推，而显式乘法算子天然保持乘性缩放关系。故工业最优解始终是“低秩 `DCN v2` + `MLP`”双剑合璧。

**2. 为什么 `xDeepFM (CIN)` 线上败给 `DCN v2`**：
`CIN` 不仅强制各特征域等维，更在每层构造归约 `[Batch, H_k, M, D]` 四维中间大张量，显存带宽开销极大，无法直接套用 GPU 满利用率的二维稠密矩阵乘（`GEMM`），线上延迟高达 `DCN v2` 的 5～10 倍。

</details>

---

### 题 5：【大厂面试高频】在实际搭建精排主干模型时，`DCN v2` 的串联（Stacked）与并联（Parallel）两种拓扑该如何选型？元素级（Bit-wise）与向量级（Vector-wise）交互各有什么优缺点？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. `DCN v2` 串联（Stacked）与并联（Parallel）选型对比**：
- **串联拓扑（`Cross -> DNN`）**：先由交叉层构造显式高阶乘积特征基 $\mathbf{x} _ L$ ，再交由后置 `DNN` 做深层非线性变换。优点是在特征间存在复杂层级逻辑依赖时表达上限略高；缺点是网络总深度翻倍，底层 `Embedding` 梯度路径较长，且前后强串行依赖不利于算子级并发。
- **并联拓扑（`Cross || DNN`）**：共享底层输入 $\mathbf{x} _ 0$ 分两路并行计算，顶层拼接输出预测。优点是显式多项式交叉与隐式平滑泛化形成残差互补，双路梯度均可沿短路径直达底层 `Embedding`、训练更稳定，且双分支在 GPU 上可并发执行压低 P99 延迟，是工业界高并发精排的首选默认拓扑。

**2. 元素级（Bit-wise）与向量级（Vector-wise）交互对比**：
- **向量级交互（`FM`、`CIN`、`AutoInt`）**：以单个特征域向量为整体原子按同维逐位交互，语义可解释性好；但**强制要求全部特征域 Embedding 维度严格相等**（或额外引入大量投影层），在工业界基数从 2 到 $10^9$ 悬殊的百域场景下极不灵活，且高阶扩展常伴随多维张量或 $\mathcal{O}(M^2)$ 延迟开销。
- **元素级交互（`DCN v2`、`MLP`）**：允许不同基数的特征域按需自由分配维度后直接拼接，既能捕捉跨域交叉，也能捕捉大基数 ID 内部不同隐因子的自交叉，且全程由极度适配硬件的紧凑二维矩阵乘法构成，工程性价比全面胜出。

</details>

---

> ⬅️ 上一章：[第 07 章：承上启下的算力咽喉 —— 粗排架构演进（双塔到 COLD）与知识蒸馏](./第07章-粗排架构演进COLD与知识蒸馏.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md)
