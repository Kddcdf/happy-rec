> ⬅️ 上一章：[第 07 章：承上启下的算力咽喉 —— 粗排架构演进（双塔到 COLD）与知识蒸馏](./第07章-粗排架构演进COLD与知识蒸馏.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md)

# 第 08 章：精排第一维 —— 特征交叉演进（LR、FM、Wide&Deep、DeepFM 与 DCNv2）

经过多路召回（亿级 → 数千）与粗排初筛（数千 → 两三百），推荐漏斗进入了算力最密集、特征视野最开阔的核心战场——**精排（Fine-Ranking）**。此时候选规模已降至数百个，系统终于能为每个候选拉取全量用户画像、物品细粒度属性、场景上下文与实时统计特征，做毫厘必争的概率预估。

现代工业级精排模型由三大支柱撑起：
1. **高阶特征交叉（本章）**：让静态画像与统计特征自动碰撞出非线性组合规律；
2. **用户行为序列建模（第 09 章）**：从用户历史交互长河中动态唤醒与当前候选最相关的瞬时兴趣；
3. **多目标与多场景联合建模（第 10 章）**：在同一套网络里协同预估点击、时长、互动与转化。

围绕最底层的**特征交叉**，工业界十五年间沿着痛点驱动走出了清晰的演进主线：

```mermaid
flowchart LR
    G1["第一代：LR + 人工交叉<br/>痛点：维度爆炸且零共现无泛化"] --> G2["第二代：FM 自动二阶交叉<br/>突破：隐向量内积 + O(kn) 化简<br/>痛点：止步二阶"]
    G2 --> G3["第三代：Wide & Deep → DeepFM<br/>突破：记忆与泛化联合 + 共享 Embedding<br/>痛点：MLP 拟合乘法低效"]
    G3 --> G4["第四代：DCN v1 → DCN v2<br/>突破：显式高阶交叉 + 低秩 MoE 矩阵<br/>当前工业精排绝对主力"]
    G4 --> G5["拓展方向：向量级自注意力<br/>代表：AutoInt / xDeepFM"]
```

---

## 8.1 为什么精排的灵魂是特征交叉？从 LR + 人工交叉说起

单独看某一个单维特征，往往只能描绘模糊的群体均值；真正引爆点击与转化的，几乎总是多维特征同时命中时的**组合化学反应**。比如单独看“性别=男”或“商品=口红”，点击率都很平庸，但把 `情人节前两天 × 年轻男性 × 大牌口红礼盒` 交叉在一起，转化率会瞬间暴涨十倍；同理，`周五晚 22:30 × 刚发薪的年轻程序员 × 客制化静音机械键盘` 也是典型的三阶强组合。

在深度学习接管精排之前，工业界普遍采用**逻辑回归（LR）**：将类别特征独热编码（One-Hot）、数值特征分桶离散化，拼成超高维稀疏向量 $\mathbf{x} \in \mathbb{R}^n$ 后做线性加权过 Sigmoid：

$$
\hat{y}_{\text{LR}}(\mathbf{x}) = \sigma\left( w_0 + \sum_{i=1}^{n} w_i x_i \right)
$$

纯线性模型假设各特征的贡献彼此独立，连最简单的二元条件翻转都无法表达。

> [!NOTE]
> **🧮 举例手算：为什么纯线性模型连“时段 × 饮品”都学不会（XOR 异或困境）？**
>
> 现实规律：早上 8 点推美式咖啡点击高（正例）、推助眠茶点击低（负例）；深夜 23 点推助眠茶点击高（正例）、推咖啡点击低（负例）。
>
> 设纯线性打分 $z = w _ 0 + w _ {\text{早}}x _ {\text{早}} + w _ {\text{深}}x _ {\text{深}} + w _ {\text{咖}}x _ {\text{咖}} + w _ {\text{茶}}x _ {\text{茶}}$ ：
> - 要满足“早 + 咖 > 早 + 茶”，必须有 $(w _ 0 + w _ {\text{早}} + w _ {\text{咖}}) > (w _ 0 + w _ {\text{早}} + w _ {\text{茶}}) \implies w _ {\text{咖}} > w _ {\text{茶}}$ ；
> - 要同时满足“深 + 茶 > 深 + 咖”，又必须有 $(w _ 0 + w _ {\text{深}} + w _ {\text{茶}}) > (w _ 0 + w _ {\text{深}} + w _ {\text{咖}}) \implies w _ {\text{茶}} > w _ {\text{咖}}$ 。
>
> **矛盾立现**！无论怎么调单维权重，纯线性模型在这四类样本上的准确率永远锁死在 50%。只有引入乘积交叉项 $x _ {\text{早}} \cdot x _ {\text{咖}}$ 与 $x _ {\text{深}} \cdot x _ {\text{茶}}$ ，才能打破僵局。

早期工程师靠**人工挑选特征域做笛卡尔积**喂给 LR，但很快撞上了两堵南墙：
1. **组合维度爆炸**：50 个基数 $10^4$ 的特征域若穷举二阶交叉，特征数会直接飙升至 $\binom{50}{2} \times 10^8 \approx 1.2 \times 10^{11}$ （千亿维），三阶更突破京级，人力和内存双双崩溃；
2. **二阶多项式的“零共现盲区”**：即便退一步让机器自动学习完整的二阶多项式 $\hat{y} = \sigma\big(w _ 0 + \sum _ i w _ i x _ i + \sum _ {i < j} w _ {ij} x _ i x _ j\big)$ ，对交叉权重 $w _ {ij}$ 求交叉熵偏导立刻露出破绽：

$$
\frac{\partial \mathcal{L}}{\partial w_{ij}} = (\hat{y} - y) \cdot x_i x_j
$$

   只要特征 $i$ （如 `年轻后端程序员`）和特征 $j$ （如 `新款静音机械键盘`）在历史训练日志里**恰好从未在同一条样本中共现过**， $x _ i x _ j$ 就永远等于 0，梯度恒为 0， $w _ {ij}$ 永远死锁在初始值 0 上，对未见组合毫无泛化能力。

---

## 8.2 FM（因子分解机）：隐向量解耦与 `O(kn)` 线性化简完整推导

为了同时斩断“ $\mathcal{O}(n^2)$ 参数爆炸”与“零共现无法学习”两大死结，Steffen Rendle 在 2010 年提出了经典的 **因子分解机（FM）**。

### 8.2.1 核心直觉：用隐向量内积替代孤立的交叉权重

`FM` 借鉴矩阵分解的思想，取消独立的 $w _ {ij}$ 权重表，改为**给每个特征** $i$ **分配一个** $k$ **维稠密隐向量** $\mathbf{v} _ i \in \mathbb{R}^k$ （即现代语境下的 `Embedding`， $k \ll n$ ），令任意一对特征的二阶交叉权重直接等于两者隐向量的内积 $\hat{w} _ {ij} = \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle$ ：

$$
y_{\text{FM}}(\mathbf{x}) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j
$$

<p align="center"><img src="../assets/stage2/ch08-fm-deepfm-arch.svg" alt="FM隐向量解耦泛化原理与DeepFM共享Embedding统一架构图" width="92%"/></p>
<p align="center"><sub>图 8-1：左：多项式零共现死结 vs FM 隐向量内积泛化；右：DeepFM 共享底层 Embedding 的统一架构</sub></p>

这一步替换同时带来双重质变：
1. **参数量从平方骤降至线性**：只需存一张 $n \times k$ 的隐向量表，参数量从 $\mathcal{O}(n^2)$ 直降至 $\mathcal{O}(kn)$ （当 $n=10^6, k=16$ 时，内存从 `2 TB` 暴降至 `64 MB`）；
2. **参数共享打破零共现死结**：所有包含特征 $i$ 的交叉项共同训练同一个 $\mathbf{v} _ i$ 。哪怕 `程序员` 和 `机械键盘` 从未直接共现，只要前者常与 `深夜技术博客` 共现、后者常与 `数码测评/深夜` 共现，梯度就会把 $\mathbf{v} _ {\text{程序员}}$ 与 $\mathbf{v} _ {\text{机械键盘}}$ 牵引到相近的隐空间方向，线上首次相遇时内积 $\langle \mathbf{v} _ 1, \mathbf{v} _ 3 \rangle > 0$ ，天然实现跨样本语义泛化。

### 8.2.2 一步不跳完整推导：将 `O(kn²)` 双重求和化简为 `O(kn)`

按定义直接算 `FM` 二阶项有两层特征循环，复杂度高达 $\mathcal{O}(kn^2)$ 。下面是搜广推笔面试最高频的白板手推题——用五步恒等变换将其无损降至 $\mathcal{O}(kn)$ ：

**第 1 步（利用对称性：严格上三角 = 全矩阵减主对角线的一半）**
因为 $\langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j$ 关于 $i, j$ 完全对称，上三角之和等于下三角之和：

$$
\sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \left( \sum_{i=1}^{n} \sum_{j=1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j - \sum_{i=1}^{n} \langle \mathbf{v}_i, \mathbf{v}_i \rangle x_i^2 \right)
$$

**第 2 步（将内积按隐空间维度** $f = 1 \dots k$ **展开）**

$$
= \frac{1}{2} \left( \sum_{i=1}^{n} \sum_{j=1}^{n} \sum_{f=1}^{k} v_{i,f} v_{j,f} x_i x_j - \sum_{i=1}^{n} \sum_{f=1}^{k} v_{i,f}^2 x_i^2 \right)
$$

**第 3 步（交换有限求和次序，把** $\sum _ {f=1}^{k}$ **提到最外层）**

$$
= \frac{1}{2} \sum_{f=1}^{k} \left[ \left( \sum_{i=1}^{n} \sum_{j=1}^{n} (v_{i,f} x_i)(v_{j,f} x_j) \right) - \sum_{i=1}^{n} v_{i,f}^2 x_i^2 \right]
$$

**第 4 步（解耦独立双求和，化为单求和的平方——整套推导的灵魂）**
对内层 $j$ 求和时， $(v _ {i,f} x _ i)$ 与 $j$ 无关可直接提出；随后 $\left(\sum _ {j=1}^{n} v _ {j,f} x _ j\right)$ 又与 $i$ 无关可直接提出：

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

嵌套双循环彻底消失！对单样本实际命中的 $m$ 个非零特征（通常仅 30～80 个），查表求和只需 $\mathcal{O}(km)$ ，在线推理仅需几微秒。同时，对任意参数 $v _ {i,f}$ 求偏导可得：

$$
\frac{\partial y_{\text{FM}}(\mathbf{x})}{\partial v_{i,f}} = x_i \left( \sum_{j=1}^{n} v_{j,f} x_j \right) - v_{i,f} x_i^2
$$

括号里的公共和 $S _ f = \sum _ j v _ {j,f} x _ j$ 前向已算好缓存，故反向更新单个参数仅需 $\mathcal{O}(1)$ ！

> [!NOTE]
> **🧮 举例手算：3 个非零特征亲手验证原始两两内积与 `O(kn)` 化简公式完全等价**
>
> 设隐向量维度 $k = 2$ ，某条样本命中 3 个非零特征：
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
> **方法二（按 `O(kn)` 公式：先算带权向量** $\mathbf{u} _ i = x _ i \mathbf{v} _ i$ **，再算和的平方减平方的和）**：
> 先得 $\mathbf{u} _ 1 = [0.8, 0.4]^\top$ ， $\mathbf{u} _ 2 = [0.6, 0.5]^\top$ ， $\mathbf{u} _ 3 = [1.0, -0.4]^\top$ 。
> - 第 $f=1$ 维： $(0.8 + 0.6 + 1.0)^2 - (0.8^2 + 0.6^2 + 1.0^2) = 5.76 - 2.00 = \mathbf{3.76}$
> - 第 $f=2$ 维： $(0.4 + 0.5 - 0.4)^2 - (0.4^2 + 0.5^2 + (-0.4)^2) = 0.25 - 0.57 = \mathbf{-0.32}$
> - 汇总乘 $\frac{1}{2}$ ：
>
> $\displaystyle y _ {\text{FM-2nd}} = \frac{1}{2} \times (3.76 - 0.32) = \mathbf{1.72}$
>
> 两者结果分毫不差，但当非零特征有 100 个时，方法二只需 100 次向量加法而非 4950 次两两内积！

**顺带一提：为什么竞赛冠军 `FFM` 很少进工业线上主干？**
`FFM`（域感知因子分解机）认为同一特征跟不同特征域交叉时含义不同，因此给每个特征 $i$ 针对全部 $F$ 个特征域各配一套专属隐向量 $\mathbf{v} _ {i, F(j)}$ 。它虽然精度高，但带来两笔硬伤：**一是参数内存暴涨** $F$ **倍**（工业界百域场景下从几十 GB 涨到数 TB）；**二是** $\mathbf{v} _ {i, F(j)}$ **下标耦合了内层变量** $j$ **的所属域**，破坏了第 4 步提取公因式的条件，彻底丧失 $\mathcal{O}(kn)$ 化简能力，复杂度退回 $\mathcal{O}(km^2)$ 。而 `FM` 本身也止步于二阶交叉——要迈向高阶组合，推荐系统进入了深度学习时代。

---

## 8.3 记忆与泛化的合流：Wide & Deep 与 DeepFM

早期团队尝试直接用纯 `MLP` 替换老版 `LR + 人工交叉`，却发现线上点击率反而掉了。2016 年 Google 在 **Wide & Deep** 论文中点破了背后的核心哲学：**推荐系统必须同时兼顾记忆能力与泛化能力**。

- **记忆能力（Memorization）**：死死记住历史日志中的高频精确共现特例（如 `刚买 iPhone 16 Pro × iPhone 16 Pro 专用钢化膜`、`已安装王者荣耀 × 王者营地`）。如果只有泛化没有记忆，低维平滑向量会把苹果钢化膜和华为钢化膜拉得很近，闹出**买苹果手机却推华为手机壳**的“过度泛化”事故。
- **泛化能力（Generalization）**：靠低维稠密 `Embedding` 的语义传递，跨越表面 ID 差异，对未见组合做合理外推（如给爱看《星际穿越》的用户推荐刚上架的新硬科幻电影）。只有记忆没有泛化，则会困死在信息茧房里。

### 8.3.1 Google Wide & Deep：联合训练与双优化器内幕

Google 将负责记忆的广义线性模型（Wide 侧）与负责泛化的深度网络（Deep 侧）并联，对最终 Logit 相加并做**联合训练（Joint Training）**：

$$
\hat{y}_{\text{WD}}(\mathbf{x}) = \sigma\left( \mathbf{w}_{\text{wide}}^\top \big[\mathbf{x}, \boldsymbol{\phi}(\mathbf{x})\big] + \mathbf{w}_{\text{deep}}^\top \mathbf{a}^{(L)} + b \right)
$$

其中 $\boldsymbol{\phi}(\mathbf{x})$ 是 Wide 侧人工构造的笛卡尔积交叉特征， $\mathbf{a}^{(L)}$ 是 Deep 侧底层 `Embedding` 拼接后经多层 `ReLU` 全连接输出的高层表征。

<p align="center">
  <img src="../assets/papers/wide_and_deep.png" alt="图 8-3a：Google Wide & Deep 原论文三栏对照图" width="88%"/>
</p>
<p align="center"><sub>图 8-3a：Google Wide & Deep 原论文架构对照（纯 Wide 记忆 vs 纯 Deep 泛化 vs 联合训练）</sub></p>

这里藏着两个大厂面试**极高频追问**的底层细节：
1. **联合训练 vs 模型集成（Ensemble）**：独立集成时 LR 和 DNN 互不知情，DNN 为了背住孤立特例必须做得很宽很胖；联合训练时共享同一损失同步回传，Wide 侧只需几个稀疏权重就把强特例残差吃干抹净，彻底解放了 Deep 侧，让它用更紧凑的网络专心学泛化表征。
2. **为什么 Wide 侧用带** $L _ 1$ **的 `FTRL`，Deep 侧用 `AdaGrad/Adam`？**
   Wide 侧的笛卡尔积词表动辄几十亿维，九成以上是偶发一两次的噪声。`FTRL` 的精确 $L _ 1$ 阈值截断能把低频噪声权重严格置为**数学上的精确 `0.0`**，上线导出字典时直接丢弃，省下 80%～95% 内存；若图省事给 Wide 侧换上 `Adam`，动量惯性会把亿级噪声涂抹成 `1.3e-6` 这类非零微小浮点数，直接打爆线上推理节点内存（OOM）！反过来，Deep 侧是稠密连续矩阵，若误用 `FTRL` 强截断会导致神经元大片死亡。

### 8.3.2 华为 DeepFM：免人工交叉与全局共享底层 Embedding

`Wide & Deep` 的尾巴在于 Wide 侧仍要靠人手工拼 $\boldsymbol{\phi}(\mathbf{x})$ 且维护双优化器。2017 年华为 **DeepFM** 直接用免人工的 `FM` 替换 Wide 侧，并走出最精妙的一步棋——**让左侧 `FM` 与右侧 `DNN` 彻底共享同一套底层 `Embedding` 表**（见图 8-1 右侧与图 8-3b），单优化器端到端联合训练：

$$
\hat{y}_{\text{DeepFM}} = \sigma\big( y_{\text{FM}} + y_{\text{Deep}} \big)
$$

<p align="center">
  <img src="../assets/papers/deepfm_architecture.png" alt="图 8-3b：华为 DeepFM 原论文架构图" width="80%"/>
</p>
<p align="center"><sub>图 8-3b：DeepFM 底层共享同一套稠密 Embedding，同时驱动左侧 FM 二阶显式交叉与右侧 DNN 高阶隐式交叉</sub></p>

共享底层 `Embedding` 带来了三大红利：**免去两阶段预训练**、**百亿参数表存储与查表延迟减半**，以及**低阶与高阶梯度同源互哺**（ `FM` 短路径梯度快速锚定语义，加速深层 `DNN` 收敛）。但它也留下一个隐性工程束缚：**`FM` 算两两内积强制要求全部特征域的 Embedding 维度** $k$ **完全相等**——给只有 2 个取值的“性别”和上亿取值的“商品 ID”强配相同维度，极易顾此失彼。

---

## 8.4 显式高阶交叉主力：从 DCN v1 到 DCN v2

看到 `DeepFM` 你自然会问：既然万能近似定理说多层 `MLP` 能逼近任意函数，把三阶以上交叉全交给 `MLP` 不就行了，为什么工业界还要专门发明 `DCN` 这类显式高阶交叉网络？

### 8.4.1 打破万能近似迷思：纯 `ReLU` 网络拟合乘法为何低效？

Google 团队在受控实验中用标准 `ReLU` 全连接网络去拟合最简单的乘法 $f(u, v) = u \cdot v$ ，结果参数效率极低：因为 `ReLU` 网络本质上是**加性超平面切割出的分段线性折线**，用直愣愣的折线去拼光滑弯曲的双曲抛物面（马鞍面），哪怕在极窄区间也需消耗几十倍冗余神经元；且一旦线上特征值超出训练分布区间，折线只能沿边缘斜率线性外推，误差瞬间失控。

<p align="center">
  <img src="../assets/plots/ch08_multiplicative_cross_vs_relu_error.png" alt="图 8-4a：二阶乘法曲面与 ReLU 网络逼近残差热力图" width="90%"/>
</p>
<p align="center"><sub>图 8-4a：真实乘法马鞍曲面（左）与浅层 ReLU 网络分段线性逼近的明显误差热力图（右），印证了引入显式乘法交叉算子的必要性</sub></p>

### 8.4.2 DCN v1 与致命的“秩-1 标量倍坍缩”（严格归纳证明）

2017 年 Google 提出的 **DCN v1** 首先解除了 `DeepFM` 的等维束缚——允许各特征域按词表大小自由配维度，直接首尾拼接成总长 $d$ 的向量 $\mathbf{x} _ 0 \in \mathbb{R}^d$ ；随后串联 $L$ 层显式交叉层：

$$
\mathbf{x}_{l+1} = \mathbf{x}_0 \mathbf{x}_l^\top \mathbf{w}_l + \mathbf{b}_l + \mathbf{x}_l
$$

每层仅含两个列向量参数 $\mathbf{w} _ l, \mathbf{b} _ l \in \mathbb{R}^d$ 。堆叠 $L$ 层可显式覆盖 1 到 $L+1$ 阶交叉，且按右结合先算内积标量 $(\mathbf{x} _ l^\top \mathbf{w} _ l) \in \mathbb{R}$ 再乘 $\mathbf{x} _ 0$ ，计算复杂度仅 $\mathcal{O}(d)$ 。

<p align="center">
  <img src="../assets/papers/cross_network.png" alt="图 8-4b：Google DCN 显式交叉网络单层计算图" width="76%"/>
</p>
<p align="center"><sub>图 8-4b：DCN 交叉层每层都与原始输入向量 x₀ 做显式乘性交互并保留残差连接</sub></p>

然而，正是这个标量内积 $(\mathbf{x} _ l^\top \mathbf{w} _ l)$ 埋下了 `DCN v1` 的致命硬伤。下面用**数学归纳法**（忽略静态偏置 $\mathbf{b} _ l = \mathbf{0}$ ）一步不跳揭穿真相：

- **归纳起点（** $l = 0$ ）：

$$
\mathbf{x}_1 = \mathbf{x}_0 (\mathbf{x}_0^\top \mathbf{w}_0) + \mathbf{x}_0 = \underbrace{\big(1 + \mathbf{x}_0^\top \mathbf{w}_0\big)}_{\text{一维实标量 } \alpha_1(\mathbf{x}_0)} \cdot \mathbf{x}_0
$$

- **归纳假设**：设第 $l$ 层满足 $\mathbf{x} _ l = \alpha _ l(\mathbf{x} _ 0) \cdot \mathbf{x} _ 0$ ，其中 $\alpha _ l(\mathbf{x} _ 0)$ 是标量。
- **归纳递推（** $l \to l+1$ ）：

```math
\begin{aligned}
\mathbf{x}_{l+1} &= \mathbf{x}_0 \big(\alpha_l(\mathbf{x}_0) \mathbf{x}_0\big)^\top \mathbf{w}_l + \alpha_l(\mathbf{x}_0) \mathbf{x}_0 \\
&= \underbrace{\alpha_l(\mathbf{x}_0)\big(1 + \mathbf{x}_0^\top \mathbf{w}_l\big)}_{\text{新标量 } \alpha_{l+1}(\mathbf{x}_0)} \cdot \mathbf{x}_0
\end{aligned}
```

**几何结论**：无论堆叠 3 层还是 100 层，最终输出恒为 $\mathbf{x} _ L = \left[\prod _ {l=0}^{L-1}(1 + \mathbf{x} _ 0^\top \mathbf{w} _ l)\right] \mathbf{x} _ 0$ ！因为外积变换矩阵 $\mathbf{M} _ l = \mathbf{x} _ 0 \mathbf{w} _ l^\top$ 的**秩** $\text{Rank}(\mathbf{M} _ l) \le 1$ ，输出向量被死死囚禁在 $\mathbf{x} _ 0$ 张成的**一维直线**上，所有维度被迫同比例涨跌（即便加回偏置 $\mathbf{b} _ l$ ，展开后动态交叉项仍全部锁死在 $\mathbf{x} _ 0$ 的标量倍上，只是末尾加上了与样本无关的常数平移 $\sum \mathbf{b} _ l$ ）。

### 8.4.3 工业精排主力霸主：DCN v2（满秩矩阵 + 低秩 MoE）

2021 年 Google 推出 **DCN v2**，只做了一刀手术就彻底释放了表达自由度——把列向量 $\mathbf{w} _ l$ 升级为 $d \times d$ 的**权重矩阵** $\mathbf{W} _ l \in \mathbb{R}^{d \times d}$ ，外积改为**逐元素哈达玛积** $\odot$ ：

$$
\mathbf{x}_{l+1} = \mathbf{x}_0 \odot \big( \mathbf{W}_l \mathbf{x}_l + \mathbf{b}_l \big) + \mathbf{x}_l
$$

<p align="center"><img src="../assets/stage2/ch08-dcnv2-lowrank-cross.svg" alt="DCN v1秩1方向坍缩与DCN v2低秩多专家混合架构对比图" width="92%"/></p>
<p align="center"><sub>图 8-4c：DCN v1 标量倍方向锁死 vs DCN v2 矩阵逐维调制与低秩 MoE 加速结构</sub></p>

此时 $\mathbf{W} _ l \mathbf{x} _ l + \mathbf{b} _ l \in \mathbb{R}^d$ 是一个完整的 $d$ 维调制向量，每个特征维度都拥有专属的一整行独立交叉权重，输出得以在整个 $\mathbb{R}^d$ 空间自由旋转伸缩！

> [!NOTE]
> **🧮 举例手算：二维极简向量一眼看清 `DCN v1` 方向锁死 vs `DCN v2` 自由旋转**
>
> 设 $d = 2$ ，输入向量 $\mathbf{x} _ 0 = [1, 2]^\top$ ，忽略偏置 $\mathbf{b} _ 0 = \mathbf{0}$ ，看第 1 层交叉输出 $\mathbf{x} _ 1$ ：
>
> - **在 `DCN v1` 下**：任取权重 $\mathbf{w} _ 0 = [3, -1]^\top$ ，先算内积标量 $\alpha _ 1 = 1 \times 3 + 2 \times (-1) = 1$ ，于是：
>
> $\displaystyle \mathbf{x} _ 1 = (1 + 1) \times [1, 2]^\top = [\mathbf{2}, \mathbf{4}]^\top$
>
> 无论换成任何权重（如 $\mathbf{w} _ 0 = [0, 1]^\top$ 得 $[3, 6]^\top$ ），输出第二维永远死死等于第一维的 2 倍（ $x _ {1,2} / x _ {1,1} \equiv 2$ ），绝无可能让第一维放大、第二维缩小！
>
> - **在 `DCN v2` 下**：设 $2 \times 2$ 矩阵 $\mathbf{W} _ 0$ 第一行为 $[2, -0.5]$ 、第二行为 $[-1, 0]$ ：
>   1. 矩阵乘向量得 2 维调制向量：第一维 $2 \times 1 + (-0.5) \times 2 = \mathbf{+1}$ （正向放大），第二维 $(-1) \times 1 + 0 \times 2 = \mathbf{-1}$ （反向抑制），即 $\mathbf{W} _ 0 \mathbf{x} _ 0 = [1, -1]^\top$ ；
>   2. 逐元素哈达玛积加残差：
>
> $\displaystyle \mathbf{x} _ 1 = [1, 2]^\top \odot [1, -1]^\top + [1, 2]^\top = [1, -2]^\top + [1, 2]^\top = [\mathbf{2}, \mathbf{0}]^\top$
>
> **结论**：输出从 $[1, 2]^\top$ 自由旋转到了 $[2, 0]^\top$ ，彻底挣脱了共线枷锁！

**把** $\mathcal{O}(d^2)$ **算力压回工业红线：低秩分解 + 多专家混合（MoE）**
工业精排拼接维度 $d$ 常达 1024～2048，直接存满秩矩阵 $\mathbf{W} _ l \in \mathbb{R}^{d \times d}$ 参数和算力都是 $\mathcal{O}(d^2)$ 级别。Google 对收敛后的 $\mathbf{W} _ l$ 做奇异值分解发现其天然**高度低秩**，于是直接将 $\mathbf{W} _ l$ 拆解为 $K$ 个并行低秩专家（如 $K = 4$ ，单专家秩 $r = 32 \ll d$ ），由轻量门控 $G _ k(\mathbf{x} _ l)$ 动态加权融合：

```math
\begin{aligned}
\mathbf{x}_{l+1} &= \mathbf{x}_0 \odot \left( \sum_{k=1}^{K} G_k(\mathbf{x}_l) \cdot \mathbf{E}_k(\mathbf{x}_l) + \mathbf{b}_l \right) + \mathbf{x}_l \\
\mathbf{E}_k(\mathbf{x}_l) &= \mathbf{U}_l^{(k)} g\left( \mathbf{V}_l^{(k)\top} \mathbf{x}_l \right), \qquad \mathbf{U}_l^{(k)}, \mathbf{V}_l^{(k)} \in \mathbb{R}^{d \times r}
\end{aligned}
```

> [!WARNING]
> **推理加速生死细节：括号必须右结合！**
> 计算 $\mathbf{U} _ l \mathbf{V} _ l^\top \mathbf{x} _ l$ 时，务必先算右边的 $\mathbf{V} _ l^\top \mathbf{x} _ l$ 把 $d$ 维向量压成 $r$ 维短向量，再左乘 $\mathbf{U} _ l$ 升回 $d$ 维——单层参数量与复杂度双双从 $\mathcal{O}(d^2)$ 骤降至 $\mathcal{O}(2Kdr)$ 。以 $d=1024, K=4, r=32$ 为例，直接砍掉 **75% 的参数与计算耗时**，离线 `AUC` 几乎持平！若错写成 $(\mathbf{U} _ l \mathbf{V} _ l^\top)\mathbf{x} _ l$ 先拼出 $d \times d$ 大矩阵，反而比不分解更慢。

### 8.4.4 拓展视野（Bit-wise vs Vector-wise）与主流架构选型速查

除了 `DCN v2`，面试偶尔还会问到 **元素级（Bit-wise）** 与 **向量级（Vector-wise）** 交互的区分：
- **元素级交互**（`MLP`、`DCN v2`）：把所有特征域拼成扁平长向量 $\mathbf{x} _ 0$ ，跨维度自由相乘，既允许跨域交叉，也允许大基数 ID 内部不同隐因子自交叉；
- **向量级交互**（`FM`、`xDeepFM` 的 `CIN`、`AutoInt`）：把每个特征域的 $D$ 维向量视为不可拆散的整体原子，只在不同域之间做点积、哈达玛积或自注意力交互。

<p align="center">
  <img src="../assets/papers/autoint_overview.png" alt="图 8-4d：AutoInt 多头自注意力自适应特征交叉原论文架构图" width="80%"/>
</p>
<p align="center"><sub>图 8-4d：AutoInt 把各特征域 Embedding 视为 Token，用多头自注意力自适应学习高阶交叉关系</sub></p>

工业落地中，**`DCN v2` 全面压倒 `xDeepFM (CIN)` 与 `AutoInt`**，原因很务实：`CIN` 需构造四维中间张量，延迟是 `DCN v2` 的 5～10 倍；`AutoInt` 特征域多达上百时 $\mathcal{O}(M^2)$ 注意力矩阵开销偏重；而 `DCN v2` 无需各域等维、全是高度适配 GPU 的矩阵乘法，精度与延迟帕累托最优。

| 代表模型 | 最高交叉阶数 | 交互粒度 | 各域等维限制 | 核心交叉复杂度 | 工业线上定位 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **LR + 人工交叉** | 人工指定（2～3 阶） | 稀疏 ID | 无 | $\mathcal{O}(m)$ | 强记忆兜底；人力重、零共现无泛化 |
| **FM** | 显式 2 阶 | 向量级 | 强制等维 $k$ | $\mathcal{O}(km)$ | 隐向量泛化 + 线性化简；常用于粗排/轻量组件 |
| **Wide & Deep** | Wide 人工 + Deep 隐式 | 混合 | 无 | $\mathcal{O}(m + \text{MLP})$ | 奠定记忆与泛化联合范式；需维护双优化器 |
| **DeepFM** | FM 显式 2 阶 + Deep 隐式 | 2 阶向量 + 高阶元素 | 强制等维 $k$ | $\mathcal{O}(km + \text{MLP})$ | 共享 Embedding 免人工交叉；中小型精排经典基线 |
| **DCN v1** | 显式 $L+1$ 阶 + Deep 隐式 | 元素级 | 无需等维 | $\mathcal{O}(Ld + \text{MLP})$ | 存在秩-1 标量倍方向坍缩，已被 v2 取代 |
| **DCN v2 (低秩 MoE)** | 显式 $L+1$ 阶 + Deep 隐式 | 元素级 | **无需等维** | $\mathcal{O}(2LKdr + \text{MLP})$ | **当前工业精排特征交叉绝对主力** |

搞定静态与统计特征交叉后，精排只发挥了一半功力——用户过去半年点过的成百上千条历史商品不能粗暴求平均！下一章（第 09 章），我们进入精排第二维：拆解 `DIN`、`DIEN` 到万级长序列 `SIM`/`TWIN` 如何按当前候选精准唤醒历史记忆。

---

## 本章核心知识自测与大厂高频面试题

### 题 1：【笔面试必考手推】请推导 `FM` 二阶项从 `O(kn²)` 化简至 `O(kn)` 的过程，并说明为什么 `FFM` 不能这样化简？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. 核心推导（5 步完整版）**：
- 对称补全减主对角线：
  $\displaystyle \sum _ {i=1}^{n-1}\sum _ {j=i+1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j = \frac{1}{2}\left(\sum _ {i=1}^{n}\sum _ {j=1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ j \rangle x _ i x _ j - \sum _ {i=1}^{n} \langle \mathbf{v} _ i, \mathbf{v} _ i \rangle x _ i^2\right)$
- 展开 $k$ 维内积并把 $\sum _ {f=1}^{k}$ 提至最外层：
  $\displaystyle = \frac{1}{2}\sum _ {f=1}^{k}\left[\sum _ {i=1}^{n}\sum _ {j=1}^{n}(v _ {i,f}x _ i)(v _ {j,f}x _ j) - \sum _ {i=1}^{n} v _ {i,f}^2 x _ i^2\right]$
- 因 $(v _ {i,f}x _ i)$ 与 $j$ 无关，拆分双求和得完全平方：
  $\displaystyle = \frac{1}{2}\sum _ {f=1}^{k}\left[\left(\sum _ {i=1}^{n} v _ {i,f} x _ i\right)^2 - \sum _ {i=1}^{n} v _ {i,f}^2 x _ i^2\right]$
- 仅遍历单样本 $m$ 个非零特征，前向复杂度 $\mathcal{O}(km)$ ；反向传播因缓存了公共和 $S _ f = \sum _ j v _ {j,f}x _ j$ ，单参数梯度 $\frac{\partial y}{\partial v _ {i,f}} = x _ i S _ f - v _ {i,f}x _ i^2$ 仅需 $\mathcal{O}(1)$ 。

**2. 为什么 `FFM` 无法沿用？**
`FFM` 的内积为 $\langle \mathbf{v} _ {i, F(j)}, \mathbf{v} _ {j, F(i)} \rangle$ ，第一个因子的下标依赖内层循环变量 $j$ 所属的特征域 $F(j)$ ，对 $j$ 求和时不再是独立公因式，无法提取到 $\sum _ j$ 之外，复杂度退回 $\mathcal{O}(km^2)$ ，且参数量膨胀 $F$ 倍。

</details>

---

### 题 2：【大厂面试高频】`Wide & Deep` 为什么要给 Wide 侧配 `FTRL`、Deep 侧配 `AdaGrad/Adam`？`DeepFM` 共享底层 Embedding 有什么收益与局限？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. `Wide & Deep` 混搭双优化器的原因（及全用 `Adam` 的线上事故）**：
- **Wide 侧**输入是几十亿维超高维稀疏笛卡尔积 ID，九成以上是偶发噪声。带 $L _ 1$ 正则的 `FTRL` 能将低频噪声权重精确截断为数学上的 **`0.0`**，上线导出字典时直接剔除，省下 80%～95% 内存；
- 若给 Wide 侧改用 **`Adam`**，动量惯性会把亿级噪声涂抹成 `-2.4e-7` 等非零微小浮点数，无法剔除，导致线上模型体积暴涨引发 **OOM 内存爆炸** 与长尾噪声过拟合；
- 反之 **Deep 侧**是稠密连续矩阵，若用强截断的 `FTRL` 会造成隐层神经元大片归零死亡。

**2. `DeepFM` 共享底层 Embedding 的收益与隐性局限**：
- **三大收益**：免去手工交叉与两阶段预训练（支持在线实时流式学习）；百亿级 Embedding 表存储与查表延迟减半；低阶 `FM` 短路径梯度与高阶 `DNN` 梯度同源互哺、加速收敛。
- **隐性局限**：`FM` 两两内积强制要求全部特征域 Embedding 维度 $k$ 完全相等，基数悬殊时（如性别 vs 亿级商品 ID）会导致小域过拟合或大域欠拟合。工程上可通过变长 Embedding 加轻量线性投影层对齐，或直接升级至无需等维的 `DCN v2`。

</details>

---

### 题 3：【大厂高频手证】证明 `DCN v1` 输出只是初始向量 `x₀` 的标量倍，并说明 `DCN v2` 如何解决以及为何做低秩分解？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**1. `DCN v1` 秩-1 标量倍坍缩证明（** $\mathbf{b} _ l = \mathbf{0}$ ）：
- $l=0$ ： $\mathbf{x} _ 1 = \mathbf{x} _ 0(\mathbf{x} _ 0^\top \mathbf{w} _ 0) + \mathbf{x} _ 0 = (1 + \mathbf{x} _ 0^\top \mathbf{w} _ 0)\mathbf{x} _ 0 = c _ 1(\mathbf{x} _ 0)\mathbf{x} _ 0$ ；
- 设 $\mathbf{x} _ l = c _ l(\mathbf{x} _ 0)\mathbf{x} _ 0$ ，则 $\mathbf{x} _ {l+1} = \mathbf{x} _ 0(c _ l \mathbf{x} _ 0)^\top \mathbf{w} _ l + c _ l \mathbf{x} _ 0 = c _ l(1 + \mathbf{x} _ 0^\top \mathbf{w} _ l)\mathbf{x} _ 0$ 。
- 由归纳法知任意层输出恒共线于 $\mathbf{x} _ 0$ 。**面试进阶追问**：就算加上非零偏置 $\mathbf{b} _ l$ ，展开后 $\mathbf{b} _ l^\top \mathbf{w} _ m$ 仍是标量，最终 $\mathbf{x} _ L = \tilde{c} _ L(\mathbf{x} _ 0)\mathbf{x} _ 0 + \sum _ {l=0}^{L-1} \mathbf{b} _ l$ ，动态交叉项依然 100% 锁死在 $\mathbf{x} _ 0$ 一维射线上！

**2. `DCN v2` 破局与低秩分解**：
- 用权重矩阵 $\mathbf{W} _ l \in \mathbb{R}^{d \times d}$ 替代列向量，改为逐元素哈达玛积 $\mathbf{x} _ {l+1} = \mathbf{x} _ 0 \odot (\mathbf{W} _ l \mathbf{x} _ l + \mathbf{b} _ l) + \mathbf{x} _ l$ ，释放每个维度的独立调制自由度；
- 因 $\mathbf{W} _ l$ 在大维拼接（ $d=1024$ ）下复杂度达 $\mathcal{O}(d^2)$ 且奇异值谱高度低秩，拆成 $K$ 个低秩专家 $\mathbf{U} _ l^{(k)} g(\mathbf{V} _ l^{(k)\top}\mathbf{x} _ l)$ ，严格按**右结合先降维再升维**计算，将参数量与乘加耗时骤降至 $\mathcal{O}(2Kdr)$ （约省 75% 算力）。

</details>

---

### 题 4：【基础辨析与高频追问】既然 `MLP` 有万能近似定理，精排为什么不能删掉 `FM`/`DCN v2`、把算力全拿去加宽 `MLP`？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

**一句话结论**：万能近似定理只保证“理论上存在解”，不保证“在 20～45 ms 有限算力预算下能高效学出解”。

**三大核心理由**：
1. **算子归纳偏置错配**：推荐交叉的核心是**乘法与逻辑与（点积）**，而 `ReLU MLP` 本质是加性超平面拼凑出的分段线性折线，用折线硬拼光滑乘法马鞍面需要消耗数十倍冗余神经元；
2. **线上算力性价比碾压**：工业消融实验反复证实，将纯 `MLP` 宽度翻倍甚至翻四倍带来的 `AUC`/`LogLoss` 收益，远不如挂载一个极轻量的低秩 `DCN v2` 显式交叉模块；
3. **分布外泛化脆弱**：面对大促热点等连续特征数值漂移，`ReLU` 折线在训练区间外只能做线性延伸，而显式乘法算子天然保持乘性缩放关系，外推更稳健。因此工业最佳实践始终是 **“显式低秩乘法交叉（`DCN v2`）+ 隐式非线性抽象（`MLP`）”双剑合璧**。

</details>

---

> ⬅️ 上一章：[第 07 章：承上启下的算力咽喉 —— 粗排架构演进（双塔到 COLD）与知识蒸馏](./第07章-粗排架构演进COLD与知识蒸馏.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md)
