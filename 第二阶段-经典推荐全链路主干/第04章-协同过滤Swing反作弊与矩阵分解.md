> ⬅️ 上一章：[第 03 章：离线评估指标全解与线上正交分层 A/B 实验体系](../第一阶段-认知底座与评估体系/第03章-离线评估指标与线上AB实验.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 05 章：召回第二站 —— 序列与图视角下的向量表征（Item2Vec、Airbnb 与阿里 EGES）](./第05章-序列与图向量召回-Item2Vec与Airbnb与EGES.md)

# 第 04 章：召回第一站 —— 协同过滤、Swing 二部图反作弊与矩阵分解

在前三章中，我们搭建了搜广推系统的全局认知：明确了百毫秒四级漏斗的算力分工，梳理了日志特征与样本构造流程，并掌握了离线排序指标（如 `AUC`、`GAUC`）与线上正交分层 A/B 实验体系。从本章起，我们将顺着真实线上请求在工业漏斗中的流向，正式进入最前端的咽喉关卡——**召回层**。

召回层面临着极为严苛的工程约束：面对千万乃至数亿规模的全量候选库，线上单次召回的耗时预算通常仅有 **10 至 20 毫秒**，却必须从中筛选出数百到数千个高潜候选物品送往粗排与精排。这意味着召回阶段绝无可能将用户与一亿个候选物品逐一拼接复杂交叉特征再运行深度神经网络，而必须在**离线预计算索引**与**线上极简检索**之间取得平衡。

值得玩味的是，即便完全不分析文章词句、也不解析视频画面，仅仅依靠海量用户留下的历史点击与购买轨迹，召回算法就在现实业务痛点的倒逼下，走出了一条环环相扣的四步演进主线：

```mermaid
flowchart LR
    A["1. 朴素群体共现<br/>UserCF 与 ItemCF<br/>基于邻域重叠统计"] -->|"痛点：热门黑洞虹吸<br/>代购刷屏与团伙刷单"| B["2. 拓扑降噪与反作弊<br/>ItemCF-IUF 与阿里 Swing<br/>加 Surprise 互补推荐"]
    B -->|"痛点：99.99% 交互稀疏<br/>零共现物品相似度恒为 0"| C["3. 低秩隐空间泛化<br/>FunkSVD 与 BiasSVD<br/>稠密隐向量内积重构"]
    C -->|"痛点：缺乏显式星级评分<br/>未点击≠讨厌，填 0 误杀"| D["4. 隐式反馈成对排序<br/>BPR 贝叶斯个性化排序<br/>拉近正样本、推远负样本"]
```

本章将沿着这条因果脉络，逐一拆解每代方法所面对的前代痛点、核心直觉、严谨数学推导、小数字手算过程以及线上落地的工程边界，看清召回技术如何从朴素的倒排查表一步步迈入稠密向量（`Embedding`）检索时代。

---

## 4.1 协同过滤的双生花：UserCF 与 ItemCF 深度对比与工业选型


<p align="center">
  <img src="../assets/illustrations/usercf_vs_itemcf.jpg" alt="图 4-1a：基于用户的协同过滤（UserCF）与基于物品的协同过滤（ItemCF）双范式对比插图" width="88%"/>
</p>
<p align="center"><sub>图 4-1a：基于用户的协同过滤（UserCF：找相似品味邻居推荐新物品）与基于物品的协同过滤（ItemCF：基于群体共现矩阵做关联推荐）对比图解</sub></p>

### 4.1.1 朴素起点与核心直觉

早期互联网平台面临的首要难题是内容理解成本高昂：电影的叙事风格、服饰的版型质感很难用几个人工标签概括。**协同过滤**（`CF`）绕开了对物品内容本身的解析，纯粹依靠全网用户群体的历史行为重合规律来筛选信息。

设全量用户集合为 $\mathcal{U}$ ，全量物品集合为 $\mathcal{I}$ 。对任意用户 $u \in \mathcal{U}$ ，记其历史正向交互（点击、完播、收藏、购买）过的物品集合为 $I _ u$ ；对称地，对任意物品 $i \in \mathcal{I}$ ，记交互过它的用户集合为 $U _ i$ 。由此自然分化出两条对称路线：

1. **基于用户的协同过滤（`UserCF`）**：核心直觉是历史品味相近的人，未来兴趣也趋同。先在全网找出与目标用户 $u$ 历史交互高度重合的 $K$ 个近邻用户，再把这群邻居交互过、而用户 $u$ 尚未接触的物品按邻居相似度加权推荐给他。
2. **基于物品的协同过滤（`ItemCF`）**：核心直觉是总被同一批人先后消费的物品，内在属性高度关联。离线提前统计物品间的共现规律（如买过《三体 1》的人常买《三体 2》），构建物品对物品（`I2I`）的相似倒排表；线上根据用户 $u$ 最近交互的种子物品查表召回相似候选。

### 4.1.2 数学公式、物理含义与倒排加速

在点击或购买为主的隐式反馈场景（交互指示值 $r _ {u,i} = 1$ ）中，工业界最常用的是**余弦相似度**。

#### 1. UserCF 相似度与打分公式

将每个用户看作长度为 $|\mathcal{I}|$ 的二值交互向量，用户 $u$ 与 $v$ 的余弦相似度为：

$$
w_{uv} = \frac{|I_u \cap I_v|}{\sqrt{|I_u| \cdot |I_v|}}
$$

其中分子 $|I _ u \cap I _ v|$ 是两人共同交互过的物品数；分母 $\sqrt{|I _ u| \cdot |I _ v|}$ 是两人各自交互总数的几何平均（即二值向量的 $L _ 2$ 模长之积），用于消除用户活跃度差异，防止重度活跃用户仅凭点击基数大就成为所有人的近邻。取用户 $u$ 最相似的前 $K$ 个近邻组成集合 $\mathcal{S}(u, K)$ ，对未交互候选物品 $j \notin I _ u$ 的预测兴趣分为：

$$
\hat{r}_{u, j}^{\text{UserCF}} = \sum_{v \in \mathcal{S}(u, K) \cap U_j} w_{uv} \cdot r_{v, j}
$$

式中 $r _ {v, j}$ 为近邻 $v$ 对物品 $j$ 的交互权重（可统一取 1，也可按点击、收藏、购买分级赋权）。

#### 2. ItemCF 相似度与触发聚合公式

对称地，将每个物品看作长度为 $|\mathcal{U}|$ 的用户二值向量，物品 $i$ 与 $j$ 的余弦相似度为：

$$
w_{ij} = \frac{|U_i \cap U_j|}{\sqrt{|U_i| \cdot |U_j|}}
$$

分母 $\sqrt{|U _ i| \cdot |U _ j|}$ 至关重要：假如一本小众机器学习专著（共 100 人买）有 60 名买家顺手买过全网 1000 万人买过的日用抽纸，另有 40 名买家买过深度学习教材（共 90 人买）。若只看分子共现人数，抽纸（60）会压过深度学习教材（40）；除以分母归一化后，抽纸得分骤降至 $\frac{60}{\sqrt{100 \times 10^7}} \approx 0.0019$ ，而深度学习教材高达 $\frac{40}{\sqrt{100 \times 90}} \approx 0.4216$ ，有效剥离了爆款基数带来的偶然共现水分。

线上服务时，取目标用户最近交互的种子物品集 $I _ u^{\text{recent}}$ （工程上称为 `Trigger` 列表），从 `I2I` 表中查出每个种子最相似的 Top- $K$ 候选并加权汇总：

$$
\hat{r}_{u, j}^{\text{ItemCF}} = \sum_{i \in I_u^{\text{recent}} \cap \mathcal{S}(j, K)} w_{ij} \cdot r_{u, i}
$$

其中 $r _ {u,i}$ 常融合行为深度与时间衰减（如刚点击的种子权重为 1.0，三天前点击的衰减为 0.3）。

> [!NOTE]
> **显式评分中心化与离线倒排加速**
> 1. 若场景具备 1～5 星显式评分，常改用**皮尔逊相关系数**，先减去用户均分 $\bar{r} _ u$ 或物品均分 $\bar{r} _ i$ 再算余弦，以消除不同用户打分宽严不一的偏差。
> 2. 离线计算 $w _ {ij}$ 时绝不能以 $\mathcal{O}(|\mathcal{I}|^2 \cdot |\mathcal{U}|)$ 暴力枚举所有物品对。工程上先按用户聚合出个人交互列表，仅对同一用户列表内的物品两两配对累加共现矩阵 $C[i][j]$ 。设总交互边数为 $R$ 、人均交互数为 $\bar{m}$ ，复杂度即降至 $\mathcal{O}(R \cdot \bar{m})$ ，天然跳过海量零共现物品对。

### 4.1.3 手算算例：迷你日志算透 ItemCF 与 UserCF

设 4 名用户对 4 件运动商品（ $A$ 球拍、 $B$ 羽毛球、 $C$ 手胶、 $D$ 篮球）的购买记录如下（交互权重 $r=1$ ），目标是为**用户丙**推荐未购商品：

| 用户 | 历史购买集合 $I _ u$ | 数量 $\lvert I _ u \rvert$ |
| :--- | :--- | :---: |
| **甲** | $\lbrace A, B, C \rbrace$ | 3 |
| **乙** | $\lbrace A, B, D \rbrace$ | 3 |
| **丙（目标）** | $\lbrace A, C \rbrace$ | 2 |
| **丁** | $\lbrace B, D \rbrace$ | 2 |

1. **`ItemCF` 手算**：
   - 物品受众规模： $U _ A=\lbrace \text{甲,乙,丙} \rbrace(3)$ ， $U _ B=\lbrace \text{甲,乙,丁} \rbrace(3)$ ， $U _ C=\lbrace \text{甲,丙} \rbrace(2)$ ， $U _ D=\lbrace \text{乙,丁} \rbrace(2)$ 。
   - 两两物品余弦相似度： $w _ {AB} = \frac{2}{\sqrt{3 \times 3}} \approx 0.667$ ； $w _ {AC} = \frac{2}{\sqrt{3 \times 2}} \approx 0.816$ ； $w _ {AD} = \frac{1}{\sqrt{3 \times 2}} \approx 0.408$ ； $w _ {BC} = \frac{1}{\sqrt{3 \times 2}} \approx 0.408$ ； $w _ {BD} = \frac{2}{\sqrt{3 \times 2}} \approx 0.816$ ； $w _ {CD} = 0$ 。
   - 用户丙已购 $\lbrace A, C \rbrace$ ，对未购候选 $\lbrace B, D \rbrace$ 汇总打分：
     $\hat{r} _ {\text{丙}, B}^{\text{ItemCF}} = w _ {AB} + w _ {CB} \approx 0.667 + 0.408 = \mathbf{1.075}$ ； $\hat{r} _ {\text{丙}, D}^{\text{ItemCF}} = w _ {AD} + w _ {CD} \approx 0.408 + 0 = \mathbf{0.408}$ 。故优先向丙推荐 $B$ **（羽毛球）**。
2. **`UserCF` 对照**：
   - 丙与其余用户相似度： $w _ {\text{丙,甲}} = \frac{2}{\sqrt{2 \times 3}} \approx 0.816$ ， $w _ {\text{丙,乙}} = \frac{1}{\sqrt{2 \times 3}} \approx 0.408$ ， $w _ {\text{丙,丁}} = 0$ 。
   - 候选打分： $\hat{r} _ {\text{丙}, B}^{\text{UserCF}} = 0.816 + 0.408 = \mathbf{1.224}$ ， $\hat{r} _ {\text{丙}, D}^{\text{UserCF}} = \mathbf{0.408}$ ，同样首选 $B$ 。小数据上两者结果一致，但在亿级工业流量下工程特性差异悬殊。

### 4.1.4 五大维度对比：为何电商短视频主力用 ItemCF 而新闻热榜常用 UserCF？

| 对比维度 | `ItemCF`（电商、长短视频、音乐图书主力） | `UserCF`（突发新闻、实时社区热榜适用） |
| :--- | :--- | :--- |
| **1. 用户/物品量级比** | 电商核心动销商品池（百万至千万级）远小于数亿用户量；即便视频库庞大，也可按有效周期截断并仅存 Top-100 近邻，存储可控 | 国民级平台用户达 $10^8 \sim 10^9$ ，维护亿级用户两两近邻矩阵的内存与分布式洗牌代价极高 |
| **2. 矩阵更新频率** | **低频稳固**：物品间客观关联恒定（球拍配羽毛球不随日期突变），离线天级（T+1）更新一次 `I2I` 表即可稳定服务 | **高频易变**：用户兴趣随场景剧烈漂移，离线算出的相似邻居半天后可能已不在同一兴趣频道 |
| **3. 线上实时响应速度** | **毫秒级反馈**：采用 `实时 Trigger + 离线静态 I2I 表`，刚点完球拍 0.1 秒后下次刷新查 Redis 即可推出羽毛球 | **实时反馈滞后**：用户产生新点击后，10 毫秒预算内根本无法重算其与数亿用户的相似度以刷新邻居 |
| **4. 推荐可解释性** | **直观具象**：天然支持“因你买过咖啡机，推荐意式咖啡豆”，显著提升转化信任感 | **抽象模糊**：只能归因为相似陌生人也看过，用户体感弱 |
| **5. 多样化探索度** | **精而偏窄**：围绕个人历史单品向外扩一跳，精准但易陷入同类信息茧房 | **具备破圈惊喜感**：只要同圈层活跃读者刚去围观了某新话题，即便与个人历史老物品零共现也能扩散过来 |

在突发新闻资讯流中，单篇热点报道的寿命往往不足数小时，新稿件每分钟大量涌现，`ItemCF` 的 T+1 离线表既追不上分钟级新文，老文章共现也迅速作废；此时借助局部敏感哈希分桶加速的 `UserCF`，只要同圈层先锋读者刚点击了最新突发报道，系统无需等待单品共现积累即可将其迅速推送给圈层内其他读者。

### 4.1.5 热门黑洞与活跃刷屏污染：ItemCF-IUF 与不对称归一化

朴素 `ItemCF` 上线后会立刻遭遇两大工业顽疾：
1. **活跃用户刷屏污染**：职业代购号、企业集中采购号或爬虫脚本单账号交互数千件跨品类商品。一个买过 2000 件商品的账号会向共现表一次性倾倒 $\binom{2000}{2} \approx 200$ 万对随机虚假共现边，严重污染冷门物品关系。
2. **热门黑洞（哈利波特效应）**：国民爆款商品或热门视频的受众基数 $|U _ j|$ 极大，几乎与任何冷门商品都有大量重叠买家。标准余弦分母中的 $|U _ j|^{0.5}$ 惩罚过轻，导致所有冷门物品算出的相似榜首全被全站大热门垄断。

工业界通过三项改良予以根治：一是在分子引入**用户活跃度对数惩罚（`IUF`）** $\frac{1}{\ln(1 + |I _ u|)}$ ，压低杂食大户的投票权重（并对超限异常号直接硬截断剔除）；二是在分母采用**不对称流行度归一化** $|U _ i|^{1-\beta}|U _ j|^\beta$ ，取 $\beta \in (0.5, 0.8]$ 专门加大对热门候选物品 $j$ 的幂次打压；三是对每个种子物品 $i$ 的相似列表做**行内最大值归一化**以对齐不同类目的相似度量纲：

$$
w_{ij}^{\text{IUF}} = \frac{\sum_{u \in U_i \cap U_j} \frac{1}{\ln(1 + |I_u|)}}{|U_i|^{1 - \beta} \cdot |U_j|^{\beta}}, \qquad \tilde{w}_{ij} = \frac{w_{ij}^{\text{IUF}}}{\max_{k \neq i} w_{ik}^{\text{IUF}}}
$$

---

## 4.2 阿里 Swing 算法：用二部图结构天然免疫刷单与同质小圈子


### 4.2.1 前代痛点：为什么传统共现与 IUF 挡不住黑产团伙与羊毛党？

`ItemCF-IUF` 能治住单账号狂刷上万单的代购号，却在两类群体性噪声面前彻底失效：
- **黑产团伙分布式刷单**：刷单工作室操控 300 个真人养号，每个账号每月只接单购买 15 件互不相干的推广商品。由于单号交互量 $|I _ u| = 15$ 与普通买家完全一致，`IUF` 惩罚 $\frac{1}{\ln(1+15)}$ 毫无察觉，这 300 次协同购买足以把劣质刷单品直接顶上热门商品的召回榜首。
- **同质小圈子与羊毛党拼单**：同一高校宿舍拼单群或领券薅羊毛群的百名群友，跟着群链接一窝蜂买下相同的 8 件凑单日用品，同样会在毫无内在关联的商品间制造虚高共现。

症结在于传统 `CF` 始终停留在**单用户独立计数**，从未检查过共同购买 $(i, j)$ 的那批用户彼此之间是否早就是高度捆绑的同质群体。

### 4.2.2 核心直觉：二部图 4-环（秋千结构）与证据独立性

阿里巴巴淘系团队在 KDD 2020 公开的核心召回算法 **`Swing`**，将视角升级到了**用户-物品交互二部图**的子图拓扑结构上。当一对用户 $(u, v)$ 都交互过一对物品 $(i, j)$ 时，四个节点 $(u, i, v, j)$ 与四条边就在二部图上围成一个闭合的 **4-环**——上方两个用户如同横梁挂点，下方物品如同悬挂摆动的秋千，故名 `Swing`。

<p align="center"><img src="../assets/stage2/ch04-swing-bipartite.svg" alt="阿里 Swing 二部图反作弊与秋千结构降权机制对比" width="92%"/></p>
<p align="center"><sub>图 4-1：阿里 Swing 二部图秋千降权机制 —— 左侧同质刷单用户共购 8 件商品使分母膨胀、权重重度衰减；右侧背景迥异的独立用户仅在 (i, j) 交汇，获得 3 倍高置信度权重</sub></p>

如图 4-1 所示，`Swing` 的核心洞察在于检验每一架秋千背后两个用户的**历史总交集** $|I _ u \cap I _ v|$ ：
- 若用户对 $(u _ 1, u _ 2)$ 平时共同交互了 8 件商品（左图重叠了 8 架秋千），说明两人属于刷单团伙或高度同质小圈子，他们同时买下 $(i, j)$ 缺乏特异性，投票权重必须重度衰减；
- 若数码极客 $u _ 3$ 与露营爱好者 $u _ 4$ 平时购买记录毫无交集，唯独在物品 $(i, j)$ 上产生唯一交汇（右图 $|I _ {u _ 3} \cap I _ {u _ 4}| = 2$ ），两个独立信息源不约而同指向 $(i, j)$ ，证明两件物品存在硬核真实关联，应赋予高置信权重。

### 4.2.3 Swing 完整公式与 3 用户手算对比

叠加分母平滑常数 $\alpha > 0$ （常取 $\alpha = 1$ ）与单用户活跃度防抖权重 $w _ u = \frac{1}{\sqrt{|I _ u|}}$ ，工业级 `Swing` 公式为：

$$
s_{\text{Swing}}(i, j) = \sum_{u \in U_i \cap U_j} \sum_{{v \in U_i \cap U_j ,\;  v \neq u}} w_u \cdot w_v \cdot \frac{1}{\alpha + |I_u \cap I_v|}, \qquad w_u = \frac{1}{\sqrt{|I_u|}}
$$

注意当共同用户数 $|U _ i \cap U _ j| < 2$ 时无法构成用户对，得分直接为 0，天然滤除了孤立偶然点击。

> [!TIP]
> **有序对与无序对求和说明**
> 公式按 $u \neq v$ 双重求和时，每对无序用户 $\lbrace u, v \rbrace$ 会以 $(u,v)$ 和 $(v,u)$ 计入两次；部分工程代码按无序对 $u < v$ 只累加一次以省去一半算力。两者仅相差常数倍 2，对物品相似排序完全等价。

#### 手算对比：3 名用户记录看清 ItemCF 与 Swing 差距

设 3 名买家的购买清单为：
- 水军号 $A$ ： $\lbrace i, j, k _ 1, k _ 2, k _ 3 \rbrace$ （ $|I _ A| = 5$ ）；
- 水军号 $B$ ： $\lbrace i, j, k _ 1, k _ 2, k _ 3 \rbrace$ （ $|I _ B| = 5$ ，与 $A$ 完全捆绑）；
- 独立买家 $C$ ： $\lbrace i, j \rbrace$ （ $|I _ C| = 2$ ，与 $A, B$ 无其他交集；陪刷品 $k _ 1 \sim k _ 3$ 无其他人买）。

对比种子物品 $i$ 与**真搭档** $j$ 及**陪刷品** $k _ 1$ 的关联分：
1. **普通 `ItemCF`**： $|U _ i|=3, |U _ j|=3, |U _ {k _ 1}|=2$ 。
   $w _ {\text{ItemCF}}(i, j) = \frac{3}{\sqrt{3 \times 3}} = \mathbf{1.000}$ ，而陪刷品 $w _ {\text{ItemCF}}(i, k _ 1) = \frac{2}{\sqrt{3 \times 2}} \approx \mathbf{0.816}$ ，真假分值仅差 1.23 倍，陪刷品极易混入前排。
2. **阿里 `Swing`**（取 $\alpha = 1$ ，按无序对 $u < v$ 累加）：
   - **基础版（暂取** $w _ u = 1$ ）： $(i, k _ 1)$ 仅有共同用户对 $(A, B)$ ，交集 $|I _ A \cap I _ B| = 5$ ，得 $s(i, k _ 1) = \frac{1}{1+5} = \frac{1}{6} \approx \mathbf{0.167}$ ； $(i, j)$ 拥有 $(A,B), (A,C), (B,C)$ 三对共同用户，交集分别为 $5, 2, 2$ ，得 $s(i, j) = \frac{1}{1+5} + \frac{1}{1+2} + \frac{1}{1+2} = \frac{5}{6} \approx \mathbf{0.833}$ ，信噪比瞬间拉大到 **5.0 倍**！
   - **完整加权版（代入** $w _ A=w _ B=\frac{1}{\sqrt{5}}, w _ C=\frac{1}{\sqrt{2}}$ ）： $s _ {\text{Swing}}(i, k _ 1) = \frac{1}{5} \times \frac{1}{6} \approx \mathbf{0.033}$ ； $s _ {\text{Swing}}(i, j) = \frac{1}{30} + 2 \times \frac{1}{\sqrt{10}} \times \frac{1}{3} \approx \mathbf{0.244}$ ，信噪比进一步扩大至 **7.4 倍**。

### 4.2.4 阿里 Surprise 算法：从替代品走向跨类目互补品

`Swing` 擅长挖掘同类**替代品**（看红 T 恤推黑 T 恤），但用户一旦付款买下一部新手机，此刻再推十部手机只会招致反感，用户急需的是手机壳、钢化膜与充电器等跨类目**互补品**。阿里在同篇论文提出的 **`Surprise` 算法**从三个层面结合类目异质性、购买先后时序与时间衰减破解了互补推荐难题：

```mermaid
flowchart TD
    S1["1. 类目层异质筛选<br/>统计先买类目 c_i 后买 c_j 的条件概率<br/>按最大相对落点自适应截断无关类目"] --> S2["2. 单品层时序衰减打分 s₁(i, j)<br/>严格要求 j 属互补类目且购买时间 t_uj > t_ui<br/>按购买时间差施加衰减惩罚"]
    S3["3. Swing 图聚类平滑 s₂(i, j)<br/>在数十亿商品 Swing 图上运行标签传播聚类 LPA<br/>聚合簇间互补分 s₁(L(i), L(j)) 克服单品共购稀疏"] --> S4["线性融合输出<br/>s_Surprise(i, j) = ω · s₁(i, j) + (1 - ω) · s₂(i, j)"]
    S2 --> S4
```

1. **类目异质筛选**：统计订单中先买类目 $c _ i$ 后买类目 $c _ j$ 的条件概率 $\theta _ {c _ i, c _ j} = \frac{N(c _ i \to c _ j)}{N(c _ j)}$ ，降序排列后在相邻概率降幅最大的拐点（最大相对落点）自适应截断（如手机仅保留壳、膜、线前 3 个类目，T 恤可保留裤、鞋、帽等前 8 个类目）。
2. **购买先后顺序与时间衰减**：仅当 $j$ 属于 $i$ 的互补类目且**购买时间严格满足** $t _ {uj} > t _ {ui}$ （先买主机后买配件，禁止反向推荐）时计入分子，并对时间间隔施加倒数衰减（或指数衰减 $e^{-\gamma(t _ {uj} - t _ {ui})}$ ）：

$$
s_1(i, j) = \frac{\sum_{u \in U_i \cap U_j,\; t_{uj} > t_{ui}} \frac{1}{1 + |t_{ui} - t_{uj}|}}{|U_i| \cdot |U_j|}
$$

3. **图聚类克服单品稀疏**：在 `Swing` 相似图上运行高速**标签传播聚类（`LPA`）**，十余分钟即可将数十亿商品聚合成同款簇 $L(i)$ ，计算簇间互补分 $s _ 2(i,j) = s _ 1\big(L(i), L(j)\big)$ 并与单品分加权融合 $s(i,j) = \omega s _ 1(i,j) + (1-\omega) s _ 2(i,j)$ 。

> [!WARNING]
> **Swing 离线分布式倾斜与用户截断**
> 爆款物品的 $|U _ i|$ 可达百万级，两两配对用户复杂度 $\mathcal{O}(|U _ i|^2)$ 极易导致 Spark 任务严重数据倾斜卡死。工业落地的必备策略是：前置过滤 $|I _ u|$ 超限的异常爬虫号，并对每个物品的购买用户列表做**最近交互定长采样截断**（如单品最多保留最近 500～1000 名用户参与秋千配对）。

---

## 4.3 矩阵分解（FunkSVD / BiasSVD）：跨越零共现鸿沟的隐向量泛化


### 4.3.1 前代痛点：零共现死角

无论是 `ItemCF` 还是 `Swing`，都依赖显式邻域共现统计：只要两件长尾商品从未被同一个人同时点过（ $|U _ i \cap U _ j| = 0$ ），它们的相似度就永远是 0。在稀疏度超过 99.99% 的亿级交互矩阵中，买过《三体精装版》的人几乎不会再买《三体平装版》，大量品味高度契合的长尾内容因缺乏直接一跳共现而彻底失联。

### 4.3.2 低秩隐空间投影与传统 SVD 的禁区

2006 年 Netflix 大赛中崭露头角的 **`FunkSVD`** 提出了**低秩矩阵分解**思想：支配海量交互的底层品味因子其实只有 $d$ 个潜在维度（通常 $d = 32 \sim 128 \ll m, n$ ，如科幻硬核度、喜剧轻松度等）。为每个用户 $u$ 学习稠密隐向量 $\mathbf{p} _ u \in \mathbb{R}^d$ ，为每个物品 $i$ 学习稠密隐向量 $\mathbf{q} _ i \in \mathbb{R}^d$ ，直接用内积 $\hat{r} _ {ui} = \mathbf{p} _ u^\top \mathbf{q} _ i$ 预测匹配强度。

<p align="center"><img src="../assets/stage2/ch04-mf-bpr-space.svg" alt="矩阵分解低秩隐空间泛化与 BPR 成对排序梯度直觉" width="92%"/></p>
<p align="center"><sub>图 4-2：左：低秩矩阵分解将稀疏交互表映射为稠密矩阵 P 与 Q，借桥梁物品跨越零共现死角；右：BPR 成对损失在隐空间中自适应拉近正样本、推远负样本</sub></p>

如图 4-2 左侧所示，即便物品 $i _ 1$ 与 $i _ 2$ 从未共现，只要点击 $i _ 1$ 的用户群 $\lbrace u _ 1, u _ 3 \rbrace$ 与点击 $i _ 2$ 的用户群 $\lbrace u _ 2, u _ 4 \rbrace$ 都高频点击过桥梁物品 $\lbrace i _ 3, i _ 4 \rbrace$ ，梯度优化就会将 $\mathbf{q} _ {i _ 1}$ 与 $\mathbf{q} _ {i _ 2}$ 牵引至相近的隐空间坐标，使内积 $\mathbf{p} _ {u _ 1}^\top \mathbf{q} _ {i _ 2} = 0.70$ 成功泛化召回。

> [!IMPORTANT]
> **为什么绝不能把空白格填 0 后直接调用线性代数传统 SVD？**
> 1. **物理语义扭曲**：空白格代表尚未曝光，填 0 会把 99.99% 的未见潜在好内容全部当成“用户看后打了 0 分的厌恶品”去拟合，彻底带偏分解方向；
> 2. **时空复杂度爆炸**：稀疏表填 0 后变成十万亿级稠密巨阵，内存与三次方级 SVD 分解算力直接崩溃。`FunkSVD` 的核心突破正是**跳过所有缺失格，仅在已知观测交互集** $\mathcal{K}$ **上通过梯度下降求解**。

### 4.3.3 BiasSVD 公式、单步 SGD 推导与手算算例

真实评分混杂着大量与个性化无关的固有基线偏差（苛刻用户打分普遍偏低、高口碑神作普遍偏高）。Koren 提出的 **`BiasSVD`** 显式剥离出全局均值 $\mu$ 、用户宽严偏置 $b _ u$ 与物品热度口碑偏置 $b _ i$ ，让内积 $\mathbf{p} _ u^\top \mathbf{q} _ i$ 专注于拟合纯粹的个性化残差：

$$
\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i
$$

$$
\mathcal{L}_{\text{BiasSVD}} = \frac{1}{2} \sum_{(u, i) \in \mathcal{K}} \left( r_{ui} - \mu - b_u - b_i - \mathbf{p}_u^\top \mathbf{q}_i \right)^2 + \frac{\lambda}{2} \sum_{(u, i) \in \mathcal{K}} \left( b_u^2 + b_i^2 + \|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2 \right)
$$

（若遇 0 交互新用户，此时 $b _ u=0, \mathbf{p} _ u=\mathbf{0}$ ，模型平滑退化为按物品口碑榜 $\mu + b _ i$ 稳健兜底；若固定 $\mu=b _ u=b _ i=0$ 则退化为 `FunkSVD`）。

对单条观测样本 $(u, i) \in \mathcal{K}$ ，记预测残差 $e _ {ui} = r _ {ui} - \hat{r} _ {ui}$ ，求偏导得 $\frac{\partial \ell _ {ui}}{\partial b _ u} = -e _ {ui} + \lambda b _ u$ ， $\frac{\partial \ell _ {ui}}{\partial \mathbf{p} _ u} = -e _ {ui}\mathbf{q} _ i + \lambda \mathbf{p} _ u$ （ $b _ i, \mathbf{q} _ i$ 对称）。设学习率为 $\eta$ ，沿负梯度方向的单步随机梯度下降（`SGD`）同步更新规则为：

$$
\begin{aligned}
b_u &\leftarrow b_u + \eta \left( e_{ui} - \lambda b_u \right), \qquad & b_i &\leftarrow b_i + \eta \left( e_{ui} - \lambda b_i \right) \\
\mathbf{p}_u &\leftarrow \mathbf{p}_u + \eta \left( e_{ui}\,\mathbf{q}_i - \lambda \mathbf{p}_u \right), \qquad & \mathbf{q}_i &\leftarrow \mathbf{q}_i + \eta \left( e_{ui}\,\mathbf{p}_u - \lambda \mathbf{q}_i \right)
\end{aligned}
$$

#### 手算算例

设 $d=2, \mu=3.0, \eta=0.1, \lambda=0.1$ ，当前 $b _ u=-0.3, b _ i=0.5, \mathbf{p} _ u=[1.0, 0.4]^\top, \mathbf{q} _ i=[0.5, 1.0]^\top$ ，真实打分 $r _ {ui}=4.5$ ：
1. 当前预测分 $\hat{r} _ {ui} = 3.0 - 0.3 + 0.5 + (1.0\times 0.5 + 0.4\times 1.0) = \mathbf{4.1}$ ，残差 $e _ {ui} = 4.5 - 4.1 = \mathbf{0.4}$ 。
2. 单步同步更新： $b _ u^{\text{new}} = -0.3 + 0.1(0.4 + 0.03) = \mathbf{-0.257}$ ； $b _ i^{\text{new}} = 0.5 + 0.1(0.4 - 0.05) = \mathbf{0.535}$ ；
   $\mathbf{p} _ u^{\text{new}} = [1.0, 0.4]^\top + 0.1([0.2, 0.4]^\top - [0.1, 0.04]^\top) = \mathbf{[1.010, 0.436]^\top}$ ；
   $\mathbf{q} _ i^{\text{new}} = [0.5, 1.0]^\top + 0.1([0.4, 0.16]^\top - [0.05, 0.1]^\top) = \mathbf{[0.535, 1.006]^\top}$ 。
   更新后复算预测分升至 4.257，稳步向真实值 4.5 收敛。

### 4.3.4 显式评分回归在隐式反馈场景下的局限

现代短视频与电商日志几乎没有 1～5 星显式评分，全是“点击/未点击”的**隐式反馈**。此时直接套用均方误差（`MSE`）会陷入两难：若只在已点击正样本集（标签全为 1）上训练，模型会坍缩为所有向量内积恒等于 1 的无用常数解；若把用户未点击的全库亿级物品全标为 0 分去跑回归，又犯了**将未曝光潜在真爱当成明确厌恶品压向 0 分**的严重语义谬误，且浪费大量容量去校准毫无排序意义的 $0/1$ 绝对值。

---

## 4.4 面向隐式反馈的成对排序学习：BPR 损失推导与梯度直觉

### 4.4.1 从最大化后验排序概率完整推导 BPR 损失

2009 年 Rendle 等人提出的 **`BPR`**（贝叶斯个性化排序）放弃拟合绝对分值，转为构建单用户内部的成对相对偏序假设：对同一用户 $u$ ，其已交互正样本 $i \in I _ u^+$ 的优先级应高于未交互负样本 $j \in \mathcal{I} \setminus I _ u^+$ （记为 $i > _ u j$ ）。构造三元组训练集 $D _ S = \lbrace (u, i, j) \mid i \in I _ u^+,\; j \in \mathcal{I} \setminus I _ u^+ \rbrace$ ，设全部模型参数为 $\Theta$ ：

1. **贝叶斯后验目标**：最大化给定观测偏序结构 $> _ u$ 下的参数后验概率：

$$
P(\Theta \mid >_u) = \frac{P(>_u \mid \Theta)\, P(\Theta)}{P(>_u)} \propto P(>_u \mid \Theta)\, P(\Theta)
$$

2. **独立性展开与 Sigmoid 胜出概率**：假设各用户及单用户内各样本对判断条件独立，记模型对正负样本的打分差为 $\hat{x} _ {uij} = \hat{x} _ {ui} - \hat{x} _ {uj}$ （矩阵分解下 $\hat{x} _ {ui} = \mathbf{p} _ u^\top \mathbf{q} _ i$ ，同一用户作差时全局均值 $\mu$ 与用户偏置 $b _ u$ 自动抵消），用 Sigmoid 函数 $\sigma(z) = \frac{1}{1+e^{-z}}$ 建模正样本胜出概率：

$$
\prod_{u \in \mathcal{U}} P(>_u \mid \Theta) = \prod_{(u, i, j) \in D_S} P(i >_u j \mid \Theta) = \prod_{(u, i, j) \in D_S} \sigma(\hat{x}_{ui} - \hat{x}_{uj})
$$

3. **高斯先验与负对数似然**：设参数服从零均值高斯先验 $P(\Theta) = \mathcal{N}(\mathbf{0}, \frac{1}{2\lambda}\mathbf{I})$ ，即 $\ln P(\Theta) = -\lambda \Vert \Theta\Vert _ 2^2 + C$ 。对后验乘积取负自然对数，即得经典的 **`BPR` 损失函数**：

$$
\mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in D_S} \ln \sigma(\hat{x}_{ui} - \hat{x}_{uj}) + \lambda \|\Theta\|_2^2 = \sum_{(u, i, j) \in D_S} \ln\left(1 + e^{-(\hat{x}_{ui} - \hat{x}_{uj})}\right) + \lambda \|\Theta\|_2^2
$$

### 4.4.2 梯度求导、困难样本自适应聚焦与 GAUC 同源性

利用 $\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)$ 对单条三元组损失 $\ell _ {uij} = -\ln \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 求偏导：

$$
\frac{\partial \ell_{uij}}{\partial \Theta} = -\frac{\sigma'(\hat{x}_{ui} - \hat{x}_{uj})}{\sigma(\hat{x}_{ui} - \hat{x}_{uj})} \cdot \frac{\partial (\hat{x}_{ui} - \hat{x}_{uj})}{\partial \Theta} = -\underbrace{\big(1 - \sigma(\hat{x}_{ui} - \hat{x}_{uj})\big)}_{\text{自适应梯度权重 } w_{\text{grad}}} \frac{\partial (\hat{x}_{ui} - \hat{x}_{uj})}{\partial \Theta}
$$

代入内积 $\hat{x} _ {ui} - \hat{x} _ {uj} = \mathbf{p} _ u^\top(\mathbf{q} _ i - \mathbf{q} _ j)$ ，沿负梯度方向的更新式清晰展现了图 4-2 右侧的几何拉推机理：
- $\mathbf{q} _ i \leftarrow \mathbf{q} _ i + \eta(w _ {\text{grad}}\,\mathbf{p} _ u - \lambda \mathbf{q} _ i)$ （正样本朝 $\mathbf{p} _ u$ 拉近）；
- $\mathbf{q} _ j \leftarrow \mathbf{q} _ j + \eta(-w _ {\text{grad}}\,\mathbf{p} _ u - \lambda \mathbf{q} _ j)$ （负样本朝 $-\mathbf{p} _ u$ 推远）；
- $\mathbf{p} _ u \leftarrow \mathbf{p} _ u + \eta\big(w _ {\text{grad}}(\mathbf{q} _ i - \mathbf{q} _ j) - \lambda \mathbf{p} _ u\big)$ （用户向量朝正负差向量偏转）。

标量系数 $w _ {\text{grad}} = 1 - \sigma(\hat{x} _ {ui} - \hat{x} _ {uj}) = \sigma(\hat{x} _ {uj} - \hat{x} _ {ui})$ 天然实现了**困难样本自动聚焦**：当负样本反超正样本（如 $\hat{x} _ {ui}=0.5, \hat{x} _ {uj}=3.5$ ，分差 -3.0）时， $w _ {\text{grad}} \approx 0.953 \to 1$ ，模型爆发最大梯度猛烈纠偏；当正样本早已遥遥领先（如分差 +5.0）时， $w _ {\text{grad}} \approx 0.007 \to 0$ ，梯度平滑归零，避免在简单样本上过度训练。

> [!NOTE]
> **BPR 与离线排序指标 GAUC 的内在统一**
> 回顾第 03 章，单用户 $\text{AUC} _ u \propto \sum _ {i \in I _ u^+} \sum _ {j \notin I _ u^+} \mathbb{I}(\hat{x} _ {ui} - \hat{x} _ {uj} > 0)$ ，因阶跃指示函数 $\mathbb{I}(z > 0)$ 导数处处为 0 或不可导而无法直接优化。`BPR` 同样严格限制在单用户内部配对求和，并用光滑凹函数 $\ln \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 替换了 $\mathbb{I}(\hat{x} _ {ui} - \hat{x} _ {uj} > 0)$ ——**最小化 `BPR` 损失本质上就是在直接最大化单用户 `GAUC` 的光滑可微代理下界**。

### 4.4.3 工程落地要点与纯矩阵分解的两大遗留边界

1. **动态负采样与热门度平滑**：切忌离线固定抽几个静态负样本反复训练（几轮后 $w _ {\text{grad}} \to 0$ 梯度枯竭且对未见负样本严重过拟合），必须在每轮迭代动态重采样；同时纯均匀采样抽出的多是极冷门简单品，工程上常按流行度幂次 $P(j) \propto |U _ j|^{0.75}$ 适度提高热门干扰项采样率。
2. **线上 `ANN` 毫秒级检索**：离线把全库亿级物品向量 $\mathbf{Q}$ 构建成 `Faiss` 或 `HNSW` 近似最近邻索引，线上取 $\mathbf{p} _ u$ 在 5 毫秒内即可完成最大内积检索。
3. **遗留边界（引出第 05 章）**：纯 `MF` 一是**只认孤立 ID 导致 0 交互新品冷启动无解**（无法利用类目、品牌、图像等属性）；二是**将历史交互拍扁成静态行，彻底丢弃了用户点击序列的先后次序与短周期会话意图**。下一章我们将通过 `Item2Vec`、`Airbnb` 序列嵌入与阿里 `EGES` 图特征融合逐一攻克这两大盲区。

<p align="center">
  <img src="../assets/plots/ch04_bpr_gradient_and_iuf_penalty.png" alt="图 4-4a：BPR 成对排序损失的困难样本自适应梯度聚焦曲线（左）与 ItemCF-IUF / Swing 活跃大户刷屏降权曲线（右）" width="94%"/>
</p>
<p align="center"><sub>图 4-4a：BPR 成对排序损失的困难样本自适应梯度聚焦曲线（左）与 ItemCF-IUF / Swing 活跃大户刷屏降权曲线（右）</sub></p>

> [!TIP]
> **看图导读**：左图红色点划线是 BPR 梯度的动态乘子 1-σ(Δx)：当正样本得分仍低于负样本（Δx < 0 阴影区）时梯度接近最大值 1，一旦模型已拉开正负差距（Δx > 3）梯度自动衰减趋零，将模型容量集中在易混淆边界样本上。


---

## 本章小结

1. **`UserCF` 与 `ItemCF`**：依靠群体行为重合完成协同推荐。凭借稳定的物品关联与 `实时 Trigger + 离线静态 I2I 表` 带来的毫秒级实时响应，`ItemCF` 成为电商与视频场景主力；针对代购刷屏与爆款虹吸，须结合 **`ItemCF-IUF` 对数惩罚**与**不对称流行度归一化**。
2. **`Swing` 与 `Surprise`**：利用用户-物品二部图的 **4-环秋千结构**，以用户对总交集 $\frac{1}{\alpha + |I _ u \cap I _ v|}$ 天然免疫团伙刷单与同质小圈子；`Surprise` 进一步结合类目最大落点截断、严格购买先后时序衰减与 `Swing` 图标签传播聚类，实现高纯度的跨类目互补推荐。
3. **`FunkSVD` 与 `BiasSVD`**：仅在已知观测集 $\mathcal{K}$ 上将稀疏矩阵投影为低维稠密隐向量内积 $\mathbf{p} _ u^\top \mathbf{q} _ i$ ，借助高阶桥梁跨越**零共现死角**，并剥离 $\mu + b _ u + b _ i$ 系统偏置。
4. **`BPR` 成对排序**：面向隐式反馈构造三元组负对数 Sigmoid 分差损失，通过梯度系数 $1 - \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 自适应聚焦困难样本对做正拉负推，在数学上与 **`GAUC`** 严格同源对齐。

---

## 本章笔试与面试实战题库

### 题 1（笔试手算题 · ItemCF vs ItemCF-IUF 抑制刷屏大户实战）

某视频平台有 4 名用户的点击记录： $u _ 1$ 点过 $\lbrace A, B \rbrace$ （2 个）， $u _ 2$ 点过 $\lbrace A, B, C \rbrace$ （3 个）， $u _ 3$ 点过 $\lbrace A, C \rbrace$ （2 个），异常挂机刷屏号 $u _ 4$ 点过包含 $\lbrace A, D \rbrace$ 在内的全站 99 个视频（ $|I _ {u _ 4}| = 99$ ），且冷门视频 $D$ 全网仅被 $u _ 4$ 点过一次（ $|U _ D| = 1$ ）。
1. 按基础 `ItemCF` 余弦公式计算 $w _ {AB}$ 与 $w _ {AD}$ ，指出其中的异常现象。
2. 改用对称分母的 `ItemCF-IUF` 公式 $w _ {ij}^{\text{IUF}} = \frac{\sum _ {u \in U _ i \cap U _ j} \frac{1}{\ln(1 + |I _ u|)}}{\sqrt{|U _ i|\cdot |U _ j|}}$ （取 $\ln 3 \approx 1.10,\; \ln 4 \approx 1.39,\; \ln 100 \approx 4.61$ ），重算 $w _ {AB}^{\text{IUF}}$ 与 $w _ {AD}^{\text{IUF}}$ ，并说明工程上还需配合什么手段彻底清理 $w _ {AD}$ ？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：基础 `ItemCF` 中孤立噪声视频 $D$ 因分母极小拿到 0.500 的虚高相似度；引入 `IUF` 后， $A$ 对 $B$ 与 $D$ 的相似度比值从 1.41 倍拉大至 5.28 倍，再配合最小共现阈值过滤即可彻底清除此类毛刺。

**完整手算与排障脉络**：

1. **统计受众规模**： $|U _ A| = |\lbrace u _ 1, u _ 2, u _ 3, u _ 4 \rbrace| = 4$ ， $|U _ B| = |\lbrace u _ 1, u _ 2 \rbrace| = 2$ ， $|U _ D| = |\lbrace u _ 4 \rbrace| = 1$ 。
2. **基础 `ItemCF` 计算**：

$$
w_{AB} = \frac{2}{\sqrt{4 \times 2}} = \frac{\sqrt{2}}{2} \approx \mathbf{0.707}, \qquad w_{AD} = \frac{1}{\sqrt{4 \times 1}} = \mathbf{0.500}
$$

   由于 $|U _ D|=1$ 分母极小，异常刷屏号 $u _ 4$ 的一次偶然连播就让毫无关联的 $D$ 获得了接近真实关联品 $B$ 的高分。
3. **`ItemCF-IUF` 计算**：
   - 各用户分子权重： $u _ 1$ 为 $\frac{1}{\ln 3} \approx 0.909$ ； $u _ 2$ 为 $\frac{1}{\ln 4} \approx 0.719$ ； $u _ 4$ 为 $\frac{1}{\ln 100} \approx 0.217$ 。
   - 新相似度：

$$
w_{AB}^{\text{IUF}} = \frac{0.909 + 0.719}{\sqrt{8}} \approx \mathbf{0.576}, \qquad w_{AD}^{\text{IUF}} = \frac{0.217}{2} \approx \mathbf{0.109}
$$

   - 信噪比从 $0.707 / 0.500 \approx 1.41$ 倍提升至 $0.576 / 0.109 \approx \mathbf{5.28\text{ 倍}}$ 。工业线上还会叠加**最小共同用户数硬阈值（如要求** $|U _ i \cap U _ j| \ge 3$ ）或分母平滑项 $\sqrt{(|U _ i|+\gamma)(|U _ j|+\gamma)}$ ，直接将单点偶然共现清零。

</details>

---

### 题 2（高频面试追问 · ItemCF 毫秒级实时响应架构与 UserCF 反转边界）

面试官追问：“既然 `ItemCF` 的相似度矩阵是离线每天（T+1）才重算一次的，为什么用户在短视频 App 里刚看完一条露营视频，下一秒上滑刷出的新视频里立刻就能出现露营装备？换成 `UserCF` 为什么做不到？另外请给出一个 `UserCF` 显著优于 `ItemCF` 的真实业务场景。”

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：`ItemCF` 依靠 **`实时更新用户短期行为队列（Trigger） + 线上毫秒级查离线静态 I2I 表`** 的动静分离架构实现秒级兴趣跟随；`UserCF` 因近邻关系本身依赖最新点击、无法在 10 毫秒内重算亿级用户相似度而滞后；但在**强时效突发新闻与实时社区热榜**中，`UserCF` 凭借同圈层热点扩散能力反超 `ItemCF`。

**面试得分要点**：

1. **`ItemCF` 动静分离秒级响应链路**：
   - **离线静态表**：物品间客观相似关系极稳固，离线天级算好 Top-100 `I2I` 倒排表存入 Redis / 内存键值库。
   - **在线实时流**：用户刚看完露营视频 A，客户端上报或 Flink 流在数百毫秒内将 A 压入该用户实时 `Trigger` 队列头部并赋予最高新鲜度权重。下一次上滑请求到达时，拿着视频 A 的 ID 查静态 `I2I` 表仅需 1～2 毫秒即可捞出全套露营关联视频，无需重训任何模型就实现了即看即变。
2. **`UserCF` 实时瓶颈**：用户刚跨界点击露营视频时，昨天离线算出的老邻居列表里全是过去看职场剧的邻居，无人看过露营；若不在 10 毫秒内与数亿用户重算余弦相似度换掉邻居，就推不出新兴趣。
3. **`UserCF` 优势反转场景**：突发新闻客户端与社区实时热议榜。新闻生命周期仅数小时，T+1 的 `I2I` 表永远追不上刚发布 5 分钟的突发快讯；而利用长期画像维护同圈层高活用户簇后，只要圈层内少数先锋读者率先点击了新热文，`UserCF` 无需等待单品共现积累就能迅速将其扩散给同圈层其他用户，兼具极致时效与跨类目破圈效果。

</details>

---

### 题 3（笔试手算题 · 阿里 Swing 二部图反作弊打分推导）

三位买家的购买记录为：甲买 $\lbrace 1, 2, 3, 4 \rbrace$ ，乙买 $\lbrace 1, 2, 3, 4 \rbrace$ ，丙买 $\lbrace 1, 2 \rbrace$ 。取平滑系数 $\alpha = 1.0$ ，按有序用户对 $u \neq v$ 双重求和：
1. 若暂不计单用户活跃权重（令 $w _ u = 1$ ），手算基础 `Swing` 得分 $s(1, 2)$ 与 $s(1, 3)$ 及比值。
2. 代入 $w _ u = \frac{1}{\sqrt{|I _ u|}}$ 手算完整工业版 $s _ {\text{Swing}}(1, 2)$ 与 $s _ {\text{Swing}}(1, 3)$ ，并解释为何分散低活刷单团伙能绕过 `ItemCF-IUF` 却绕不过 `Swing`。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：按有序对 $u \neq v$ 求和时，基础版 $s(1, 2) = \frac{26}{15} \approx 1.733$ ， $s(1, 3) = 0.400$ （相差 4.33 倍）；完整工业版 $s _ {\text{Swing}}(1, 2) \approx 0.571$ ， $s _ {\text{Swing}}(1, 3) = 0.100$ （相差 5.71 倍）。

**完整手算与原理**：

1. **交集规模**： $|I _ {\text{甲}}|=4, |I _ {\text{乙}}|=4, |I _ {\text{丙}}|=2$ ；两两交集 $|I _ {\text{甲}} \cap I _ {\text{乙}}| = 4$ ， $|I _ {\text{甲}} \cap I _ {\text{丙}}| = |I _ {\text{乙}} \cap I _ {\text{丙}}| = 2$ 。
2. **基础版计算（每对无序组合正反计入 2 次）**：
   - $(1, 3)$ 共同用户仅 $\lbrace \text{甲, 乙} \rbrace$ ： $s(1, 3) = 2 \times \frac{1}{1 + 4} = \mathbf{0.400}$ ；
   - $(1, 2)$ 共同用户为 $\lbrace \text{甲, 乙, 丙} \rbrace$ ： $s(1, 2) = 2 \times \frac{1}{1+4} + 2 \times \frac{1}{1+2} + 2 \times \frac{1}{1+2} = \frac{2}{5} + \frac{4}{3} = \frac{26}{15} \approx \mathbf{1.733}$ ，比值为 $\frac{13}{3} \approx \mathbf{4.33\text{ 倍}}$ 。
3. **完整加权版计算（** $w _ {\text{甲}} = w _ {\text{乙}} = 0.5,\; w _ {\text{丙}} = \frac{1}{\sqrt{2}}$ ）：

$$
s_{\text{Swing}}(1, 3) = 2 \times \left(0.5 \times 0.5 \times \frac{1}{5}\right) = \mathbf{0.100}
$$

$$
s_{\text{Swing}}(1, 2) = 0.100 + 4 \times \left(0.5 \times \frac{1}{\sqrt{2}} \times \frac{1}{3}\right) = 0.100 + \frac{\sqrt{2}}{3} \approx \mathbf{0.571}
$$

4. **反作弊机制差异**：`ItemCF-IUF` 仅检查一阶单点活跃度 $|I _ u|$ ，水军团伙把刷单量分散到几百个低活账号（每号仅买十几件）即可规避单号惩罚；`Swing` 检查二阶用户对交集 $|I _ u \cap I _ v|$ ，同一批次互刷的水军账号两两重合商品数极高，导致每一对水军构成的秋千环都在分母上被大幅压低权重。

</details>

---

### 题 4（业务场景设计题 · 下单耐用品后的同款复推问题与 Surprise 互补方案）

某商城在“支付成功页”直接复用全站 `Swing` 通道，结果刚付款买完激光打印机或婴儿推车的用户，满屏被推荐其他品牌的打印机与婴儿推车，转化率极低。请剖析算法原因，并参考阿里 `Surprise` 设计改进方案。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：误把成交后的**跨类目互补需求**当成了浏览比价期的**同类替代需求**；标准 `Swing` 无方向且偏好同类高共现同款。需引入类目条件转移截断、严格购买先后时序约束、时间间隔衰减与 `Swing` 图聚类平滑构建有向互补通道。

**四步落地改进方案**：

1. **区分用户购物状态机**：耐用品复购周期极长，未付款浏览态推 `Swing` 同类替代品助其比价；一旦捕捉到支付完成实时信号，立即屏蔽已购耐用品同叶子类目的替代召回，切换至有向互补索引。
2. **类目级异质筛选**：基于真实成交订单统计先买类目 $c _ i$ 后买类目 $c _ j$ （ $c _ j \neq c _ i$ ）的条件概率 $\theta _ {c _ i, c _ j} = \frac{N(c _ i \to c _ j)}{N(c _ j)}$ ，按降序曲线的**最大相对落点**自适应截断出强互补类目白名单（如打印机 → 硒鼓墨盒、A4 打印纸）。
3. **单品级有向时序与时间衰减**：严格约束候选 $j$ 属互补类目且**购买时间满足** $t _ {uj} > t _ {ui}$ （防买纸反推打印机），乘上间隔衰减项 $\frac{1}{1 + |t _ {ui} - t _ {uj}|}$ 突出成交后短期紧凑补买的强配套关联。
4. **`Swing` 图标签传播聚类去稀疏**：针对冷门机型与新款耗材单品共购稀疏问题，在 `Swing` 同品图上运行 `LPA` 标签传播聚出同款簇 $L(i)$ ，线性融合单品互补分 $s _ 1(i,j)$ 与簇级互补分 $s _ 1(L(i), L(j))$ 。

</details>

---

### 题 5（公式推导与手算题 · FunkSVD 梯度更新推导与单步计算）

给定 `FunkSVD` 目标函数 $\mathcal{L} = \frac{1}{2} \sum _ {(u, i) \in \mathcal{K}} (r _ {ui} - \mathbf{p} _ u^\top \mathbf{q} _ i)^2 + \frac{\lambda}{2} \sum _ {(u, i) \in \mathcal{K}} (\Vert \mathbf{p} _ u\Vert _ 2^2 + \Vert \mathbf{q} _ i\Vert _ 2^2)$ ：
1. 为什么不能把未交互空白格填 0 后调用传统矩阵奇异值分解（`SVD`）？请写出单样本 $(u, i)$ 关于 $\mathbf{p} _ u, \mathbf{q} _ i$ 的梯度与学习率为 $\eta$ 的 `SGD` 更新式。
2. 设 $d=2, \eta=0.1, \lambda=0.2$ ，当前 $\mathbf{p} _ u = [1.0, 0.5]^\top, \mathbf{q} _ i = [0.6, 1.2]^\top$ ，真实评分 $r _ {ui} = 3.2$ ，手算同步执行一步 `SGD` 后的 $\mathbf{p} _ u^{\text{new}}$ 与 $\mathbf{q} _ i^{\text{new}}$ 。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：空白格填 0 会把 99.99% 的未曝光潜在兴趣曲解为 0 分厌恶品并引爆稠密矩阵存算开销；当前预测分 $\hat{r} _ {ui} = 1.2$ 、残差 $e _ {ui} = 2.0$ ，一步更新后 $\mathbf{p} _ u^{\text{new}} = [1.10,\; 0.73]^\top$ ， $\mathbf{q} _ i^{\text{new}} = [0.788,\; 1.276]^\top$ 。

**推导与手算步骤**：

1. **求导与更新式**：记残差 $e _ {ui} = r _ {ui} - \mathbf{p} _ u^\top \mathbf{q} _ i$ ，对单样本损失求向量偏导得 $\nabla _ {\mathbf{p} _ u} \ell _ {ui} = -e _ {ui}\mathbf{q} _ i + \lambda \mathbf{p} _ u$ ， $\nabla _ {\mathbf{q} _ i} \ell _ {ui} = -e _ {ui}\mathbf{p} _ u + \lambda \mathbf{q} _ i$ 。沿负梯度更新：

$$
\mathbf{p}_u^{\text{new}} = \mathbf{p}_u + \eta (e_{ui}\mathbf{q}_i - \lambda \mathbf{p}_u), \qquad \mathbf{q}_i^{\text{new}} = \mathbf{q}_i + \eta (e_{ui}\mathbf{p}_u - \lambda \mathbf{q}_i)
$$

2. **代入数值同步计算（注意更新** $\mathbf{q} _ i$ **时须代入旧** $\mathbf{p} _ u$ ）：
   - $\hat{r} _ {ui} = 1.0 \times 0.6 + 0.5 \times 1.2 = \mathbf{1.2}$ ，残差 $e _ {ui} = 3.2 - 1.2 = \mathbf{2.0}$ ；
   - $\mathbf{p} _ u^{\text{new}} = \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} + 0.1 \left( 2.0 \begin{bmatrix} 0.6 \\ 1.2 \end{bmatrix} - 0.2 \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} \right) = \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} + \begin{bmatrix} 0.10 \\ 0.23 \end{bmatrix} = \mathbf{\begin{bmatrix} 1.10 \\ 0.73 \end{bmatrix}}$ ；
   - $\mathbf{q} _ i^{\text{new}} = \begin{bmatrix} 0.6 \\ 1.2 \end{bmatrix} + 0.1 \left( 2.0 \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} - 0.2 \begin{bmatrix} 0.6 \\ 1.2 \end{bmatrix} \right) = \begin{bmatrix} 0.6 \\ 1.2 \end{bmatrix} + \begin{bmatrix} 0.188 \\ 0.076 \end{bmatrix} = \mathbf{\begin{bmatrix} 0.788 \\ 1.276 \end{bmatrix}}$ 。
   （验算新内积为 $1.10\times 0.788 + 0.73\times 1.276 \approx 1.798$ ，显著逼近真实分 3.2）。

</details>

---

### 题 6（核心数学推导题 · BPR 梯度推导、困难样本聚焦机制与 GAUC 联系）

对隐式反馈三元组 $(u, i, j)$ ，令 $\hat{x} _ {ui} = \mathbf{p} _ u^\top \mathbf{q} _ i,\; \hat{x} _ {uj} = \mathbf{p} _ u^\top \mathbf{q} _ j$ ，单对 `BPR` 损失为 $\ell _ {uij} = -\ln \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 。请推导关于 $\mathbf{p} _ u, \mathbf{q} _ i, \mathbf{q} _ j$ 的偏导数，解释梯度标量系数如何自动聚焦困难样本对，并说明其与 `GAUC` 的数学关系。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：梯度公共权重为 $w _ {\text{grad}} = 1 - \sigma(\hat{x} _ {ui} - \hat{x} _ {uj}) = \sigma(\hat{x} _ {uj} - \hat{x} _ {ui})$ ；负梯度更新将 $\mathbf{q} _ i$ 拉向 $\mathbf{p} _ u$ 、将 $\mathbf{q} _ j$ 推离 $\mathbf{p} _ u$ ，且错排越严重 $w _ {\text{grad}}$ 越接近 1；`BPR` 是将单用户 `GAUC` 中的不可导阶跃函数替换为光滑凹函数 $\ln \sigma(\cdot)$ 所得的可微代理目标。

**推导与解析要点**：

1. **链式求导**：令 $z = \hat{x} _ {ui} - \hat{x} _ {uj}$ ，由 $\sigma'(z) = \sigma(z)(1-\sigma(z))$ 得 $\frac{\partial \ell _ {uij}}{\partial z} = -\frac{\sigma'(z)}{\sigma(z)} = -(1 - \sigma(z))$ 。乘以内层偏导即得：

$$
\frac{\partial \ell_{uij}}{\partial \mathbf{p}_u} = -\big(1 - \sigma(z)\big)(\mathbf{q}_i - \mathbf{q}_j), \quad \frac{\partial \ell_{uij}}{\partial \mathbf{q}_i} = -\big(1 - \sigma(z)\big)\mathbf{p}_u, \quad \frac{\partial \ell_{uij}}{\partial \mathbf{q}_j} = +\big(1 - \sigma(z)\big)\mathbf{p}_u
$$

2. **困难样本自适应权重**： $1 - \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 度量了当前模型排错该样本对的概率。当 $\hat{x} _ {ui} \ll \hat{x} _ {uj}$ （困难错排对）时， $\sigma(z) \to 0$ ，梯度权重趋近满格 1 全力纠偏；当 $\hat{x} _ {ui} \gg \hat{x} _ {uj}$ （已排对简单对）时， $\sigma(z) \to 1$ ，梯度权重自动归零，停止无谓更新。
3. **对齐 `GAUC`**：单用户 $\text{AUC} _ u$ 统计同用户正负对满足 $\mathbb{I}(\hat{x} _ {ui} - \hat{x} _ {uj} > 0)$ 的比例；`BPR` 保持同用户内部配对结构，以处处可导的 $\ln \sigma(\hat{x} _ {ui} - \hat{x} _ {uj})$ 光滑近似 $\mathbb{I}(\hat{x} _ {ui} - \hat{x} _ {uj} > 0)$ ，实现了训练损失与排序评估尺子的一致。

</details>

---

### 题 7（面试深水区工程题 · BPR 负样本采样陷阱、线上 ANN 检索与冷启动演进）

在 5000 万商品库上训练 `MF + BPR` 召回模型时，若离线预处理阶段为每条点击 $(u, i)$ 全库均匀随机抽取固定的 2 个未点击商品存盘并反复训练 20 个 Epoch，会导致哪两个严重问题？训练完成后如何实现线上 10 毫秒内检索，又该如何解决 0 点击新品无法被召回的缺陷？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：踩中了**静态固定负样本导致数轮后梯度枯竭过拟合**与**全库均匀采样抽出的全是极冷门简单品导致判别边界松弛**两大陷阱；线上须通过 `Faiss` / `HNSW` 等 `ANN` 向量检索引擎加速内积搜索；0 点击新品须引入类目、品牌、视觉等属性特征演进至 `EGES` 或双塔模型破局。

**工程排障与架构演进**：

1. **两大负采样错误与修正**：
   - **静态采样过拟合**：固定 2 个负样本在训练 2～3 轮后就会被推远使 $1 - \sigma(\Delta \hat{x}) \to 0$ ，后续轮次梯度空转，而其余近 5000 万未见商品毫无排斥约束，线上检索极易虚高冒泡。**修正**：每个 Epoch / Batch 在线**动态重采样**不同负样本。
   - **纯均匀采样过易**：长尾商品库中均匀随机抽出的 90% 是无人问津的边缘品，模型无需精细刻画就能将其排在后面。**修正**：采用**流行度幂次平滑采样**（如 $P(j) \propto |U _ j|^{0.75}$ 或 Batch 内交叉负采样），并混入适度同大类中等难度负样本。
2. **线上 10 毫秒检索**：离线将 5000 万个物品隐向量 $\mathbf{Q}$ 构建成 `HNSW` 图索引或 `Faiss IVF-PQ` 量化倒排索引，用户向量 $\mathbf{p} _ u$ 存入 Redis；线上请求读出 $\mathbf{p} _ u$ 发起一次近似最大内积搜索，耗时仅 3～5 毫秒。
3. **新品冷启动演进**：纯 `MF` 仅靠孤立 `item_id` 查表，0 交互新品无任何梯度更新只能停留在随机初始向量。必须融合商品的类目、品牌、价格、图像等属性特征——或升级为第 05 章的**阿里 `EGES`**（利用共享属性 `Embedding` 加权池化合成新品向量），或升级为第 06 章的**深度双塔模型**（由物品塔实时前向编码新品特征入库检索）。

</details>

---

> ⬅️ 上一章：[第 03 章：离线评估指标全解与线上正交分层 A/B 实验体系](../第一阶段-认知底座与评估体系/第03章-离线评估指标与线上AB实验.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 05 章：召回第二站 —— 序列与图视角下的向量表征（Item2Vec、Airbnb 与阿里 EGES）](./第05章-序列与图向量召回-Item2Vec与Airbnb与EGES.md)
