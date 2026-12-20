> ⬅️ 上一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 11 章：漏斗最后一站 —— 重排多样性打散（MMR / DPP）与上下文列表建模（PRM）](./第11章-重排多样性打散MMR与DPP及上下文列表PRM.md)

# 第 10 章：精排第三维 —— 多目标与多场景联合建模（MMoE、PLE、ESMM、STAR 与 PEPNet）

前两章分别从特征交叉与用户超长行为序列出发，回答了精排模型**如何把输入特征吃透**。但在真实的工业商业系统中，精排还必须直面第三个决定生态成败的维度——**模型究竟该向怎样的多维业务目标与异构流量场景负责**。现代短视频与电商平台早已告别“单一流量池只预测一个点击率（`CTR`）”的理想假设：业务上既要前端点击，又要完播时长、点赞互动与下单转化率（`CVR`）；空间上则并存着首页信息流、详情页底部、购物车凑单与大促会场等十余个用户心智迥异的流量入口。

本章将系统拆解工业精排第三维的演进脉络：从硬共享底座的梯度冲突讲起，推导多目标软路由从 `MMoE` 到腾讯 `PLE` 物理隔离的解耦之路；剖析 `CVR` 建模的两大绝症与阿里 `ESMM` 全空间概率乘法链的破局原理及内生高估偏差；对比阿里 `STAR` 与快手 `PEPNet` 的多场景自适应机制；最后打通线上多目标连乘幂次融分与超参自动寻优闭环。

---

## 10.1 工业精排的多任务转向与硬共享底座的两大顽疾

在真实消费链条中，点击只是交互起点而非价值终点。若精排仅按预估点击率排序，标题党视频与一两元引流劣质商品便会霸占头部流量，导致人均时长、长期留存与成交额（`GMV`）全面恶化。然而，为五至十个细分目标分别独立训练并部署模型的方案在工程上同样行不通：精排底层稀疏 `Embedding` 表动辄数十至上百 GB，部署十套独立模型会让推理显存成本与延迟翻上十倍；同时购买、转发等深层目标正样本极度稀疏，独立训练根本喂不饱亿级 `Embedding` 参数。因此，**共享同一套底层稀疏 `Embedding` 表、单次前向并发预估所有目标**，成为工业精排的必然架构。

多任务学习最朴素的基线是 **`Shared-Bottom`（硬参数共享）**：所有任务 100% 共用底层 `Embedding` 与全连接共享底座 $f _ {\text{shared}}(\cdot; \theta _ s)$ ，仅在顶层分叉出各任务独立的轻量预测塔 $h _ t(\cdot; \theta _ t)$ ：

$$
\mathbf{u} = f _ {\text{shared}}(\mathbf{x}; \theta _ s), \qquad \hat{y} _ t = h _ t(\mathbf{u}; \theta _ t), \qquad \mathcal{L} _ {\text{total}} = \sum _ {t=1}^{T} w _ t \mathcal{L} _ t(\hat{y} _ t, y _ t)
$$

其中 $\mathbf{x} \in \mathbb{R}^d$ 为底层拼接嵌入向量， $\mathbf{u}$ 为共享高层表征， $\hat{y} _ t$ 、 $y _ t$ 与 $w _ t \gt 0$ 分别为任务 $t$ 的预估值、真实标签与损失权重。当任务间高度正相关时，主任务能带动稀疏子任务共同提升泛化能力（正迁移）；可一旦任务相关性较弱或局部样本存在内在矛盾（如标题党对点击为正样本、对完播为负样本），硬共享底座便会爆发严重的梯度拉扯。

记任务 $A$ （如点击率）与任务 $B$ （如完播率）对共享参数 $\theta _ s$ 的加权梯度分别为 $\mathbf{g} _ A = w _ A \nabla _ {\theta _ s} \mathcal{L} _ A$ 与 $\mathbf{g} _ B = w _ B \nabla _ {\theta _ s} \mathcal{L} _ B$ 。当参数以学习率 $\eta \gt 0$ 沿合成负梯度更新 $\theta _ s \leftarrow \theta _ s - \eta (\mathbf{g} _ A + \mathbf{g} _ B)$ 时，对任务 $B$ 的损失做一阶泰勒展开（注意 $\nabla _ {\theta _ s} \mathcal{L} _ B = \frac{1}{w _ B}\mathbf{g} _ B$ ），单步损失变化量为：

```math
\begin{aligned}
\Delta \mathcal{L} _ B &= \mathcal{L} _ B\big(\theta _ s - \eta (\mathbf{g} _ A + \mathbf{g} _ B)\big) - \mathcal{L} _ B(\theta _ s) \\
&\approx -\eta \big(\nabla _ {\theta _ s} \mathcal{L} _ B\big)^\top (\mathbf{g} _ A + \mathbf{g} _ B) = -\frac{\eta}{w _ B} \left( \Vert \mathbf{g} _ B \Vert _ 2^2 + \langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \right)
\end{aligned}
```

审视内积项 $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle = \Vert \mathbf{g} _ A \Vert _ 2 \Vert \mathbf{g} _ B \Vert _ 2 \cos \phi$ （其中 $\phi$ 为两任务梯度向量的空间夹角）：当两任务在局部特征模式上优化方向相悖，梯度夹角 $\phi$ 呈钝角（ $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt 0$ ）时即爆发**梯度冲突**。由于高频点击任务的正样本密度与梯度范数 $\Vert \mathbf{g} _ A \Vert _ 2$ 往往远大于稀疏深层任务的 $\Vert \mathbf{g} _ B \Vert _ 2$ ，一旦满足 $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt -\Vert \mathbf{g} _ B \Vert _ 2^2$ ，便会直接导致 $\Delta \mathcal{L} _ B \gt 0$ ——每次参数迭代非但没有帮助弱势任务 $B$ 收敛，反而将共享底座硬生生拽向损害任务 $B$ 的方向。由此造成多任务联合训练效果反而不如单任务独立训练的**负迁移**；投射到日常迭代中，工程师无论怎样微调权重，都会遭遇点击率 `AUC` 涨千分之二、完播或转化 `AUC` 立刻跌千分之三的**跷跷板现象**。

除了从网络架构上解耦外，工业界在训练优化侧也常配合梯度平衡策略缓解模长与方向冲突：例如利用同方差不确定性自适应加权 $\sum _ t \left(\frac{1}{2\sigma _ t^2}\mathcal{L} _ t + \ln \sigma _ t\right)$ 自动对齐跨任务损失量级，或者在共享层输出张量处应用 **`PCGrad`（正交梯度投影）**——一旦检测到 $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt 0$ ，便从 $\mathbf{g} _ A$ 中切除与 $\mathbf{g} _ B$ 迎头对撞的反向投影分量 $\mathbf{g} _ A^{\text{PC}} = \mathbf{g} _ A - \frac{\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle}{\Vert \mathbf{g} _ B \Vert _ 2^2}\mathbf{g} _ B$ ，使修正后的更新方向与 $\mathbf{g} _ B$ 正交无害。但优化器手术治标难治本，真正的破局仍需依赖底层网络拓扑向软参数共享演进。

---

## 10.2 软参数共享演进：从 Google MMoE 到腾讯 PLE 物理隔离

要打破单一共享底座的刚性捆绑，核心思路是将底层大网络拆分为多个并行的**专家子网络（Experts）**，由门控路由按需调配。下图展示了从 `Shared-Bottom`、`MMoE` 到腾讯 `PLE` 的三代拓扑演进：

<p align="center"><img src="../assets/stage2/ch10-mmoe-ple-routing.svg" alt="多目标精排架构三代演进：从 Shared-Bottom、MMoE 到腾讯 PLE 解耦路由" width="86%"/></p>
<p align="center"><sub>图 10-1：多目标精排主干三代演进 —— 从硬共享底座梯度打架，到全开放多门控软路由，再到专属与共享专家物理隔离</sub></p>

<p align="center"><img src="../assets/illustrations/multi_objective_ranking.jpg" alt="工业精排多目标专家路由与效用融分概念全景图" width="86%"/></p>
<p align="center"><sub>图 10-2：工业精排多目标专家路由与效用融分全景示意 —— 多专家经动态门控并发预测点击、时长、互动与转化</sub></p>

### 10.2.1 Google MMoE：多专家多门控软路由及其边界模糊隐患

早期的单门控模型（`OMoE`）虽拆分了 $K$ 个专家，但所有任务共用同一个门控权重，各任务塔拿到的融合向量依旧完全相同。Google 在 KDD 2018 提出的 **`MMoE`（Multi-gate Mixture-of-Experts）** 为**每个任务** $t$ **单独配备专属的轻量门控网络**（见图 10-3）。设 $K$ 个专家网络输出表征为 $\mathbf{e} _ k(\mathbf{x}) = f _ k(\mathbf{x}) \in \mathbb{R}^{d _ e}$ ，第 $t$ 个任务的前向路由计算为：

$$
\mathbf{g}^t(\mathbf{x}) = \mathrm{Softmax}\left(\mathbf{W} _ g^t \mathbf{x} + \mathbf{b} _ g^t\right) \in \mathbb{R}^K, \qquad \mathbf{h}^t(\mathbf{x}) = \sum _ {k=1}^{K} g _ k^t(\mathbf{x}) \cdot \mathbf{e} _ k(\mathbf{x}), \qquad \hat{y} _ t = h _ t\big(\mathbf{h}^t(\mathbf{x})\big)
$$

其中 $\mathbf{W} _ g^t \in \mathbb{R}^{K \times d}$ 、 $\mathbf{b} _ g^t \in \mathbb{R}^K$ 为任务 $t$ 的线性门控参数，路由分布满足 $g _ k^t(\mathbf{x}) \gt 0$ 且 $\sum _ {k=1}^K g _ k^t(\mathbf{x}) = 1$ 。不同任务借此可对同一批专家赋予不同注意力，反向传播时任务 $t$ 对专家 $k$ 的梯度也按 $g _ k^t(\mathbf{x})$ 自动缩放。

<p align="center"><img src="../assets/papers/mmoe.png" alt="KDD 2018 Google MMoE 原论文三阶段结构对比图" width="86%"/></p>
<p align="center"><sub>图 10-3：Google MMoE 原论文结构对比 —— (a) 硬共享 Shared-Bottom vs (b) 单门控 OMoE vs (c) 多任务独立门控 MMoE</sub></p>

然而在工业复杂多任务线上，`MMoE` 依然频繁复发跷跷板现象，病根在于**所有专家对所有任务全开放，缺乏物理隔离边界**：第一，`Softmax` 权重严格大于 0，互斥任务的独有噪声梯度始终无法物理切断，持续污染专家表征；第二，点击样本密度比转化高出数十倍，训练初期强势大任务极易绑架全部 $K$ 个专家，使弱势稀疏任务无可用表征；第三，完全对称的专家易发生门控极化坍缩（单个专家独占九成以上权重）。

### 10.2.2 腾讯 PLE：渐进式分层提取与专属—共享物理隔离

为彻底厘清专家职责边界，腾讯团队在 RecSys 2020 最佳长文 **`PLE`（Progressive Layered Extraction）** 中提出了显式物理隔离机制（见图 10-4）。其单层基石 **`CGC`（定制门控）** 将专家显式切分为一组**全任务共享专家** $\lbrace \mathbf{e} _ {(s, 1)}, \dots, \mathbf{e} _ {(s, M _ s)} \rbrace$ 与 $T$ 组**任务专属专家** $\lbrace \mathbf{e} _ {(t, 1)}, \dots, \mathbf{e} _ {(t, M _ t)} \rbrace$ 。计算任务 $t$ 的融合输出时，候选矩阵 $\mathbf{S}^t(\mathbf{x})$ **严格只纳入本任务专属专家与全局共享专家**，彻底屏蔽其他任务 $r \neq t$ 的专属专家：

$$
\mathbf{S}^t(\mathbf{x}) = \left[ \mathbf{e} _ {(t,1)}(\mathbf{x}), \dots, \mathbf{e} _ {(t,M _ t)}(\mathbf{x}), \mathbf{e} _ {(s,1)}(\mathbf{x}), \dots, \mathbf{e} _ {(s,M _ s)}(\mathbf{x}) \right], \qquad \mathbf{h}^t(\mathbf{x}) = \mathbf{S}^t(\mathbf{x}) \cdot \mathrm{Softmax}\left(\mathbf{W} _ g^t \mathbf{x} + \mathbf{b} _ g^t\right)
$$

由于没有任何其他任务的门控连向任务 $t$ 的专属专家，反向传播时**专属专家的参数梯度 100% 仅由本任务损失决定**，从物理拓扑上彻底阻断了跨任务独有噪声串扰。

<p align="center"><img src="../assets/papers/ple.png" alt="RecSys 2020 最佳长文腾讯 PLE 原论文架构图" width="86%"/></p>
<p align="center"><sub>图 10-4：腾讯 PLE 原论文架构图 —— 物理隔离任务专属专家与共享专家，经多层门控渐进式提取深层交互信息</sub></p>

在此基础上，`PLE` 将 `CGC` 纵向堆叠为 $L$ 层（工业界常取 $L = 2$ ）：在中间第 $l$ 层（ $1 \le l \lt L$ ）增设一个全视野**共享门控** $\mathbf{g}^{(s, l)}$ ，汇聚上一层全部专属与共享专家输出来更新深层共享表征 $\mathbf{h}^{(s, l)}$ ；而各任务门控 $\mathbf{g}^{(t, l)}$ 在每一层依旧严格只连接本任务专属专家与共享专家：

$$
\mathbf{h}^{(s, l)} = \mathbf{S}^{(\text{all}, l)} \cdot \mathrm{Softmax}\left(\mathbf{W} _ g^{(s, l)} \mathbf{h}^{(s, l-1)} + \mathbf{b} _ g^{(s, l)}\right), \qquad \mathbf{h}^{(t, l)} = \mathbf{S}^{(t, l)} \cdot \mathrm{Softmax}\left(\mathbf{W} _ g^{(t, l)} \mathbf{h}^{(t, l-1)} + \mathbf{b} _ g^{(t, l)}\right)
$$

顶层第 $L$ 层撤去共享门控后直接送入各预测塔，训练时配合门控权重 10% 随机 `Dropout` 防极化，成功实现了点击率与观看时长的帕累托双赢。

> [!NOTE]
> **📌 直观实例：为什么 `PLE` 能守住深度科普的完播表征而 `MMoE` 仍会串扰？**
>
> 对比短视频流中的两类典型物料：15 秒夸张红字封面的娱乐标题党（点击率 22%，平均播放仅 2.5 秒）与 3 分钟画面平实的历史纪录片（点击率 6%，点入用户平均观看 140 秒）。在 `MMoE` 全开放专家池中，海量点击样本在训练前期会驱使全部专家优先提取“高饱和封面、悬念词”等浅层特征；哪怕某个专家试图编码“创作者深度口碑与叙事节奏”，只要点击门控分给它 0.15 的权重，标题党样本的反向梯度就会持续冲刷污染该专家。而在 `PLE` 中，时长塔独占的专属专家与点击塔彻底物理绝缘，点击损失在计算图上根本没有通往时长专属专家的回传边，确保深层质量表征不受浅层猎奇噪声侵蚀，同时基础人群共性仍经共享专家顺畅共享。

---

## 10.3 点击后转化率全空间建模：阿里 ESMM 与因果深水区

电商与效果广告的核心目标遵循严格的顺序条件漏斗：**曝光** $\to$ **点击（`CTR`）** $\to$ **购买转化（`CVR`）**。设曝光样本特征为 $\mathbf{x}$ ，点击与转化二值标签分别为 $y, z \in \lbrace 0, 1 \rbrace$ （满足未点击必无转化 $y = 0 \implies z = 0$ ，已转化必已点击 $z = 1 \implies y = 1$ ），则点击率 $p _ {\text{CTR}} = P(y = 1 \mid \mathbf{x})$ ，点击后转化率 $p _ {\text{CVR}} = P(z = 1 \mid y = 1, \mathbf{x})$ ，曝光转化率 $p _ {\text{CTCVR}} = P(y = 1, z = 1 \mid \mathbf{x})$ 。

<p align="center"><img src="../assets/stage2/ch10-esmm-sample-space-pepnet.svg" alt="阿里 ESMM 全空间嵌套样本纠偏与快手 PEPNet 个性化门控架构" width="86%"/></p>
<p align="center"><sub>图 10-5：左：阿里 ESMM 嵌套样本空间与全空间概率乘法链 ｜ 右：快手 PEPNet 双层 2·Sigmoid 个性化门控架构</sub></p>

### 10.3.1 CVR 建模的两大绝症：样本选择偏差（SSB）与数据极端稀疏（DS）

传统做法是从全量曝光空间 $X$ 中筛出已点击子集 $S = \lbrace (\mathbf{x} _ i, z _ i) \mid y _ i = 1 \rbrace$ 单独训练二分类 `CVR` 模型。对照图 10-6 的嵌套空间（ $X \supset S \supset Z$ ），这会直接触发两大绝症：
1. **样本选择偏差（`SSB`）**：**训练仅在有偏的点击子集** $S$ **，线上推理却面向全量曝光空间** $X$ 。能被用户点击进入 $S$ 的商品已被主图与价格筛选过一轮（ $P _ S(\mathbf{x}) \neq P _ X(\mathbf{x})$ ），模型在训练期从未见过未点击区域 $X \setminus S$ 的样本；线上对几百个待排候选（含大量低点击冷门商品）推理 `pCVR` 时，未点击特征盲区权重失控，极易吐出虚高离谱的 `pCVR` 搞乱 `eCPM` 竞价。
2. **数据极端稀疏（`DS`）**：若单日曝光 1,000 万条，按 `CTR` 3%、`CVR` 5% 折算，点击集 $S$ 仅 30 万条，转化正样本 $Z$ 仅 1.5 万条（占曝光 0.15%），单独训练根本喂不饱亿级稀疏 ID `Embedding` 表。

<p align="center"><img src="../assets/papers/esmm_sample_bias.png" alt="SIGIR 2018 阿里妈妈 ESMM 原论文样本选择偏差示意图" width="86%"/></p>
<p align="center"><sub>图 10-6：阿里 ESMM 原论文嵌套样本空间 —— 仅在点击集 S 训练而在全曝光空间 X 推理导致严重的样本选择偏差（SSB）</sub></p>

### 10.3.2 阿里 ESMM 全空间多任务模型：为什么严禁直接相除？

阿里妈妈在 SIGIR 2018 提出的 **`ESMM`（全空间多任务模型）** 借助条件概率乘法链式法则破局：

$$
\underbrace{P(y = 1, z = 1 \mid \mathbf{x})} _ {p _ {\text{CTCVR}}} = \underbrace{P(y = 1 \mid \mathbf{x})} _ {p _ {\text{CTR}}} \times \underbrace{P(z = 1 \mid y = 1, \mathbf{x})} _ {p _ {\text{CVR}}}
$$

等式两端的 $p _ {\text{CTR}}$ （标签 $y _ i$ ）与 $p _ {\text{CTCVR}}$ （联合标签 $y _ i z _ i$ ）在**全量曝光空间** $X$ **上均有 100% 确切观测标签**！初学者常问：**为何不直接在全空间分别训练 `CTR` 塔与 `CTCVR` 塔，训完直接拿** $\hat{p} _ {\text{CTCVR}} / \hat{p} _ {\text{CTR}}$ **相除求 `pCVR`？**

答案在于**极小分母引发的数值溢出与越界灾难**：线上绝大多数候选的真实 `pCTR` 处于 $10^{-4} \sim 10^{-2}$ 极小量级，独立训练两塔各自带有微小误差且无法保证 $\hat{p} _ {\text{CTCVR}} \le \hat{p} _ {\text{CTR}}$ ；一旦某长尾商品 `CTR` 塔微低估为 0.0003、`CTCVR` 塔微高估为 0.0004，相除立刻得出 $1.33 \gt 1$ 的非法概率，且分母微弱抖动会被放大上千倍引发竞价资损！

<p align="center"><img src="../assets/papers/esmm.png" alt="SIGIR 2018 阿里妈妈 ESMM 原论文网络架构图" width="86%"/></p>
<p align="center"><sub>图 10-7：阿里 ESMM 网络架构 —— 两塔共享底层 Embedding 消除数据稀疏，通过乘法合成 pCTCVR 在全曝光空间隐式训练 CVR 塔</sub></p>

因此 `ESMM` 弃除就乘（图 10-7）：`CTR` 塔与 `CVR` 塔**完全共享底层稀疏 `Embedding`**（借千万级曝光点击样本喂饱 ID 表，根治 `DS`）；`CVR` 塔经顶层 `Sigmoid` 直接输出受限于 $(0, 1)$ 内的 $\hat{y} _ {\text{cvr}}$ 供线上安全取用。训练时 `CVR` 塔不单独算有偏损失，而是相乘得到 $\hat{y} _ {\text{ctcvr}} = \hat{y} _ {\text{ctr}} \cdot \hat{y} _ {\text{cvr}}$ ，在全量 $N$ 条曝光样本上联合最小化双交叉熵损失：

$$
\mathcal{L} _ {\text{ESMM}} = -\frac{1}{N} \sum _ {i=1}^{N} \Big[ y _ i \ln \hat{y} _ {\text{ctr}, i} + (1 - y _ i) \ln (1 - \hat{y} _ {\text{ctr}, i}) \Big] - \frac{1}{N} \sum _ {i=1}^{N} \Big[ (y _ i z _ i) \ln (\hat{y} _ {\text{ctr}, i} \hat{y} _ {\text{cvr}, i}) + (1 - y _ i z _ i) \ln (1 - \hat{y} _ {\text{ctr}, i} \hat{y} _ {\text{cvr}, i}) \Big]
$$

为了彻底看清一条用户根本未点击的曝光样本（ $y = 0$ ）究竟如何跨塔约束 `CVR` 网络，我们设 `CVR` 塔顶层 `Sigmoid` 激活前的线性输出（对数几率）为 $a _ {\text{cvr}}$ ，满足 $\hat{y} _ {\text{cvr}} = \sigma(a _ {\text{cvr}})$ 且导数 $\frac{\partial \hat{y} _ {\text{cvr}}}{\partial a _ {\text{cvr}}} = \hat{y} _ {\text{cvr}}(1 - \hat{y} _ {\text{cvr}})$ 。对单条样本的联合损失 $\mathcal{L} _ {\text{CTCVR}}$ 关于 $a _ {\text{cvr}}$ 沿链式法则一步不跳求偏导：

```math
\begin{aligned}
\frac{\partial \mathcal{L} _ {\text{CTCVR}}}{\partial a _ {\text{cvr}}} &= \frac{\partial \mathcal{L} _ {\text{CTCVR}}}{\partial \hat{y} _ {\text{ctcvr}}} \cdot \frac{\partial (\hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}})}{\partial \hat{y} _ {\text{cvr}}} \cdot \frac{\partial \hat{y} _ {\text{cvr}}}{\partial a _ {\text{cvr}}} \\
&= \left( -\frac{y z}{\hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}}} + \frac{1 - y z}{1 - \hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}}} \right) \cdot \hat{y} _ {\text{ctr}} \cdot \hat{y} _ {\text{cvr}}(1 - \hat{y} _ {\text{cvr}}) \\
&= \frac{\hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}} - y z}{1 - \hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}}} \cdot (1 - \hat{y} _ {\text{cvr}})
\end{aligned}
```

物理直觉一目了然：对于占全量曝光九成以上的未点击样本（ $y = 0 \implies y z = 0$ ），上式化简为严格大于零的正数 $\frac{\hat{y} _ {\text{ctr}} \hat{y} _ {\text{cvr}}(1 - \hat{y} _ {\text{cvr}})}{1 - \hat{y} _ {\text{ctr}}\hat{y} _ {\text{cvr}}} \gt 0$ 。假如 `CVR` 塔在未点击特征盲区试图胡乱输出 0.85 的虚高预估值，这一正向梯度便会在梯度下降中将 $a _ {\text{cvr}}$ 稳步压回合理区间；而在点击子集（ $y = 1$ ）上，真实购买正样本（ $y z = 1$ ）产生强劲负梯度将 $\hat{y} _ {\text{cvr}}$ 拉高，点击未买样本则向下约束。当电商链路进一步延伸为“曝光 $\to$ 点击 $\to$ 加购或收藏 $\to$ 购买”的多跳有向图时，后续演进的 `ESM2` 模型同样沿用这一全空间乘法拆解思想，引入曝光加购率等中间监督塔为极稀疏的购买目标铺设充沛的梯度跳板。

### 10.3.3 深水区反思：ESMM 固有的内生高估偏差与因果改进直觉

大厂面试深水区必追问：**`ESMM` 真的彻底无偏吗？** 客观答案是否定的——`ESMM` 仍存在固有的**内生高估偏差（Intrinsic Overestimation）**：一方面，当长尾商品 $\hat{y} _ {\text{ctr}}$ 极小（如 $10^{-4}$ ）时，上式未点击压制梯度因乘了 $\hat{y} _ {\text{ctr}}$ 而趋近于 0，约束严重松弛，导致全空间 `pCVR` 均值系统性偏高；另一方面，混杂特征同时影响点击与转化，观测条件概率 $P(z = 1 \mid y = 1, \mathbf{x})$ 并不等于线上排序真正需要的反事实因果干预概率 $P(z = 1 \mid \mathrm{do}(y = 1), \mathbf{x})$ 。

后续阿里 KDD 2022 的 **`ESCM2`** 在 `ESMM` 基础上，直接复用左塔输出的 $\hat{y} _ {\text{ctr}, i}$ 作为样本进入点击集的倾向性得分，在点击集上引入逆倾向加权损失 $\mathcal{L} _ {\text{CVR-IPS}} = \frac{1}{N}\sum _ {i=1}^N \frac{y _ i}{\max(\hat{y} _ {\text{ctr}, i}, \epsilon)} \mathcal{L} _ {\text{BCE}}(z _ i, \hat{y} _ {\text{cvr}, i})$ （或配合插补网络构建双重稳健 `DR` 损失）：低点击率商品一旦被点击便获得 $1/\hat{y} _ {\text{ctr}}$ 倍权重代表沉默同类样本发声，在期望意义上严格对齐全空间无偏 `CVR` 风险。

---

## 10.4 多场景联合建模：阿里 STAR 星型拓扑与快手 PEPNet

打赢了同一流量池内的多目标协同之战，工业精排紧接着会迎面撞上空间维度的流量割裂难题。初学者极易将多目标与多场景混为一谈，其实二者的统计坐标截然不同：**多目标建模处理的是“同分布异标签”**（针对同一场景下的同一条样本 $\mathbf{x}$ ，并发预测点击、时长、购买等多个行为维度）；而**多场景建模处理的则是“异分布同标签”**（平台内部并行运转着首页猜你喜欢、商品详情页看了又看、购物车凑单、大促分会场等 $S$ 个流量规模悬殊且用户心智迥异的入口，需要对不同分布 $P _ s(\mathbf{x}, y)$ 的样本预测各自场景的点击率与转化率）。

若为十几个场景各自独立训练并维护一套模型，日曝光仅百万级的长尾小场景因样本稀疏根本喂不饱 `Embedding`，用户在首页刚点过的实时兴趣也无法跨场景同步到购物车推荐中，十几套流水线更会拖垮工程研发效率；反之，若将所有场景样本简单混成一锅训练单一模型（仅把 `scenario_id` 当普通特征拼入底层），占总样本八成以上的首页主场景会彻底主导全网神经元权重，把小场景独特的决策偏好（如首页重在泛逛种草、详情页底部重在同品比价替代）冲刷殆尽。如何在同一套精排大模型中兼顾**跨场景底层共性迁移**与**场景专属决策边界隔离**？阿里 `STAR` 与快手 `PEPNet` 给出了两代经典的工业解法。

### 10.4.1 阿里 STAR 星型拓扑：权重逐元素乘积与独立分区归一化

阿里妈妈 CIKM 2021 提出的 **`STAR`** 构建了中心共享网络辐射 $S$ 套场景私有参数的星型结构（图 10-8）：

<p align="center"><img src="../assets/papers/star_architecture.png" alt="CIKM 2021 阿里妈妈 STAR 星型多场景架构原论文图" width="86%"/></p>
<p align="center"><sub>图 10-8：阿里 STAR 原论文架构图 —— 场景独立分区归一化（PN）+ 共享中心权重与场景专属权重逐元素乘积</sub></p>

1. **星型全连接权重调制**：每层同时维护全局共享权重 $\mathbf{W} _ {\text{shared}}$ 与场景 $s$ 专属权重 $\mathbf{W} _ s$ ，前向处理场景 $s$ 样本时通过逐元素乘积动态合成 $\mathbf{W} _ s^\ast = \mathbf{W} _ s \odot \mathbf{W} _ {\text{shared}}$ 及偏置 $\mathbf{b} _ s^\ast = \mathbf{b} _ s + \mathbf{b} _ {\text{shared}}$ 。全量样本锤炼中心骨架，小场景仅需在全 1 初值附近微调缩放掩码。
2. **分区归一化 `PN`（独立 `BN` 统计量）**：多场景混合 Batch 中不同场景的激活均值方差本身蕴含场景水位先验，直接用标准 `BN` 会被主场景全局统计量强行抹平。`PN` 按场景 $s$ 切分子批次，**独立统计并滑动维护各场景专属均值** $\boldsymbol{\mu} _ s$ **与方差** $\boldsymbol{\sigma} _ s^2$ ：

$$
\mathbf{z}' = \left(\boldsymbol{\gamma} _ {\text{shared}} \odot \boldsymbol{\gamma} _ s\right) \odot \frac{\mathbf{z} - \boldsymbol{\mu} _ s}{\sqrt{\boldsymbol{\sigma} _ s^2 + \epsilon}} + \left(\boldsymbol{\beta} _ {\text{shared}} + \boldsymbol{\beta} _ s\right)
$$

线上推理按请求场景标识直接读取离线固化的 $(\boldsymbol{\mu} _ s, \boldsymbol{\sigma} _ s^2)$ 与预乘权重（严禁拿单次请求同用户的候选现算均值方差），并配合浅层场景辅助网吸收基础点击水位偏置，实现零额外延迟推理。

### 10.4.2 快手 PEPNet：2·Sigmoid 恒等中心门控破解双重跷跷板

`STAR` 在十余个固定频道且单目标主导的业务中表现极为稳健，但当短视频与电商融合平台同时面临数十个细分场景与七八个业务目标高度交织（即“大场景挤压小场景”与“大任务挤压小任务”叠加的**双重跷跷板现象**）时，按“场景 × 任务”复制独立权重矩阵会导致参数量剧烈膨胀，且同一场景内重度老用户与纯新用户共用同一套静态矩阵 $\mathbf{W} _ s^\ast$ 缺乏个体级动态适配能力。

为此，快手团队在 KDD 2023 提出了极度轻量优雅的 **`PEPNet`（参数与嵌入双层个性化网络）**（图 10-5 右与图 10-9）。其破局直觉是：**根本无需为每个场景复制沉重的全连接权重矩阵，只需以强先验特征为条件驱动极轻量的门控单元（`Gate NU`），动态生成一串以 1.0 为中心的逐维缩放向量** $\boldsymbol{\delta}$ **，像调音师推拉均衡器一样在底层与顶层实施特征重加权**。设强先验条件输入为 $\mathbf{x} _ p$ ，目标层维度为 $D$ ，`Gate NU` 仅包含两层紧凑变换：

$$
\boldsymbol{\delta} = \mathcal{U}(\mathbf{x} _ p) = 2 \cdot \sigma\Big( \mathrm{ReLU}(\mathbf{x} _ p \mathbf{W} _ 1 + \mathbf{b} _ 1) \mathbf{W} _ 2 + \mathbf{b} _ 2 \Big) \in (0, 2)^D
$$

<p align="center"><img src="../assets/papers/pepnet_architecture.png" alt="KDD 2023 快手 PEPNet 原论文架构图" width="86%"/></p>
<p align="center"><sub>图 10-9：快手 PEPNet 原论文架构图 —— Gate NU 以 1.0 为恒等中心驱动底层 EPNet 场景门控与顶层 PPNet 个性化神经元门控</sub></p>

**核心设计追问：为何必须采用** $2 \cdot \sigma(\cdot) \in (0, 2)$ **而非普通 `Sigmoid`？**
第一，随机零均值初始化下 $\sigma(0) = 0.5$ ，乘 2 后门控初值**恰为 1.0（恒等映射中心）**，逐元素相乘既避免了普通 `Sigmoid` 多层连乘的信号指数衰减（ $0.5^L$ ），又支持在预训练主干上无损热插拔；第二，突破了普通 `Sigmoid` 上界为 1 只能抑制不能放大的局限，以 1.0 为对称支点兼顾关键特征放大（ $(1, 2)$ ）与干扰特征抑制（ $(0, 1)$ ）；第三，逐维独立调节免除了 `Softmax` 的零和排挤。

`PEPNet` 据此实施双层调制（ $\oplus$ 为拼接， $\mathrm{SG}(\cdot)$ 为 `Stop-Gradient` 梯度阻断）：
- **`EPNet` 场景嵌入门控**： $\mathbf{O} _ {\text{ep}} = \mathcal{U} _ {\text{ep}}\big(\mathbf{e} _ {\text{domain}} \oplus \mathrm{SG}(\mathbf{E})\big) \odot \mathbf{E}$ ，不复制百 GB `Embedding` 表即完成跨场景特征重心切换；
- **`PPNet` 个性化参数门控**：以用户、物品、作者 ID 拼接为个体先验 $\mathbf{O} _ {\text{prior}}$ ，在各任务塔每层隐层执行 $\mathbf{O} _ {\text{pp}, t}^{(l)} = \mathcal{U} _ {\text{pp}, t}^{(l)}\big(\mathbf{O} _ {\text{prior}} \oplus \mathrm{SG}(\mathbf{O} _ {\text{ep}})\big) \odot \mathbf{H} _ t^{(l)}$ ，实现千样本千参数；同时 **`Stop-Gradient`** 严密阻断门控支路梯度倒灌，保护共享 `Embedding` 大表免受小场景噪声污染。

---

## 10.5 线上多目标融分超参搜索与架构全景对比

初学者需严格区分“离线训练侧损失权重”与“线上推理侧多目标融分（`MTF`）”的职责边界：离线损失平衡的目标是把每个单科预估头训得既准（高 `GAUC`）又符合真实概率校准；而当模型在线上 `25ms` 内并发吐出多维客观概率后，`MTF` 的目标则是在不到 `1ms` 内按业务战略折算成唯一一个综合排序分 $S$ 送往重排。相比极易受量纲悬殊影响（几十秒预期时长直接淹没千分级转发率）且容忍极端偏科标题党的简单线性加和，工业界主流标配**连乘幂次与加一偏置混合公式**：

$$
S = \text{pCTR}^{\alpha} \times \text{pFinish}^{\beta} \times \text{pTime}^{\eta} \times \frac{\left(1 + w _ {\text{like}} \cdot \text{pLike}\right)^{\gamma}}{\left(1 + w _ {\text{dislike}} \cdot \text{pDislike}\right)^{\mu}}
$$

对核心连乘主干 $S _ 0 = \text{pCTR}^{\alpha} \times \text{pFinish}^{\beta} \times \text{pTime}^{\eta}$ 取自然对数（严格单调保序）再求全微分，立得 $\frac{\mathrm{d} S _ 0}{S _ 0} = \alpha \frac{\mathrm{d}(\text{pCTR})}{\text{pCTR}} + \beta \frac{\mathrm{d}(\text{pFinish})}{\text{pFinish}} + \eta \frac{\mathrm{d}(\text{pTime})}{\text{pTime}}$ ——这揭示了幂指数 $\alpha, \beta, \eta$ 度量的正是**脱离绝对量纲束缚的“相对百分比增益弹性”**，且连乘结构对完播率趋零的劣质标题党具备天然的木桶一票否决力；而点赞、转发等极度稀疏的非必选互动加上常数基底 `1` 写成 $(1 + w \cdot \text{pLike})^\gamma$ ，则防止了用户不习惯随手点赞的优质严肃科普因 $\text{pLike} \approx 0$ 被直接乘零清零，分母上的负反馈项则在嗅到高反感风险时强力打折降权。

由于跨天留存率、人均总消费时长与广告变现收入等线上北极星指标与超参向量 $\boldsymbol{\psi} = [\alpha, \beta, \eta, \gamma, \dots]^\top$ 之间不存在解析导数，一线大厂普遍搭建**黑盒自动超参寻优平台**：将优化目标建模为带护栏约束的帕累托寻优（如在点击率跌幅不超 0.5% 且商业收入不降的约束下最大化人均总时长），在正交实验层划出 5% 探索流量切分为 30 个微实验桶，采用**交叉熵进化搜索（`CEM`）** 或高斯过程贝叶斯优化，每轮从高斯先验采样 30 组超参上线实测数小时，筛选表现最优的前 20% 精英超参重新拟合下一轮高斯均值与协方差，迭代 5～8 轮即可自动收敛至人工难以企及的帕累托最优前沿。

> [!NOTE]
> **🧮 举例手算：调整融分幂次如何在免重训下瞬间扭转线上分发导向？**
>
> 设融分式为 $S = \text{pCTR}^{\alpha} \times \text{pFinish}^{\beta} \times (1 + 2 \cdot \text{pLike})$ ，对比两条候选视频：
> - **视频甲（夸张标题党）**： $\text{pCTR} = 0.20, \text{ pFinish} = 0.25, \text{ pLike} = 0.01$ （互动项 $1.02$ ）；
> - **视频乙（硬核科普干货）**： $\text{pCTR} = 0.09, \text{ pFinish} = 0.81, \text{ pLike} = 0.10$ （互动项 $1.20$ ）。
>
> 当取**浅层冲点击配置** $(\alpha = 1.0, \beta = 0.5)$ 时：
>
> > $\displaystyle S _ {\text{甲}} = 0.20 \times \sqrt{0.25} \times 1.02 = 0.1020 \gt S _ {\text{乙}} = 0.09 \times \sqrt{0.81} \times 1.20 = 0.0972$
>
> 标题党甲排第一；而切换为**深度留存配置** $(\alpha = 1.0, \beta = 1.5)$ 时（ $0.25^{1.5} = 0.125, \text{ } 0.81^{1.5} = 0.729$ ）：
>
> > $\displaystyle S _ {\text{甲}} = 0.20 \times 0.125 \times 1.02 = 0.0255 \lt S _ {\text{乙}} = 0.09 \times 0.729 \times 1.20 = 0.0787$
>
> 硬核科普乙总分瞬间反超甲达 **3.09 倍**，零模型重训即可动态校准全站生态重心。

```mermaid
flowchart LR
    A["统一稀疏 Embedding<br/>+ EPNet 场景门控"] --> B["DCNv2 交叉 + DIN/TWIN 序列<br/>+ STAR 场景独立 PN"]
    B --> C["2 层腾讯 PLE 物理隔离<br/>+ PPNet 个性化门控"]
    C --> D["ESMM / ESCM2<br/>全空间概率链约束"]
    D --> E["连乘幂次 MTF 融分<br/>CEM 帕累托自动搜参"]
```

| 模型架构 | 所属赛道与出处 | 核心数学机制 | 攻克的核心痛点 | 工业适用边界与局限 |
| :--- | :--- | :--- | :--- | :--- |
| **`Shared-Bottom`** | 多目标硬共享基线 | 底层 100% 硬共享，顶层独立轻量塔 | 消除多模型独立部署显存翻倍 | 梯度钝角冲突（ $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt 0$ ）引发负迁移与跷跷板 |
| **`MMoE`** | 多目标软路由<br/>(Google, KDD'18) | $K$ 专家并行 + 每任务专属 `Softmax` 门控 | 打破硬共享刚性耦合 | 全专家开放未切断噪声串扰，易被高频任务绑架或门控坍缩 |
| **`PLE`** | 多目标物理隔离<br/>(腾讯, RecSys'20) | 物理隔离**专属专家**与**共享专家** + 多层渐进提取 | 彻底阻断专属专家跨任务负迁移 | 专家组增多略增算力，同组内需配门控 `Dropout` 防极化 |
| **`ESMM`** | 转化率全空间建模<br/>(阿里, SIGIR'18) | 共享 `Embedding` + 全空间 $p _ {\text{CTCVR}} = p _ {\text{CTR}} \times p _ {\text{CVR}}$ | 攻克 `CVR` 样本选择偏差 `SSB` 与稀疏 `DS` | 低 `pCTR` 区梯度微弱存内生高估偏差，需 `ESCM2` 逆倾向纠偏 |
| **`STAR`** | 多场景星型拓扑<br/>(阿里, CIKM'21) | 权重逐元素乘积 $\mathbf{W} _ s \odot \mathbf{W} _ {\text{shared}}$ + 独立 `PN` | 防止主场景霸权及标准 `BN` 抹平场景分布 | 百级场景下私有矩阵参数膨胀，无样本级细粒度动态性 |
| **`PEPNet`** | 多场景多目标门控<br/>(快手, KDD'23) | $2 \cdot \sigma(\cdot)$ 门控（1.0 中心）+ `SG` 隔离双层调制 | 极低参数同时破解场景与任务双重跷跷板 | 强依赖高区分度先验特征，漏加 `Stop-Gradient` 会污染底层大表 |

---

## 本章核心知识自测与大厂高频面试题

### 题 1：【基础概念自测】硬共享负迁移的梯度判据与 `MMoE`、`PLE` 路由隔离机制对比
请从梯度内积角度说明 `Shared-Bottom` 为何发生负迁移？`MMoE` 与腾讯 `PLE` 在网络拓扑与反向梯度传播路径上有何本质差异？若 `PLE` 出现门控极化坍缩该如何治理？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **梯度钝角冲突判据**：共享底座沿合成负梯度 $-(\mathbf{g} _ A + \mathbf{g} _ B)$ 更新时，任务 $B$ 的一阶损失变化正比于 $-(\Vert \mathbf{g} _ B \Vert _ 2^2 + \langle \mathbf{g} _ A, \mathbf{g} _ B \rangle)$ 。当两任务梯度夹角呈钝角（ $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt 0$ ）且强势任务模长过大令 $\langle \mathbf{g} _ A, \mathbf{g} _ B \rangle \lt -\Vert \mathbf{g} _ B \Vert _ 2^2$ 时，任务 $B$ 损失反升，导致跷跷板效应。
2. **`MMoE` vs `PLE` 本质差异**：`MMoE` 所有专家对所有任务全开放，`Softmax` 权重恒正使冲突梯度持续渗入全部专家，且高频点击任务易垄断专家池；`PLE` 显式物理隔离**任务专属专家**与**共享专家**，任务 $t$ 门控严禁连接其他任务专属专家，保证专属专家 100% 仅受本任务纯净梯度更新，中间层再借全视野共享门控实现深层跨任务正迁移。
3. **防坍缩手段**：对门控 `Softmax` 输出施加 10%～20% 随机 `Dropout` 重归一化、引入批次专家负载均衡熵正则，或采用前期高温退火 `Softmax`。

</details>

---

### 题 2：【笔面试必考手推】`ESMM` 为何严禁直接用除法求 `pCVR`？手推未点击样本反向梯度
既然 `CTR` 与 `CTCVR` 在全曝光空间均有确切标签，为何不能单训两塔后在线直接相除 $\text{pCTCVR} / \text{pCTR}$ ？请推导未点击样本（ $y = 0$ ）对 `CVR` 塔对数几率 $a _ {\text{cvr}}$ 的偏导并说明物理直觉。

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **严禁直接相除的原因**：全曝光空间内绝大多数长尾候选真实 `pCTR` 处于 $10^{-4} \sim 10^{-2}$ 极小量级。独立训练两塔存在微小误差且无 $\hat{y} _ {\text{ctcvr}} \le \hat{y} _ {\text{ctr}}$ 约束，分母微低估而分子微高估即可算出大于 1.0 的非法概率，且极小分母波动会放大商值上千倍导致竞价失控；`ESMM` 用乘法链让 `CVR` 塔经 `Sigmoid` 直接输出天然有界的 $(0, 1)$ 概率且梯度平滑。
2. **未点击样本偏导手推**：未点击时 $y z = 0$ ，单样本损失 $\mathcal{L} _ {\text{CTCVR}} = -\ln(1 - \hat{y} _ {\text{ctr}}\hat{y} _ {\text{cvr}})$ ，其中 $\hat{y} _ {\text{cvr}} = \sigma(a _ {\text{cvr}})$ ：

$\displaystyle \frac{\partial \mathcal{L} _ {\text{CTCVR}}}{\partial a _ {\text{cvr}}} = \frac{\hat{y} _ {\text{ctr}}}{1 - \hat{y} _ {\text{ctr}}\hat{y} _ {\text{cvr}}} \cdot \hat{y} _ {\text{cvr}}(1 - \hat{y} _ {\text{cvr}}) \gt 0$

   该正梯度在梯度下降中自动压低未点击特征盲区虚高的 $\hat{y} _ {\text{cvr}}$ ，赋予 `CVR` 塔全空间受控边界。

</details>

---

### 题 3：【大厂面试高频】`ESMM` 是否真正因果无偏？剖析其内生高估偏差与 `ESCM2` 改进
请剖析为什么 `ESMM` 在全空间训练后依然存在 `pCVR` 内生高估偏差，并阐述 `ESCM2` 如何结合因果推断修正该问题。

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **内生高估与混杂偏差根源**：① 在占全空间绝大多数的低点击率样本（ $\hat{y} _ {\text{ctr}} \sim 10^{-4}$ ）上，未点击样本回传给 `CVR` 塔的正梯度因乘有 $\hat{y} _ {\text{ctr}}$ 而趋近于 0，压制力几乎消失，而被点击子集本身优质高转化拉力强劲，导致全空间 `pCVR` 系统性高估；② 存在同时影响点击与购买的混杂因子，观测条件概率 $P(z = 1 \mid y = 1, \mathbf{x})$ 不等价于反事实因果干预转化率 $P(z = 1 \mid \mathrm{do}(y = 1), \mathbf{x})$ 。
2. **`ESCM2` 逆倾向纠偏**：复用左塔输出的 $\hat{y} _ {\text{ctr}, i}$ 作为样本进入点击集的倾向得分，在点击样本上引入截断逆倾向加权损失 $\mathcal{L} _ {\text{IPS}} = \frac{1}{N}\sum _ {i=1}^N \frac{y _ i}{\max(\hat{y} _ {\text{ctr}, i}, \epsilon)} \mathcal{L} _ {\text{BCE}}(z _ i, \hat{y} _ {\text{cvr}, i})$ （或配合误差插补塔升级为双重稳健 `DR` 损失），在数学期望上严格还原全曝光空间的无偏 `CVR` 风险。

</details>

---

### 题 4：【大厂面试高频】阿里 `STAR` 分区归一化（`PN`）与快手 `PEPNet` 门控设计深意
(1) 为什么多场景混训直接用标准 `BN` 会伤害小场景？`STAR` 的 `PN` 在线上推理时应如何使用统计量？(2) `PEPNet` 为何采用 $2 \cdot \mathrm{Sigmoid}(\cdot)$ 并在门控拼接处施加 `Stop-Gradient`？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **`STAR PN` 原理与推理红线**：标准 `BN` 用主场景主导的全局均值方差强行抹平小场景特有的隐层激活水位先验；`PN` 在训练期按场景 `s` 独立统计滑动均值 $\boldsymbol{\mu} _ s$ 与方差 $\boldsymbol{\sigma} _ s^2$ 。**线上推理严禁拿当前请求单用户的几百个候选现算均值方差**（会抹平高购买力用户整体高激活并破坏概率校准），必须按请求场景 `s` 直接查表使用离线固化的滑动统计量。
2. **`PEPNet` 的 `2·Sigmoid` 与 `Stop-Gradient`**：零均值初始化下 $2 \cdot \sigma(0) = 1.0$ 恰为**恒等映射中心**，消除多层连乘信号萎缩并支持无损热插拔，且以 1.0 为对称支点兼顾放大关键维度（ $(1, 2)$ ）与抑制干扰维度（ $(0, 1)$ ）。`Stop-Gradient` 则阻断轻量门控支路梯度向百亿级共享 `Embedding` 大表倒灌，防止小场景门控噪声污染全局通用表征及自乘二阶训练震荡。

</details>

---

### 题 5：【基础概念自测】线上多目标连乘幂次融分公式设计与 `CEM` 帕累托搜参
线上融分式 $S = \text{pCTR}^{\alpha} \times \text{pFinish}^{\beta} \times (1 + w \cdot \text{pShare})^{\gamma}$ 相比线性加和有何物理优势？稀疏互动项为何必加常数 `1`？线上如何自动调优超参？

<details>
<summary>💡 点击展开参考答案与得分要点</summary>

1. **连乘幂次与加 `1` 偏置优势**：取对数微分可知幂指数 $\alpha, \beta$ 代表脱离绝对量纲束缚的**相对百分比增益弹性**，且连乘具备木桶效应，可一票否决零完播标题党；转发等极稀疏非必选互动加上常数基底 `1` 后，可防止大量无转发习惯的高完播严肃干货因 $\text{pShare} \approx 0$ 被直接乘零清零。
2. **黑盒帕累托自动搜参**：面向不可微的线上留存、总时长与变现护栏，在正交实验层划出小流量切分为数十个参数桶，通过**交叉熵方法（`CEM`）** 或高斯过程贝叶斯优化多轮采样实测，每轮筛选满足护栏且综合收益最优的前 20% 精英超参分布迭代收敛至帕累托最优前沿。

</details>

---

> ⬅️ 上一章：[第 09 章：精排第二维 —— 用户行为序列与万级超长序列建模（DIN、DIEN、SIM 与 TWIN）](./第09章-精排行为序列与万级长序列-DIN与DIEN与TWIN.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 11 章：漏斗最后一站 —— 重排多样性打散（MMR / DPP）与上下文列表建模（PRM）](./第11章-重排多样性打散MMR与DPP及上下文列表PRM.md)
