> ⬅️ 上一章：[第 23 章：论文专题研读（三 · 上）—— 生成式召回开山作 TIGER 与 HSTU 精读](./第23章-生成式前沿论文精读上-TIGER与HSTU.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 25 章：工业在线推理架构、流式特征与新旧范式混合演进](./第25章-工业在线百毫秒服务架构与新旧范式混合演进.md)

# 第 24 章：论文专题研读（三 · 下）—— 快手 OneRec V1 & V2 技术报告精读

在第 21 章中，我们从业务全景的视角梳理了端到端生成式架构如何重塑推荐、搜索与计算广告三大核心阵地；在上一章对 TIGER 与 HSTU 的精读里，我们也看到了学术界如何借助层次化语义 ID 与纯序列化建模打开生成式推荐的大门。然而，从离线公开数据集上的指标提升，到真正接管数亿用户高频刷新的短视频核心主站，中间横亘着极高的系统工程门槛。

2022 至 2024 年间，尽管各大互联网公司纷纷试水生成式推荐，但绝大多数落地形态都颇为保守：仅把生成式模型当作传统召回层中新增的一路分支（往往只占大盘候选不到 5% 的配额），下游依然保留粗排、精排和重排三级判别式漏斗。直到 2025 年，快手团队接连发布《OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment》《OneRec Technical Report》（以下统称 **OneRec-V1**）以及《OneRec-V2 Technical Report》（以下简称 **OneRec-V2**），首次在 **4 亿日活（DAU）** 的短视频单列主站上**彻底取代了沿用十余年的四级级联漏斗**。单一端到端生成模型直接承接亿级核心流量后，不仅推动大盘总观看时长（Watch Time）逆势增长 **1.68%**、App 停留时长（App Stay Time）显著跃升，更将线上推理运营总成本（OPEX）削减至传统级联管线的 **10.6%**。

本章作为第三场前沿论文专题研读的下篇，将以工程解剖的视角，逐层拆解快手团队算清的两笔主站生死账，以及在平衡协同分词、计算架构重构与强化学习后训练三个核心维度上从 V1 到 V2 完成自我迭代的底层数学逻辑与工程取舍。

---

## 24.1 为什么学术界喊了三年生成式推荐，只有 OneRec 真正敢在亿级主站掀掉四级漏斗？

要理解 OneRec 的全套架构取舍，首先必须回答一个战略问题：把生成式模型作为传统漏斗中的一路召回最稳妥，为什么快手一定要推倒召回、粗排、精排与重排的边界，将其彻底合并进单一生成模型？答案取决于工业主站的两笔核心账本。

### 24.1.1 第一笔生死账：传统四级漏斗 50% 的通信搬运税与极低有效 MFU

在传统的「召回（亿 → 万）→ 粗排（万 → 千）→ 精排（千 → 百）→ 重排（百 → 十）」多阶段级联架构中，服务器资源并非主要花在神经网络的矩阵运算上。快手基础设施团队对线上集群做全链路剖析时发现：**整个推荐服务集群中有超过 50% 的 CPU、内存带宽与网络资源被消耗在跨阶段通信、序列化反序列化以及稀疏特征搬运上，真正用于神经网络浮点乘加的有效算力占比极低。**

我们可以用大模型集群的核心效率指标——**模型算力利用率**（Model FLOPs Utilization, `MFU`）来量化这一差距：

$$
\text{MFU} = \frac{\text{模型实际每秒完成的有效浮点运算量}}{\text{GPU 硬件标称峰值浮点算力}}
$$

大语言模型的计算集中在规整的稠密矩阵乘法上，属于典型的计算受限负载，旗舰 GPU 的 `MFU` 通常可达 30%～50% 。而传统判别式推荐漏斗则是极端的**访存与通信受限**负载：
1. **跨微服务 RPC 序列化税**：单次刷新请求需在多路召回、粗排、特征中心、精排和重排节点间经历十余次跨机网络跳转，每次跳转都要对成百上千个候选视频 ID 及附带属性执行打包传输与解包。
2. **海量候选特征查表与拼接**：精排层为了给 500 个候选视频独立打分，必须实时从远程参数服务器拉取这 500 个视频各自的数十组稀疏 `Embedding` 与交叉统计量。GPU 核心大量时间处于空转等待状态，导致传统精排在线推理的真实 `MFU` 常年徘徊在 4%～8% 。

对比单次请求的资源开销即可看清两种落地路径的本质差异：
* **保守叠加方案（生成式召回 + 传统粗精重排）**：新增一路生成式召回做 `Beam Search` 需额外耗费约 20 ms 的 GPU 推理延迟；它产出的几百个候选汇入万级候选池后，下游粗排、精排拉取数千候选特征包的通信与访存开销分毫未减，总硬件成本不降反升。
* **OneRec 端到端替代方案**：请求到达后，系统**仅拉取一次当前用户自身的上下文历史特征**（彻底省去中间环节数千候选视频的特征拉取），在单一 GPU 进程内通过十余步紧凑的自回归矩阵乘法，直接解码输出整屏推荐结果。跨阶段 RPC 通信与候选特征搬运被彻底归零。

凭借这一结构清洗，OneRec 在旗舰 GPU 上将训练 `MFU` 推升至 **23.7%**，在线推理 `MFU` 提升至 **28.8%**（约为传统推荐服务的 4～6 倍），使支撑同等流量的线上运营算力成本（`OPEX`）骤降至传统四级漏斗的 **10.6%**。

### 24.1.2 第二笔生死账：从单品逐个预测（Pointwise）到整屏会话列表生成（Session-wise）

掀掉漏斗的第二个核心动因在于推荐粒度从单品向整屏列表的升维。短视频客户端每次请求通常一次性下发一屏视频（称为一个 **Session**，假设每屏包含 $M=6$ 条视频）。早期生成式工作（如 TIGER）采用**单品下一项预测**（Pointwise Next-Item）训练模型，线上服务时直接从 `Beam Search` 中取概率最高的前 6 条路径拼成一屏。

这种做法在线上会立刻暴露严重缺陷：当用户刚完整看完一条「NBA 三分球集锦」时，单品分布的概率峰值处往往聚集着几十条高度雷同的篮球剪辑。由于 `Beam Search` 各路径独立打分、互不感知，直接取 Top-6 会造成严重的**同质化扎堆**。在传统漏斗中，重排层不得不编写数十条人工硬规则（如同作者隔 4 条、同类目隔 2 条、长短视频交替）强行打散，既割裂了兴趣连贯性，又极易引发规则冲突。

OneRec 直接将生成的基本单元定义为**整屏会话列表（Session-wise List）**。设一屏有序视频列表为 $\mathcal{S} = [v _ 1, v _ 2, \dots, v _ M]$ ，其中第 $m$ 个视频由 $L _ t$ 个层次化语义 Token 组成，记作 $\boldsymbol{s} _ m = [s _ m^1, \dots, s _ m^{L _ t}]$ 。OneRec 将真实高留存会话展平为长度为 $M \times L _ t$ 的连续 Token 流，直接最大化整屏联合自回归条件概率：

$$
P_\theta(\mathcal{S} \mid \mathcal{H}_u) = \prod_{m=1}^{M} \prod_{l=1}^{L_t} P_\theta\left(s_m^l \middle| \boldsymbol{s}_1, \dots, \boldsymbol{s}_{m-1}, s_m^1, \dots, s_m^{l-1}, \mathcal{H}_u\right)
$$

注意条件项中的先序视频 $\boldsymbol{s} _ 1, \dots, \boldsymbol{s} _ {m-1}$ ：当解码器生成本屏第 2 个视频时，因果自注意力已经完整看见了排在第 1 位的视频 $\boldsymbol{s} _ 1$ 。模型从海量高质量会话日志中自发习得了整屏内容的编排节奏——例如首条放置强吸引力的 15 秒高燃短片留住用户，次条顺滑衔接同领域的 60 秒深度解说，第三条适度穿插相邻泛娱乐内容缓解审美疲劳，在单一概率分布内端到端统一了准确性与多样性。

> [!IMPORTANT]
> 只有同时算赢「免除跨阶段特征搬运税（降本近 90%）」与「整屏会话级上下文自回归编排（超越单品打分加规则重排）」这两笔账，生成式推荐才真正具备了在亿级主站替代传统四级漏斗的工程可行性。


<p align="center">
  <img src="../assets/papers/onerec-v1.png" alt="图 24-1b：快手 OneRec 技术报告全景系统架构原图" width="90%"/>
</p>
<p align="center"><sub>图 24-1b：快手 OneRec 技术报告全景系统架构原图</sub></p>


---

## 24.2 精读核心一：平衡协同语义分词（Balanced RQ-KMeans）与多尺度用户序列编码

确立端到端整屏生成的顶层框架后，OneRec 需要解决输入与输出两端的表征基建：**如何将平台上数十亿量级且实时上新的短视频离散化为结构优良的语义 ID，同时将重度用户高达 10 万条的历史记录装入有限的上下文窗口？**

### 24.2.1 传统 RQ-VAE 的沙漏瓶颈与前缀树坍缩

在第 19 章与第 23 章中，我们学过端到端残差量化自编码器（`RQ-VAE`）。但当快手团队在十亿级短视频库上直接运行标准 `RQ-VAE` 时，遇到了严重的**沙漏瓶颈**（Hourglass Phenomenon）与**桶容量失衡**：

1. **中间层信息熵收窄与码本坍缩**：短视频内容呈极强的幂律聚集（如热门音乐跟拍扎堆）。第一层量化减去粗类中心后，海量视频的第二层残差高度聚集在少数主方向附近。无容量约束的最近邻分配会导致 80% 以上的残差涌向极少数高频码字，其余码字大量闲置。信息流在中间层急剧收窄，犹如两头宽、腰部极细的沙漏，严重限制了语义 ID 的区分上限。
2. **在线 `Beam Search` 畸变**：以 $L _ t=3$ 层、每层词表 $N _ t=8192$ 编码十亿视频为例，理想均匀分布下每个二级前缀桶 `[s^1, s^2, *]` 平均仅容纳十余个视频，第 3 层足以精确锚定单品。一旦分桶失衡，某个热门二级前缀下可能挤进 **50 万个视频**，而冷门前缀下仅有 **10 个视频**。在线执行束宽 $B=128$ 的前缀树受限 `Beam Search` 时：一方面，踏入 50 万视频拥挤桶后，第 3 层 8192 个码字远不足以区分个体，爆发严重的 **ID 碰撞**；另一方面，热门巨型桶因累积了极高的边际先验概率，前两步解码就会将 128 个搜索槽位悉数霸占，致使冷门桶内的优质长尾视频被提前剪枝出局。
3. **重训导致全库 ID 漂移**：`RQ-VAE` 的编码器与码本紧耦合，每次微调模型参数都会引起存量十亿视频的语义 ID 大面积跳变，导致下游生成主模型失效。

### 24.2.2 协同多模态对比对齐与残差均衡聚类（Balanced RQ-KMeans）

OneRec-V1 采用「表征学习与离散聚类解耦」的两阶段管线彻底攻克了上述难题。

**阶段一：协同感知的多模态表征学习**。纯视觉文本特征无法刻画「画面不同但常被同一批用户连续消费」的协同关联。OneRec 将视频的标题、标签、语音转文字（ASR）、图像转文字（OCR）、封面与采样帧输入视觉语言模型（如 `miniCPM-V-8B`）提取 1280 个 Token 向量，经 `QFormer`（4 个可学习查询向量）压缩为紧凑表征 $\tilde{\boldsymbol{M}} _ i$ 。随后从用户交互中抽取高协同共现的正样本视频对 $(i, j) \in \mathcal{B}$ ，施加对比学习损失（并联合标题生成辅助损失防止内容语义退化）：

$$
\mathcal{L}_{\text{I2I}} = -\frac{1}{|\mathcal{B}|} \sum_{(i,j) \in \mathcal{B}} \ln \frac{\exp\left(\text{sim}(\tilde{\boldsymbol{M}}_i, \tilde{\boldsymbol{M}}_j) / \tau\right)}{\sum_{(i',j') \in \mathcal{B}} \exp\left(\text{sim}(\tilde{\boldsymbol{M}}_i, \tilde{\boldsymbol{M}}_{j'}) / \tau\right)}
$$

**阶段二：严格配额约束的 `Balanced RQ-KMeans`**。获得连续向量集 $\mathcal{R}^{(1)} = \lbrace \tilde{\boldsymbol{M}} _ i \rbrace _ {i=1}^{|\mathcal{V}|}$ 后，OneRec 在每层残差空间执行带**严格簇大小等式约束**的均衡 K-Means（ $L _ t=3, N _ t=8192$ ），强制第 $l$ 层每个聚类中心 $\boldsymbol{c} _ k^{(l)}$ 分配到的物品容量严格等于均匀配额 $w = |\mathcal{V}| / N _ t$ ：

$$
\min_{\lbrace \boldsymbol{c}_k^{(l)}\rbrace , \boldsymbol{A}^{(l)}} \sum_{i=1}^{|\mathcal{V}|} \sum_{k=1}^{N_t} A_{i,k}^{(l)} \left\Vert \mathcal{R}_i^{(l)} - \boldsymbol{c}_k^{(l)} \right\Vert _2^2
$$

$$
\text{s.t.} \quad A_{i,k}^{(l)} \in \lbrace 0, 1\rbrace , \quad \sum_{k=1}^{N_t} A_{i,k}^{(l)} = 1 \text{ } (\forall i), \quad \sum_{i=1}^{|\mathcal{V}|} A_{i,k}^{(l)} = w = \frac{|\mathcal{V}|}{N_t} \text{ } (\forall k)
$$

迭代求解时，各质心按欧氏距离由近及远依次认领最近的未分配物品，一旦满额 $w$ 即停止纳新，迫使扎堆的热门样本自动分流至邻近次优质心；随后更新质心均值并将残差 $\mathcal{R} _ i^{(l+1)} = \mathcal{R} _ i^{(l)} - \boldsymbol{c} _ {s _ i^l}^{(l)}$ 传至下一层。新视频上线时无需重训码本，仅需三次最近邻向量检索即可实时获取稳定的语义 ID。

**手算算例：普通聚类 vs. 均衡聚类的前缀树分叉对比**

设有 $|\mathcal{V}| = 9$ 个一维视频向量 $\mathcal{R}^{(1)} = \lbrace 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 5.0, 5.2, 9.0 \rbrace$ （前 6 个为扎堆的热门视频），用 $L _ t=2$ 层、每层 $N _ t=3$ （理论容量 $3^2=9$ ）构建语义 ID：
* **普通无约束 K-Means**：第 1 层三个质心收敛至 1.25（吞入 **6 个**视频）、5.10（**2 个**）、9.00（**1 个**），分桶畸变为 `6 : 2 : 1`，层信息熵降至 $-\frac{6}{9}\log _ 2\frac{6}{9} - \frac{2}{9}\log _ 2\frac{2}{9} - \frac{1}{9}\log _ 2\frac{1}{9} \approx \mathbf{1.22\text{ bits}}$ 。进入第 2 层后，前缀 `[1, *]` 下的 6 个视频只能分配 3 种后缀（`[1,1]`, `[1,2]`, `[1,3]`），根据抽屉原理**必然产生至少 3 次以上 ID 碰撞**，而前缀 `[3, *]` 下有 2 个分支彻底空置。
* **OneRec Balanced RQ-KMeans**：强制每簇配额 $w = 9 / 3 = \mathbf{3}$ 。第 1 层质心 1 认领 $\lbrace 1.0, 1.1, 1.2 \rbrace$ 后即满额关门，迫使 $\lbrace 1.3, 1.4, 1.5 \rbrace$ 分流至质心 2，其余 $\lbrace 5.0, 5.2, 9.0 \rbrace$ 归入质心 3。一级桶严格呈 **`3 : 3 : 3`**，信息熵拉满至理论最大值 $\log _ 2 3 \approx \mathbf{1.585\text{ bits}}$ 。第 2 层残差继续按 $w=3$ 均分，9 个视频完美映射为 **9 个零冲突、树宽严格均等的语义 ID**。

### 24.2.3 多尺度四通路用户编码与十万级终身序列两级压缩

在用户侧，重度用户的历史交互长达 $|D| \le 100,000$ 条。OneRec-V1 设计了覆盖不同时间尺度的四通路编码结构：

```mermaid
flowchart TD
    subgraph Input["快手用户全周期多源异构数据"]
        U["静态基础画像<br/>UID / 年龄 / 性别 / 地域"]
        S["短期高频实时流 (最近 L_s = 20 次)<br/>含完播 / 秒滑 / 点踩等全量实时反馈"]
        P["高价值正反馈流 (最近 L_p = 256 次)<br/>筛选点赞 / 关注 / 转发 / 深度长播物品"]
        L["超长终身历史库 (高达 |D| = 100,000 条)<br/>跨年度全量观看足迹"]
    end

    U -->|"两层 Dense 映射"| HU["静态表示 h_u (1 × d_model)"]
    S -->|"多属性拼接 + MLP"| HS["短期意图表示 h_s (20 × d_model)"]
    P -->|"多属性拼接 + MLP"| HP["中期偏好表示 h_p (256 × d_model)"]

    L -->|"第一级: 立方根分层 K-Means<br/>K = floor(|D|^(1/3)) 选中心代表物"| L1["去重代表物品集 (≤ 2000 条)"]
    L1 -->|"第二级: QFormer 交叉注意力<br/>128 个可学习 Query 向量汇聚"| HL["终身兴趣表示 h_l (128 × d_model)"]

    HU & HS & HP & HL -->|"序列拼接 + 位置编码"| Z["多尺度上下文序列 (1+20+256+128 = 405 Tokens)"]
```

四条通路各司其职：
1. **静态特征通路**：映射用户基础画像，得到 $\boldsymbol{h} _ u \in \mathbb{R}^{1 \times d _ {\text{model}}}$ ；
2. **短期行为通路（** $L _ s = 20$ ）：无差别收录最近 20 次交互（含视频时长、播放时长及点赞、秒滑、点不喜欢等全部正负动作），捕捉毫秒级即时意图转向，得到 $\boldsymbol{h} _ s \in \mathbb{R}^{20 \times d _ {\text{model}}}$ ；
3. **正反馈通路（** $L _ p = 256$ ）：提取最近 256 次高参与度正向交互，刻画稳定的中期兴趣基本盘，得到 $\boldsymbol{h} _ p \in \mathbb{R}^{256 \times d _ {\text{model}}}$ ；
4. **超长终身通路（Lifelong Pathway，** $10^5 \to 128$ ）：采用**两级分层压缩**——先按历史长度的立方根动态设定簇数 $\lfloor \sqrt[3]{|D|} \rfloor$ 执行分层 K-Means 聚类，挑选最靠近簇中心的代表物品将 10 万条冗余记录去重提纯至 2000 条以内；再用 `QFormer` 的 128 个可学习查询向量对这 2000 条代表序列做单向交叉注意力（复杂度从 $O(2000^2)$ 降至 $O(128 \times 2000)$ ），凝练为 $\boldsymbol{h} _ l \in \mathbb{R}^{128 \times d _ {\text{model}}}$ 。

四路拼接后送入 `Transformer Encoder` 与稀疏 `MoE Decoder`。OneRec-V1 借此成功在主站跑通了端到端闭环。然而，当团队试图将模型参数向数十亿规模扩展以验证 `Scaling Law` 时，却撞上了 `Encoder-Decoder` 架构严重的算力分配失衡瓶颈。

---

## 24.3 精读核心二：从 OneRec-V1 到 OneRec-V2 的架构自我革命（为什么砍掉 98% 算力的 Encoder？）

机器翻译任务中输入与输出序列长度大致为 $1:1$ ，`Encoder-Decoder` 算力分配十分均衡。但在工业生成式推荐中，用户历史特征扩展后的上下文长度 $N _ {\text{ctx}}$ 往往达数百乃至上千步，而解码单个目标物品的自回归输入 `[BOS, s^1, s^2]` 仅有区区 $N _ {\text{dec}} = 3$ 个语义 Token（即便整屏也仅十余步），输入与输出长度悬殊高达 $100:1$ **以上**。

<p align="center"><img src="../assets/stage4/ch24-onerec-v1-vs-v2-flops.svg" alt="OneRec-V1 与 OneRec-V2 架构演进及 FLOPs 算力分布对比" width="92%"/></p>
<p align="center"><em>图 24-1：OneRec-V1（重型编码器吞噬 97.66% 算力）与 OneRec-V2（Lazy Decoder-Only 削减 94% 计算开销并将算力聚焦于目标生成端）架构对比</em></p>

### 24.3.1 定量 FLOPs 账本手算：为什么 V1 的 Decoder 一直在「饿肚子」？

我们按矩阵乘法准则（ $(N \times d _ {\text{in}})$ 乘 $(d _ {\text{in}} \times d _ {\text{out}})$ 计 $2 N d _ {\text{in}} d _ {\text{out}}$ FLOPs）核算隐层维度为 $d$ 、FFN 维度为 $4d$ 的单样本前向计算账本：
* **单层 `Encoder`（长度** $N _ {\text{ctx}}$ ）：自注意力 Q/K/V/O 投影（ $8 N _ {\text{ctx}} d^2$ ）+ 注意力矩阵乘（ $4 N _ {\text{ctx}}^2 d$ ）+ FFN（ $16 N _ {\text{ctx}} d^2$ ），合计 $24 N _ {\text{ctx}} d^2 + 4 N _ {\text{ctx}}^2 d$ 。
* **单层 `Decoder`（目标长度** $N _ {\text{dec}}$ ）：因果自注意力（ $8 N _ {\text{dec}} d^2 + 4 N _ {\text{dec}}^2 d$ ）+ 目标端 FFN（ $16 N _ {\text{dec}} d^2$ ）+ 交叉注意力 Query/Out 投影与点积（ $4 N _ {\text{dec}} d^2 + 4 N _ {\text{dec}} N _ {\text{ctx}} d$ ）。此外还藏着一个极易被忽视的算力黑洞：**每层 Decoder 的 Cross-Attention 都必须把长度为** $N _ {\text{ctx}}$ **的编码器输出用本层专属矩阵** $W _ K^{(l)}, W _ V^{(l)}$ **重新做一次线性投影，单层开销高达** $4 N _ {\text{ctx}} d^2$ ！

**手算算例：1B 参数规模下的算力分配失衡**

取对称 1B 级配置： $L _ {\text{enc}} = L _ {\text{dec}} = 12$ 层， $d = 2048$ （ $d^2 \approx 4.194 \times 10^6$ ），上下文长度 $N _ {\text{ctx}} = 512$ ，单目标解码长度 $N _ {\text{dec}} = 3$ 。

首先核算不直接产生任何预测损失梯度的**上下文相关总开销**（12 层 Encoder 主干加上 12 层 Decoder 中对 512 个上下文向量的重复 KV 线性投影）：

$$
\text{FLOPs}_{\text{ctx}} = 12 \times \left(24 \times 512 \times d^2 + 4 \times 512^2 \times d\right) + 12 \times \left(4 \times 512 \times d^2\right) = 644.28\text{ G} + 103.08\text{ G} = \mathbf{747.36\text{ GFLOPs}}
$$

再核算真正作用在 $N _ {\text{dec}} = 3$ 个目标语义 Token 上的**解码决策开销**（含输出词表头 $N _ t = 8192$ ）：

$$
\text{FLOPs}_{\text{target}} = 12 \times \left(28 \times 3 \times d^2 + 4 \times 3^2 \times d + 4 \times 3 \times 512 \times d\right) + 2 \times 3 \times d \times 8192 \approx 4.38\text{ G} + 0.10\text{ G} = \mathbf{4.48\text{ GFLOPs}}
$$

对比结果一目了然：无直接监督损失的上下文处理吞噬了超过 99% 的计算量（计入多品摊销与实际稀疏结构后，OneRec-V2 原报告实测编码端仍吞噬了 **97.66%** 的总 FLOPs），而真正承载生成损失梯度、决定推荐质量的解码端仅分到 **2.34%** 的算力。扩充模型参数时，新增容量几乎全贴在了历史特征自注意力上，负责生成决策的 Decoder 长期处于容量饥饿状态。

> [!WARNING]
> **为什么不能直接照搬大语言模型的标准 `Prefix Decoder-Only` 架构？**
> 若像 GPT 那样把 512 个历史上下文 Token 与 3 个目标 Token 拼成 515 长序列送入标准 `Decoder-Only` 模型，那 512 个不计算预测损失的历史 Token 依然要逐层穿过全部自注意力与庞大的 FFN/MoE 网络，98% 的算力浪费丝毫不会减少。

### 24.3.2 OneRec-V2 `Lazy Decoder-Only` 的三刀手术

为此，OneRec-V2 提出了 **`Lazy Decoder-Only`（惰性纯解码器）** 架构，核心原则是将接近 100% 的矩阵乘算力集中到真正产生梯度的目标物品 Token 上：

1. **第一刀：砍掉自注意力 Encoder，代之以极轻量 `Context Processor`**。
   所有异构用户历史特征拼接后不再执行任何自注意力，仅通过一次轻量映射将每个上下文位置投射至窄维度 $d _ {\text{context}}$ ：

$$
d_{\text{context}} = S_{kv} \cdot L_{kv} \cdot G_{kv} \cdot d_{\text{head}}
$$

   其中 $d _ {\text{head}}$ 为注意力头维度， $G _ {kv}$ 为分组查询注意力（`GQA`）的键值头组数， $L _ {kv}$ 为跨层共享的键值层组数， $S _ {kv} \in \lbrace 1, 2 \rbrace$ 为键值分离系数（ $S _ {kv}=2$ 表示 K、V 独立切片； $S _ {kv}=1$ 表示 K 与 V 直接共用同一向量）。将输出沿通道切分为 $L _ {kv} \cdot S _ {kv}$ 组后，仅经过无矩阵乘的 `RMSNorm` 即可生成静态键值对：

```math
\boldsymbol{k}_l = \text{RMSNorm}_{k,l}\left(\boldsymbol{C}_{l \cdot S_{kv}}\right), \qquad \boldsymbol{v}_l = \begin{cases} \text{RMSNorm}_{v,l}\left(\boldsymbol{C}_{l \cdot S_{kv} + 1}\right), & S_{kv} = 2 \\ \boldsymbol{k}_l, & S_{kv} = 1 \end{cases}
```

   例如取 $d _ {\text{head}}=128, G _ {kv}=2$ ，在极致共享配置 $L _ {kv}=1, S _ {kv}=1$ 下， $d _ {\text{context}} = 1 \times 1 \times 2 \times 128 = \mathbf{256}$ ，每个上下文位置仅需一个 256 维窄向量即可喂饱全网所有解码层。

2. **第二刀：`Lazy Cross-Attention`（跨层只读共享 KV + 零线性投影 + GQA）**。
   主干网络仅输入目标物品序列 $\boldsymbol{h}^{(0)} = \text{Embed}([\text{BOS}, s^1, s^2]) \in \mathbb{R}^{3 \times d _ {\text{model}}}$ 。在第 $l$ 层 `Lazy Decoder Block` 中，依次执行惰性交叉注意力、因果自注意力与 FFN/MoE：

$$
\boldsymbol{h}_{\text{cross}}^{(l)} = \boldsymbol{h}^{(l-1)} + \text{LazyCrossAttn}\left(\text{RMSNorm}(\boldsymbol{h}^{(l-1)}), \boldsymbol{k}_{l_{kv}}, \boldsymbol{v}_{l_{kv}}\right)
$$

$$
\boldsymbol{h}_{\text{self}}^{(l)} = \boldsymbol{h}_{\text{cross}}^{(l)} + \text{CausalSelfAttn}\left(\text{RMSNorm}(\boldsymbol{h}_{\text{cross}}^{(l)})\right), \qquad \boldsymbol{h}^{(l)} = \boldsymbol{h}_{\text{self}}^{(l)} + \text{FFN/MoE}^{(l)}\left(\text{RMSNorm}(\boldsymbol{h}_{\text{self}}^{(l)})\right)
$$

   其中 $l _ {kv} = \lfloor (l-1) \cdot L _ {kv} / N _ {\text{layer}} \rfloor$ 。`LazyCrossAttn` 直接只读引用预计算好的 $(\boldsymbol{k} _ {l _ {kv}}, \boldsymbol{v} _ {l _ {kv}})$ ，**彻底废除了每层对长上下文的** $W _ K, W _ V$ **矩阵重投影**。消融实验证实，即便全网共用唯一一组键值（ $L _ {kv}=1, S _ {kv}=1$ ），收敛损失也几乎无损——因为目标 Token 的 Query 在逐层演化并反复读取历史 KV 的过程中，已作为中转媒介隐式完成了多跳历史特征交互。

3. **第三刀：算力直降 94%，释放 8B 参数规模下的幂律 `Scaling Law`**。
   在同为 **1B 参数** 的基准对比中，V1 `Encoder-Decoder` 单样本耗费 **296.36 GFLOPs**（收敛损失 **3.28**），而 V2 `Lazy Decoder-Only` 仅耗费 **18.89 GFLOPs**（**计算开销降低 94%，训练资源节约 90%**），且因 1B 参数全部集中于生成决策端，收敛损失进一步优化至 **3.27**。借此红利，OneRec-V2 从 `0.1B` 一路扩展至 **`8B`**，验证了清晰的幂律 `Scaling Law`：

$$
\hat{L}(N) = E + \frac{A}{N^\alpha}, \qquad \left(E = 3.13, A = 3660, \alpha = 0.489\right)
$$

   线上主力形态采用总参数 **4B、每次仅激活 0.5B 的稀疏 `MoE`**，收敛损失达 **3.22**，以 `0.5B` 的推理开销击败了 `2B` 稠密模型（损失 3.23）。

---

## 24.4 精读核心三：后训练强化学习进化史（从离线 DPO 偏好对到在线强化学习对齐与奖励黑客防御）

架构革新解决了算力与模型容量问题，但如果仅靠最大似然 `Next-Token Prediction`（NTP）完成预训练就直接上线，其核心时长指标往往只能与旧漏斗持平。真正让 OneRec 大幅超越传统体系的胜负手，在于后训练（Post-Training）强化学习闭环。

<p align="center"><img src="../assets/stage4/ch24-onerec-rl-alignment-loop.svg" alt="OneRec 后训练强化学习三阶段进化闭环与三大工业护栏" width="92%"/></p>
<p align="center"><em>图 24-2：OneRec 从有偏日志模仿预训练、离线 P-Score 自举对齐（警惕 Reward Hacking）到真实在线反馈驱动 GBPO 强化学习的进化闭环</em></p>

### 24.4.1 为什么纯模仿预训练（NTP）无法超越旧漏斗？

预训练阶段最小化的交叉熵损失 $\mathcal{L} _ {\text{NTP}} = -\sum _ {j=0}^{L _ t-1} \ln P _ \theta(s _ m^{j+1} \mid \boldsymbol{s} _ m^{\le j}, \mathcal{H} _ u)$ 拟合的是历史曝光点击日志 $\mathcal{D} _ {\text{log}}$ 。然而， $\mathcal{D} _ {\text{log}}$ 是由**旧的四级级联漏斗筛选放行后产出的有偏次优示范**。在因果与强化学习视角下，纯最大似然训练属于离线模仿学习（行为克隆），存在三重固有天花板：
1. **未曝光空间探索盲区**：被旧召回或粗排误杀的高潜长尾视频在日志中出现概率为 0，模仿者永远无法超越旧系统这位次优老师；
2. **多目标价值抹平**：勉强观看 5 秒的普通点击与完整观看 2 分钟并点赞转发的深度交互，在交叉熵中的监督权重完全一致，无法做多目标全局寻优；
3. **缺乏显式负反馈压制**：仅推高历史正样本概率，未对引起秒滑或点踩的劣质推荐施加定向排斥。

### 24.4.2 OneRec-V1：多目标 `P-Score` 奖励系统、防挤压护栏与 IPA / ECPO

推荐系统的特殊难点在于每次请求只能向用户展示唯一的一组列表，无法直接获取同一时刻下的成对反事实真实反馈。OneRec-V1 构建了三层离线奖励与自举采样机制：

1. **个性化多目标 `P-Score` 奖励网络**：摒弃千人一面的手工加权公式，基于 SIM 长序列多塔结构分别为 `CTR`、`LVTR`（有效观看）、`LTR`（点赞）、`VTR`（时长）等建立辅助塔，再将各塔隐状态连同用户、物品表征输入顶层 `MLP`，学习输出针对具体用户的个性化综合偏好分 $r _ i = \text{P-Score}(u, o _ i)$ 。同时支持将**工业生态治理**无缝融入奖励：例如当病毒式标题党内容农场（ $I _ {\text{viral}}$ ）曝光超标时，直接对其奖励乘以降权系数 $\alpha \in (0, 1)$ ，线上实测在核心时长不降的前提下将内容农场曝光压降了 **9.59%**。
2. **防挤压效应（Squeezing Effect）的格式规范化奖励**：语义编码空间 $N _ t^{L _ t}$ 远大于实际物品数，包含大量无对应视频的非法语义 ID。引入强化学习后，当对低分合法物品施加负优势压制时，概率质量向极少数头部最优输出 $o^{\ast}$ 剧烈收缩，会把部分普通合法 Token 的概率挤压到与非法乱码相近的极低水位，导致非法序列生成率飙升。为此，V1 专门抽样执行合法性强化对齐：对命中真实视频库的合法样本赋优势 +1，对非法样本直接丢弃而不施加负梯度挤压，保障了极高的映射合法率。
3. **从自举 `DPO`（IPA）到早期裁剪优化 `ECPO`**：对同一用户上下文 $u$ ，利用当前策略 `Beam Search` 采样 $G$ 个候选交由 `P-Score` 打分。初版 IPA 挑选最高分 $o _ w$ 与最低分 $o _ l$ 构造偏好对做迭代 `DPO` 训练：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(u, o_w, o_l)} \left[ \ln \sigma \left( \beta \ln \frac{\pi_\theta(o_w \mid u)}{\pi_{\text{ref}}(o_w \mid u)} - \beta \ln \frac{\pi_\theta(o_l \mid u)}{\pi_{\text{ref}}(o_l \mid u)} \right) \right]
$$

   完整版技术报告进一步升级为利用全部 $G$ 个样本组内标准化优势 $A _ i = (r _ i - \mu _ r)/\sigma _ r$ 的 **`ECPO`（Early Clipped GRPO）**。针对原始 `GRPO` 在负优势（ $A _ i < 0$ ）且策略比率 $\pi _ \theta / \pi _ {\theta _ {\text{old}}} \gg 1$ 时因乘积更负而逃脱 $\min$ 裁剪引发的梯度爆炸，`ECPO` 引入 $\delta > 0$ 对分母做早期封顶修正：

$$
\mathcal{J}_{\text{ECPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \min \left( \frac{\pi_\theta(o_i \mid u)}{\pi_{\theta_{\text{old}}}'(o_i \mid u)} A_i,\text{ clip}\left(\frac{\pi_\theta(o_i \mid u)}{\pi_{\theta_{\text{old}}}'(o_i \mid u)}, 1-\epsilon, 1+\epsilon\right) A_i \right) \right]
$$

$$
\pi_{\theta_{\text{old}}}'(o_i \mid u) = \max \left( \frac{\text{sg}(\pi_\theta(o_i \mid u))}{1 + \epsilon + \delta}, \pi_{\theta_{\text{old}}}(o_i \mid u) \right)
$$

### 24.4.3 OneRec-V2：根治 `Reward Hacking`，迈向真实在线反馈与 `GBPO`

当 V2 解码器扩展至数 B 规模后，依赖离线 `P-Score` 暴露出致命的**奖励黑客陷阱（`Reward Hacking`）**：`P-Score` 终究只是有限历史分布上的近似代理模型，强大的生成解码器在多轮 RL 寻优中会专门搜寻 `P-Score` 的分布外高估盲区「刷出虚假高分」，导致离线奖励曲线一路飙升、线上真实用户留存反而下滑；同时离线多候选采样加打分的算力开销也拖慢了热点响应。

随着 OneRec 在主站全量部署，4 亿真实用户的实时交互流成为可观测信号——**直接用真实人类反馈替代离线奖励模型，从根源上消灭了任何刷分漏洞**。为解决真实反馈落地中的两大障碍，OneRec-V2 提出了两项关键机制：

#### 1. 时长感知奖励塑形（Duration-Aware Reward Shaping）

原始播放秒数 $p _ i$ 存在严重的长视频偏置（3 分钟视频随便看 25 秒就划走，秒数仍高于 12 秒精品短视频的完整完播）。V2 通过三步完成个性化去偏：
* **对数时长分桶**：适应视频总时长 $d$ 的长尾分布，映射至离散时长桶 $b = \mathcal{F}(d) = \lfloor \log _ \beta(d + \epsilon) \rfloor$ ，让同量级时长视频同台对比；
* **同桶历史百分位计算**：在该用户 $u$ 于桶 $b$ 内的历史播放时长集 $P _ {u,b}$ 中，计算当前播放时长 $p _ i$ 的经验百分位 $q _ i$ ：

$$
q_i = \frac{\left|\lbrace p_j \in P_{u,b} \mid p_j \le p_i\rbrace \right|}{|P_{u,b}|}
$$

* **去噪优势分配**：仅取桶内排名前 25%（ $q _ i > \tau _ B = 0.75$ ）且无负反馈的样本赋正优势 +1，触发显式负反馈（ $neg _ i = 1$ ，如点不喜欢）赋 -1，其余模糊中间样本置 0 过滤：

```math
A_i = \begin{cases} +1, & q_i > \tau_B \text{ 且} \text{ } neg_i = 0 \\ -1, & neg_i = 1 \\ 0, & \text{其他情况} \end{cases}
```

#### 2. 有界梯度策略优化 `GBPO`（Gradient-Bounded Policy Optimization）

在线同策略（或混合管线基准）样本的策略比率恰好为 $\pi _ \theta / \pi _ {\theta _ {\text{old}}} = 1.0$ ，处于 $[1-\epsilon, 1+\epsilon]$ 中心，**传统 `PPO / GRPO / ECPO` 的裁剪机制完全休眠**。此时目标对参数的梯度为：

$$
\frac{\partial \mathcal{J}^i(\theta)}{\partial \theta} = -A_i \cdot \frac{1}{\pi_\theta(o_i \mid u)} \frac{\partial \pi_\theta(o_i \mid u)}{\partial \theta}
$$

当当前 Token 概率 $\pi _ \theta$ 很小时：对正样本（ $A _ i=+1$ ）， $1/\pi _ \theta$ 较大能提供充沛拉升动力；但**对负样本（** $A _ i=-1$ **），其概率本已接近 0、下行空间极小，系数** $1/\pi _ \theta$ **却会放大数百上千倍引发灾难性梯度爆炸**！

借鉴二元交叉熵（`BCE`）负样本损失 $-\ln(1 - \pi _ \theta)$ 求导分母为 $1 - \pi _ \theta$ （当 $\pi _ \theta \to 0$ 时分母趋于 1 极其稳定）的优良性质，`GBPO` 取消硬截断（保留 100% 样本探索梯度），直接用 `BCE` 稳态包络构造非对称有界分母：

```math
\mathcal{J}_{\text{GBPO}}(\theta) = -\mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{\pi_\theta(o_i \mid u)}{\pi_{\theta_{\text{old}}}'(o_i \mid u)} \cdot A_i \right], \qquad \pi_{\theta_{\text{old}}}'(o_i \mid u) = \begin{cases} \max\left(\pi_{\theta_{\text{old}}},\text{ sg}(\pi_\theta)\right), & A_i \ge 0 \\ \max\left(\pi_{\theta_{\text{old}}}, 1 - \text{sg}(\pi_\theta)\right), & A_i < 0 \end{cases}
```

**手算算例：时长感知塑形与 GBPO 稳态梯度验证**

设 $\beta = 2, \epsilon = 0, \tau _ B = 0.75$ 。用户小张刷到两条视频：
* **视频甲**（总长 $d=12\text{ s}$ ）：落入桶 $b = \lfloor \log _ 2 12 \rfloor = 3$ 。小张在 3 号桶历史播放记录为 $\lbrace 2,3,4,5,6,8,9,11 \rbrace\text{ s}$ ，本次完整看完 $p _ {\text{甲}}=12\text{ s}$ （无负反馈），桶内百分位 $q _ {\text{甲}} = 8/8 = 1.0 > 0.75 \implies A _ {\text{甲}} = \mathbf{+1}$ 。
* **视频乙**（总长 $d=150\text{ s}$ ）：落入桶 $b = \lfloor \log _ 2 150 \rfloor = 7$ 。小张看了 $p _ {\text{乙}}=20\text{ s}$ （绝对秒数大于视频甲的 12 s！）后点「不喜欢」（ $neg _ {\text{乙}}=1$ ），被精准赋优势 $A _ {\text{乙}} = \mathbf{-1}$ 。
* **对比视频乙（** $A _ {\text{乙}}=-1$ **）在** $\pi _ {\theta _ {\text{old}}} = \pi _ \theta = 0.01$ **时的梯度权重系数**：
  在 `PPO / ECPO` 下，比率 1.0 不触发任何裁剪， $\nabla _ \theta \pi _ \theta$ 前的排斥放大系数为 $1 / 0.01 = \mathbf{100.0\text{ 倍}}$ ；而在 `GBPO` 下，负优势分母变为 $\max(0.01, 1 - 0.01) = 0.99$ ，梯度系数立刻收敛为：

$$
W_{\text{GBPO}} = \frac{|A_{\text{乙}}|}{\max(\pi_{\theta_{\text{old}}}, 1 - \pi_\theta)} = \frac{1}{0.99} \approx \mathbf{1.01\text{ 倍}}
$$

### 24.4.4 线上 A/B 真实收益与落地边界

在快手与快手极速版 4 亿日活主站全流量实测中，OneRec-V1 推动总观看时长（`Watch Time`）大幅提升 **+1.68%**；OneRec-V2 在此高基线上将北极星指标 **App 总停留时长（`App Stay Time`）** 再度推高 **+0.467%** 与 **+0.741%**，同时将运营算力成本（`OPEX`）压缩至传统漏斗的 **10.6%**。

> [!TIP]
> **客观审视端到端生成架构的工程边界**：OneRec 并非万能银弹。在**秒级突发新闻极冷启动**（模型权重尚未见过全新事件后缀组合）、**确定性刚性业务规则与广告精确竞价拍卖（`GSP/VCG`）植入**（需借助动态前缀树掩码或后置校验层）以及**全库码本定期重聚类引发的模型词表热迁移**上，纯生成式架构仍存在运维摩擦，这也催生了下一章将要详解的新旧混合推理架构。

<p align="center">
  <img src="../assets/plots/ch24_onerec_flops_and_gbpo_stability.png" alt="图 24-4a：快手 OneRec V1 → V2 编解码算力重分配对比（左）与 V2 GBPO 有界梯度包络抑制低概率负例梯度爆炸曲线（右）" width="94%"/>
</p>
<p align="center"><sub>图 24-4a：快手 OneRec V1 → V2 编解码算力重分配对比（左）与 V2 GBPO 有界梯度包络抑制低概率负例梯度爆炸曲线（右）</sub></p>


---

## 本章总结

纵观快手 OneRec V1 至 V2 的技术演进，工业级端到端生成式推荐站稳亿级主站依靠四大支柱：
1. **掀漏斗免通信税**：彻底省去传统四级漏斗占比超 50% 的跨服务序列化与数千候选特征搬运开销，结合 `Session-wise` 整屏自回归编排，将推理 `MFU` 推至 **28.8%**、`OPEX` 降至 **10.6%**。
2. **均衡分词破沙漏**：融合多模态与协同对比信号，通过严格配额约束的 `Balanced RQ-KMeans` 保证前缀树均匀分叉，消除在线 `Beam Search` 的碰撞与热门桶垄断。
3. **惰性解码省算力**：针对历史输入与目标输出百倍悬殊的不对称性，V2 用 `Lazy Decoder-Only`（轻量 `Context Processor` + 跨层零投影共享 `Lazy Cross-Attention`）砍掉 V1 编码端 **97.66%** 的算力黑洞，降本 **94%** 并在 8B/MoE 规模上跑通幂律 `Scaling Law`。
4. **在线反馈防刷分**：从 V1 的离线 `P-Score` 自举偏好对齐（`IPA-DPO / ECPO`）演进至 V2 的真实用户交互闭环，凭对数分桶百分位消除长视频偏置，借 `GBPO` 的 `BCE` 梯度上界根治同策略负样本低概率梯度爆炸。

下一章，我们将深入线上几十毫秒延迟红线内的推理引擎内部，拆解动态前缀树缓存、量化加速、流式特征注入以及判别式与生成式平滑共存的混合演进架构。

---

## 本章笔试与面试实战题库

### 第 1 题：传统漏斗 50% 通信税根源与端到端降本账本辨析
**题目（面试高频架构追问）**：不少团队把生成式模型部署到传统漏斗的召回层后发现机器成本大涨，认为「生成式推荐工业界用不起」；而快手 OneRec 全量上线后 `OPEX` 反而降至传统系统的 **10.6%**。请从硬件 `MFU` 与特征搬运税角度解释两种结局截然相反的根本原因。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：仅把生成式模型塞进召回层属于「叠床架屋」，下游粗排、精排的特征搬运税分毫未减，纯增了自回归推理开销；而 OneRec 彻底掀掉四级漏斗后，清除了占传统集群超 50% 资源的跨机 RPC 序列化与上万候选特征查表，将负载从**访存通信受限**（MFU 仅 4%～8%）扭转为**矩阵计算受限（推理 MFU 达 28.8%）**，实现近 90% 的总体降本。

**完整得分脉络**：
1. **传统级联漏斗的隐形黑洞**：一次刷新跨十余个微服务流转，粗排（数千候选）和精排（数百候选）需实时从参数服务器拉取海量稀疏 `Embedding` 与交叉统计量，GPU 长期空转等待网络与显存带宽。
2. **仅作一路召回的误区**：保留粗精重排不动时，下游数千候选的特征拉取与打分开销 100% 照旧，再叠加生成模型 `Beam Search` 延迟，总成本必然上升。
3. **OneRec 端到端减负机理**：单次请求**只拉取一次用户自身上下文特征**，无需拉取任何候选物品特征包，单进程内十余步矩阵乘直接生成整屏列表，配合 `Lazy Decoder-Only` 与稀疏 `MoE`（4B 总参数仅激活 0.5B），使综合 `OPEX` 降至 10.6%。

</details>

### 第 2 题：Pointwise 单品生成 vs. Session-wise 整屏列表生成
**题目（建模深度辨析）**：短视频每次下发一屏（ $M=6$ 条）时，用单品生成模型（Pointwise）配合 `Beam Search` 取 Top-6 凑成一屏会引发什么线上问题？OneRec 的 `Session-wise` 生成如何在概率建模层面内生解决该问题？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：单品模型取 `Beam Search` Top-6 本质是在找边际概率最高的 6 个近似复刻品，会导致严重的**同质化扎堆**；`Session-wise` 将整屏列表建模为链式联合条件概率，使后序生成位置通过因果自注意力显式感知前序已选物品，内生学会品类穿插与长短节奏编排，免除了人工重排打散规则。

**完整推导要点**：
1. **单品搜索的独立性盲区**：单品模型优化 $P _ \theta(v \mid \mathcal{H} _ u)$ ，`Beam Search` 各候选路径互不知晓对方内容，峰值附近高度雷同的视频会一并入选造成刷屏。
2. **Session-wise 联合条件分解**：将真实高留存整屏序列 $\mathcal{S} = [\boldsymbol{s} _ 1, \dots, \boldsymbol{s} _ M]$ 展平，直接优化：

   $\displaystyle P _ \theta(\mathcal{S} \mid \mathcal{H} _ u) = \prod _ {m=1}^{M} \prod _ {l=1}^{L _ t} P _ \theta\left(s _ m^l \middle| \boldsymbol{s} _ {\lt m}, s _ m^{\lt l}, \mathcal{H} _ u\right)$

3. **内生多样性涌现**：条件中显式包含本屏已选先序视频 $\boldsymbol{s} _ {\lt m}$ ，模型在生成 $\boldsymbol{s} _ 1, \boldsymbol{s} _ 2$ 后会根据历史高留存会话规律自动压低同质前缀在 $\boldsymbol{s} _ 3$ 处的条件概率，端到端统一了精排与重排。

</details>

### 第 3 题：沙漏瓶颈、不均衡码本灾难与 Balanced RQ-KMeans 手算
**题目（笔试计算与原理题）**：设 8 个物品的一维特征残差为 $\lbrace 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 6.0, 10.0 \rbrace$ ，构建 $L _ t=2$ 层、每层词表 $N _ t=2$ 的语义 ID 树（共 $2^2=4$ 个叶子桶）。
1. 手算对比：第 1 层用普通无约束 K-Means（收敛至前 6 个一簇、后 2 个一簇）与用 OneRec `Balanced K-Means`（配额 $w = |\mathcal{V}|/N _ t$ ）时，第 1 层香农信息熵 $H = -\sum _ k p _ k \log _ 2 p _ k$ 分别是多少？经第 2 层量化后，最拥挤叶子桶最少装入几个冲突物品？
2. 说明桶不均衡对线上受限前缀树 `Beam Search` 的两重致命打击。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：普通 K-Means 第 1 层信息熵跌至 **0.811 bits**，最拥挤叶子桶至少挤入 3～5 **个冲突物品**；`Balanced K-Means` 强制配额 $w=4$ ，第 1 层信息熵达理论极大值 **1.000 bit**，两层均分后每个叶子桶严格各装 **2 个物品**。

**完整手算与工程影响**：
1. **普通 K-Means 手算**：第 1 层两簇占比 $p _ 1 = 6/8 = 0.75, p _ 2 = 2/8 = 0.25$ ，信息熵 $H _ {\text{std}} = -0.75\log _ 2 0.75 - 0.25\log _ 2 0.25 \approx \mathbf{0.811\text{ bits}}$ 。前缀 `[1, *]` 下的 6 个物品在第 2 层仅 2 个码字可分，即便对半分单桶也至少有 **3 个物品碰撞**。
2. **Balanced K-Means 手算**：配额 $w = 8/2 = 4$ 。第 1 层质心 1 认领 $\lbrace 1.0, 1.1, 1.2, 1.3 \rbrace$ 后满员，其余 4 个归质心 2， $p _ 1=p _ 2=0.5$ ，信息熵 $H _ {\text{bal}} = \mathbf{1.000\text{ bit}}$ 。第 2 层继续均分，4 个叶子桶严格各装 **2 个物品**。
3. **对 `Beam Search` 的两重打击**：一是踏入数十万视频拥挤桶后爆发大面积 **ID 碰撞**，丧失细粒度排序能力；二是巨型热门桶边际先验概率极高，迅速占满有限束宽 $B$ ，导致冷门桶内的精准长尾视频在前期即被剪枝淘汰。

</details>

### 第 4 题：手算对比 OneRec-V1 与 V2 的 FLOPs 分布及 Lazy Decoder-Only 原理
**题目（笔试压轴计算必考）**：设隐层维度 $d = 1024$ （ $d^2 \approx 1.0486\times 10^6$ ，FFN 为 $4d$ ，忽略词表头），用户上下文长 $N _ {\text{ctx}} = 400$ ，目标解码输入 `[BOS, s^1, s^2]` 长 $N _ {\text{dec}} = 3$ 。
1. 在 OneRec-V1（ $L _ {\text{enc}}=6$ 层 Encoder + $L _ {\text{dec}}=6$ 层 Decoder）中，手算与上下文长度成正比的计算量（Encoder 主干 + Decoder 每层 Cross-Attention 对上下文的 $W _ K, W _ V$ 投影 $4 N _ {\text{ctx}} d^2$ ）占总 FLOPs 的百分比。
2. 说明 V2 `Lazy Decoder-Only` 削减 94% 算力的三项改造，以及为何不能改用标准 LLM 的 `Prefix Decoder-Only`。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：上下文编码与重复 KV 投影吞噬了高达 **99.25%** 的主体 FLOPs（计入词表头仍超 98.8%，与原报告实测的 **97.66%** 一致），真正用于 3 个目标 Token 的算力不足 **1%**。

**完整手算与架构拆解**：
1. **分步手算 FLOPs**：
   6 层 Encoder 开销与 6 层 Decoder 重复 KV 投影开销分别为：

   $\displaystyle \text{FLOPs} _ {\text{enc}} = 6 \times \left(24 \times 400 \times d^2 + 4 \times 400^2 \times d\right) = 6 \times (10.066\text{ G} + 0.655\text{ G}) = \mathbf{64.33\text{ GFLOPs}}$

   $\displaystyle \text{FLOPs} _ {\text{kv-proj}} = 6 \times \left(4 \times 400 \times d^2\right) = 6 \times 1.678\text{ G} = \mathbf{10.07\text{ GFLOPs}}$

   上下文相关开销合计 $64.33 + 10.07 = \mathbf{74.40\text{ GFLOPs}}$ 。而 6 层 Decoder 作用在 $N _ {\text{dec}}=3$ 个目标 Token 上的开销为：

   $\displaystyle \text{FLOPs} _ {\text{target}} = 6 \times \left(28 \times 3 \times d^2 + 4 \times 3^2 \times d + 4 \times 3 \times 400 \times d\right) \approx \mathbf{0.56\text{ GFLOPs}}$

   上下文算力占比达 $74.40 / (74.40 + 0.56) = \mathbf{99.25}$% 。
2. **V2 三项改造与 Prefix Decoder 缺陷**：(1) 砍掉自注意力 Encoder，用轻量 `Context Processor` 一次性映射并经 `RMSNorm` 切出静态 KV；(2) `Lazy Cross-Attention` 跨层只读共享静态 KV 加 `GQA`，彻底消除上述 10.07 GFLOPs 重复投影；(3) 主干序列只跑 3 个目标 Token 并扩展为大容量稀疏 `MoE`。若改用标准 `Prefix Decoder-Only` 拼接 403 个 Token，前 400 个历史 Token 仍需逐层跑完自注意力与 FFN，算力浪费毫无改善。

</details>

### 第 5 题：模仿学习天花板与反事实自举偏好对构造
**题目（算法认知深水区）**：为何在历史曝光日志上把 `Next-Token Prediction` 训练到收敛仍难以击败旧漏斗？针对单次请求无法观测同一用户对好坏两套列表反馈的难题，OneRec-V1 如何构造对齐信号？

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：历史曝光日志是旧级联漏斗筛选后的**有偏次优观测分布**，纯最大似然训练属于行为克隆，策略上限被旧系统锁死；V1 通过「**多目标个性化奖励模型 `P-Score` + 同上下文 `Beam Search` 多候选采样**」合成了反事实偏好信号。

**完整回答要点**：
1. **纯模仿预训练的三大天花板**：未在旧漏斗曝光的高潜视频在日志中概率为 0，无法自发探索；交叉熵抹平了浅层点击与深度完播互动的价值差异；缺乏对诱导点击负样本的显式压制。
2. **反事实自举对齐机制**：先用 SIM 多塔融合网络训练个性化权衡 `CTR / LVTR / LTR / VTR` 的 `P-Score` 模型；再对同一用户上下文 $u$ 用当前策略 `Beam Search` 采样 $G$ 个候选列表并统一打分，挑最高与最低分构造 `DPO` 偏好对（IPA）或算组内标准化优势做 `ECPO` 优化，随策略升级迭代重采样跳出旧分布。

</details>

### 第 6 题：强化学习中的「挤压效应」与「奖励黑客（Reward Hacking）」防御
**题目（工业排障实战题）**：OneRec 引入强化学习后曾出现两大异常：(A) 对低分物品施加负优势惩罚后，推理时大量吐出视频库中不存在的非法语义 ID；(B) 持续优化离线 `P-Score` 时离线奖励暴涨，线上真实 App 停留时长反而下跌。请指出两者的机理名称及 V1、V2 的根治方案。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：异常 A 是离散大词表下的**挤压效应（Squeezing Effect）**，靠**合法格式奖励**（正向激励合法样本、丢弃非法样本负挤压）化解；异常 B 是离线代理模型的**奖励黑客（Reward Hacking）**，在 V2 中通过切换至**真实用户线上交互反馈配合对数分桶百分位时长塑形**彻底根除。

**完整排障解析**：
1. **挤压效应防御**：编码空间 $N _ t^{L _ t}$ 远大于真实视频数。压制低分合法样本时，概率质量向极少数头部输出剧烈收缩，将普通合法 Token 概率挤压至与非法乱码同级。V1 抽样执行格式强化学习，仅对命中真实库的合法序列赋优势 +1、丢弃非法序列，稳固合法概率流形。
2. **奖励黑客防御**：离线 `P-Score` 在分布外稀疏区域存在高估盲区，大容量解码器极易钻空子刷出虚高分。V2 直接接入 4 亿真实用户的线上观看流（真实人类无法被刷分欺骗），并按 $\lfloor \log _ \beta(d+\epsilon)\rfloor$ 对物理时长分桶，取用户同桶历史播放时长前 25% 赋 +1、显式负反馈赋 -1、其余置 0，消除了长视频天然秒数偏置。

</details>

### 第 7 题：同策略负样本低概率梯度爆炸推导与 GBPO 手算验证
**题目（笔试数学推导深水区）**：在线强化学习中，某同策略下发样本被用户点「不喜欢」（ $A _ i = -1$ ，且 $\pi _ {\theta _ {\text{old}}} = \pi _ \theta$ ）。
1. 推导说明为何此时 `PPO / GRPO` 的 `clip` 机制彻底失效，并在 $\pi _ \theta = 0.004$ 时引发灾难？
2. 写出 V2 `GBPO` 的动态分母公式，手算当 $\pi _ {\theta _ {\text{old}}} = \pi _ \theta = 0.004, A _ i = -1$ 时，`GBPO` 将 $\nabla _ \theta \pi _ \theta$ 前的梯度放大系数从多少倍压降至多少倍，并指出其与 `BCE` 损失的数学联系。

<details>
<summary>💡 点击展开详细解析与面试得分要点</summary>

**核心结论**：同策略样本比率恒为 $\pi _ \theta / \pi _ {\theta _ {\text{old}}} = 1.0 \in [1-\epsilon, 1+\epsilon]$ ，导致传统比率裁剪 **100% 休眠**；当 $\pi _ \theta = 0.004, A _ i = -1$ 时，传统策略梯度放大系数高达 **250.0 倍**，而 `GBPO` 借助 `BCE` 负样本稳态导数界将其压降至 **1.004 倍**。

**完整推导与手算过程**：
1. **传统 Clip 失效推导**：比率等于 1.0 时裁剪函数退化为恒等映射，对 $\theta$ 求导得：

   $\displaystyle \nabla _ \theta \mathcal{J} _ {\text{PPO}}^i(\theta) = A _ i \cdot \frac{1}{\pi _ {\theta _ {\text{old}}}} \nabla _ \theta \pi _ \theta = -\frac{1}{\pi _ \theta} \nabla _ \theta \pi _ \theta$

   代入 $\pi _ \theta = 0.004$ ，该负样本概率本已极低，却承受了 $1 / 0.004 = \mathbf{250.0}$ 倍的排斥梯度冲击，极易炸毁词表参数。
2. **`GBPO` 手算与 `BCE` 同构性**：`GBPO` 定义非对称分母 $\pi _ {\theta _ {\text{old}}}' = \max(\pi _ {\theta _ {\text{old}}}, \text{sg}(\pi _ \theta))$ （当 $A _ i \ge 0$ ）或 $\max(\pi _ {\theta _ {\text{old}}}, 1 - \text{sg}(\pi _ \theta))$ （当 $A _ i < 0$ ）。代入 $A _ i = -1, \pi _ {\theta _ {\text{old}}} = \pi _ \theta = 0.004$ ，分母为 $\max(0.004, 1 - 0.004) = \mathbf{0.996}$ ，梯度系数降至：

   $\displaystyle W _ {\text{GBPO}} = \frac{|A _ i|}{\pi _ {\theta _ {\text{old}}}'} = \frac{1}{0.996} \approx \mathbf{1.004\text{ 倍}}$

   这精准复刻了二元交叉熵 $\mathcal{L} _ {\text{BCE}} = -y\ln\pi _ \theta - (1-y)\ln(1-\pi _ \theta)$ 的梯度曲率：正样本导数系数 $-1/\pi _ \theta$ 保持低概率强拉升，负样本导数系数 $+1/(1-\pi _ \theta)$ 在低概率处自动趋于 1，无需硬裁剪丢弃任何样本即实现了训练绝对稳定。

</details>

---

> ⬅️ 上一章：[第 23 章：论文专题研读（三 · 上）—— 生成式召回开山作 TIGER 与 HSTU 精读](./第23章-生成式前沿论文精读上-TIGER与HSTU.md) ｜ 🏠 [返回总目录](../README.md) ｜ ➡️ 下一章：[第 25 章：工业在线推理架构、流式特征与新旧范式混合演进](./第25章-工业在线百毫秒服务架构与新旧范式混合演进.md)
