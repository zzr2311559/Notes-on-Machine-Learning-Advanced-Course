# Graphical Model

## 1 Introduction

对于概率分布的表示，我们目前学习到的主要有两种形式，第一种针对离散随机变量，我们可以有表格的形式展示，第二种针对离散和连续随机变量，我们可以画出它们分别的PMF和PDF，这里我们引入第三种解释，有向图模型，即Directed Graphical Models (DGMs)。随着之后学习的深入，我们会遇到很多个相互之间存在一定联系的随机变量，那么此时如何清晰地找到它们之间的关系就成为了一个很重要的问题。

DGM的一个重要作用在于能够表达随机变量之间的条件依赖关系，从而将复杂的联合概率分布分解成易于计算和理解的乘积形式，提供了一种将联合概率分解为**局部条件概率**（Conditional Probability Distributions，CPDs）乘积的规则。说白了就是用因式分解（Factorization）的数学形式直观化随机变量之间的条件依赖关系从而**化简**联合概率密度分布。

### 1.1 Directed and Undirected

我们主要关心的是图模型中的有向图模型

| **特征**       | **有向图模型 (DGMs / 贝叶斯网络)**                           | **无向图模型 (UGMs / MRFs)**                                 |
| -------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **表示关系**   | **因果关系（Causality）和生成过程。**                        | **关联性（Association）和兼容性。**                          |
| **分解规则**   | 使用**条件概率**分解：$$\prod P(X_i \mid \text{Parents})$$   | 使用**因子函数**分解：$$\frac{1}{Z} \prod \phi(\text{Cliques})$$ |
| **贝叶斯关联** | **直接关联：** 贝叶斯网络直接用于表示和计算贝叶斯推断中的条件概率。 | **间接关联：** 用于计算机视觉、图像处理等领域。              |

### 1.2 Three Levels

以$\theta$为参数的图模型$G$会涉及到以下三种问题

+ Inference/Marginalize：图模型的结构和参数均已知，给定初始的随机变量，进行推断/或者对一个变量做边缘化（边缘化有时候会很难，即可能无法实现）
+ Parameter learning：图模型的结构已知，给定数据集$D$，求模型参数$\theta$（当所有数据都是可观测的时候，很简单，但是当存在不可观测的数据的时候，会很麻烦）

+ Structure Learning：给定数据集$D$，求图模型结构$G$及其参数$\theta$（很难）

图模型的另外一种作用是，在我们已经有一个联合概率分布的时候，我们可能会想要可视化这个分布中，随机变量之间的依赖关系，这时候我们亦可以用图模型直观展示这一点。

## 2 Terminology and Example

### 2.1 Terminology

图模型中的所有节点（vertex）表示一个随机变量，有向边（Directed Edges）的箭头表示依赖关系，比如从1指向2表示2依赖于1。

<img src="https://probmlcourse.github.io/sta414/lectures/img/lecture_4_1.png" style="zoom:50%;" />



+ parent：某节点的所有被指对象节点
+ child：某节点的所有指示对象节点
+ family：一组parent和child对（比如234是一个family，35是一个family）
+ root：所有没有输入（in-degree=0）的随机变量节点
+ leaf：所有没有输出（out-degree=0）的随机变量节点
+ neighbors：一个parent和child之间构成一组neighbor
+ degree(in or out)：输入或输出（该节点）的节点数量
+ path(directed or undirected)：节点到节点之间的路径，可以是有向的，也可是无向的
+ cycle(directed or undirected)：回路，有向/无向
+ directed acyclic graph(DAG)：有向无环图**（我们之后遇到的都是这种结构，因此我们会直接使用DAG来指代DGM）**
+ topological order(parents < child)：DAG的所有节点的逻辑结构，parent在child前面
+ ancestors：节点A是节点B的祖先，如果存在一条有向路径从A到B
+ descendants：节点B是节点A的后代，如果存在一条有向路径从A到B

另一个很重要的概念是CPD，在有向图模型（Directed Graphical Models, DGMs）中，CPD 是**模型的数值骨架**，它为图的结构赋予了实际的概率内容。

- **定义：** $\text{CPD}$ 是指每个节点 $X_i$ **给定其父节点 $\text{Parents}(X_i)$** 的值的概率分布。
- **符号：** $\mathbf{P(X_i \mid \text{Parents}(X_i))}$

在贝叶斯网络中，每个节点都恰好对应一个自己的 CPD。

### 2.2 Example: Inference

我们首先来看一个单个数据的例子：
$$
D=0,I=1, G=2, L=1, S=0
$$
<img src=".\2025-11-10 00_45_45-Lecture_slides - 文件资源管理器.png" style="zoom: 50%;" />



很简单的推断，这里我们通过有向图，对每一个节点的随机变量，考虑其parent与其形成的CPD，最终将这些条件概率分布连乘起来，得到：
$$
P(D,I,G,S,L)=P(D)P(I)P(G|D,I)P(S|I)P(L|G)
$$
从而看CPD表格直接计算结果。

**Explaining Away**：

这里需要注意的是，对于一个汇聚结构**（DAG中主要有三个结构，汇聚结构是其中的一种，我们之后会介绍其他两种结构）**，我们以Difficulty-Grade-Intelligence（D-G-I）为例，在不知道G以前，D和I都是相互边缘独立且对G条件独立的，但是一旦G确定下来，那么D和I仍是相互边缘独立，但是它们对G条件不独立。或者换句话说，当我们观测到G，那么在$P(G)$这个概率空间中，D和I是条件不独立的。而我们的DAG主要表示的又是CPDs，因此G的观测为我们建立了一条D和I关系的桥梁。

直观一点，考试很难和学生是否聪明边缘独立，但是当知道了学生的考试分数很差之后，那么如果我们知道了这个学生很聪明，那么我们会猜测，哦那这个考试应该很难，这种猜测就代表了这两个随机变量在给定分数的情况下，条件不独立。这是一个直觉上的解释，实际上汇聚结构存在的这种特点可以用严格的数学语言证明。

>$G$会将$D$和$I$“耦合”起来。当$G$被观测后，我们知道$D$和$I$必须在某种程度上“竞争”来解释$G$的发生。

##  3 DGM Family-wise Example

我们在上一节中，从DAG中能够写出所有随机变量的联合概率分布函数，即所有节点随机变量与其parents的CPD的乘积。这里我们将所有CPD的参数集合记为$\theta$，那么给定参数$\theta$下，所有顶点表示的随机变量的集合$\mathbf{x}=(x_1,\dots,x_V)$的CPD（换句话说就是一张DAG图）可以写成：
$$
p(\mathbf{x} | \theta) = \prod_{v=1}^{V} p(x_v | x_{pa(v)}, \theta_v)
$$
一张DAG图在所有随机变量确定时表示一组数据，那么对于观测到的所有数据组成的数据集$D$，我们有：
$$
p(\mathcal{D} | \theta) = \prod_{n=1}^{N} p(\mathbf{x}^n | \theta) = \prod_{n=1}^{N} \prod_{v=1}^{V} p(x_v^n | x_{pa(v)}^n, \theta_v)
$$
这也就是这组数据集的似然函数。其中$N$表示数据样本个数，$V$表示DAG中的随机变量的数量。（为什么是乘积的形式？因为我们假设数据的采样符合i.i.d.假设。）

### 3.1 Row wise and Column wise

现在让我们来看一个Inference的例子，左边的表格表示的是数据集，每一行代表一个具体的DAG（数据点），每一列表示每一个数据点在该随机变量下的具体的值。

<img src=".\2025-11-10 21_09_25-Graphical_Model.md• - Typora.png" style="zoom:67%;" />

我们可以依据上述表格计算这组数据的似然函数，一种计算方式是我们在上一节的例子中就了解过的，按照数据点计算，即按行计算：
$$
\begin{align}
P(\mathcal{D}|\theta) = p(D=0,I=1,S=1,G=1,L=1|\theta)\\
p(D=1,I=1,S=1,G=0,L=0|\theta)\\
p(D=1,I=1,S=0,G=0,L=1|\theta)\\
p(D=1,I=0,S=0,G=0,L=0|\theta)\\
p(D=1,I=1,S=0,G=0,L=1|\theta)
\end{align}
$$
另一种方式是按列计算，具体的，连乘和连乘符号可以交换顺序，因此有：
$$
p(\mathcal{D} | \theta) = \prod_{n=1}^{N} p(\mathbf{x}^n | \theta) = \prod_{n=1}^{N} \prod_{v=1}^{V} p(x_v^n | x_{pa(v)}^n, \theta_v) = \prod_{v=1}^{V} \prod_{n=1}^{N} p(x_v^n | x_{pa(v)}^n, \theta_v) = \prod^{V}_{v=1}p(\mathcal{D}_v|\mathcal{D}_{pa(v)},\theta_v)
$$
这种按列计算的方式实际上是将每一个随机变量的在数据集下的多个取值视为一个联合概率分布进行计算。具体的，在本例中，我们按列计算，有：
$$
\begin{align}
P(\mathcal{D}|\boldsymbol\theta) = 
&p(D=(0,1,1,1,1)|\theta_D)\\
&p(I=(1,1,1,0,1)|\theta_I)\\
&p(G=(1,0,0,0,0)|D=(0,1,1,1,1),I=(1,1,1,0,1),\theta_G)\\
&p(S=(1,1,0,0,0)|I=(1,1,1,0,1),\theta_S)\\
&p(L=(1,0,1,0,1)|G=(1,0,0,0,0),\theta_L)
\end{align}
$$
参数向量$\boldsymbol\theta = ( \theta_D, \theta_I, \theta_S, \theta_G, \theta_L )$，每一个局部参数(e.g. $\theta_D$) 都表示对应的随机变量的CPD的参数。

我们给出每一个随机变量的CPD：

| $\theta_D$ | D=0  | D=1  |
| ---------- | ---- | ---- |
|            | 2/5  | 3/5  |

| $\theta_I$ | I=0  | I=1  |
| ---------- | ---- | ---- |
|            | 1/4  | 3/4  |

| $\theta_G$ | G=0 | G=1 |
| ---------- | ---- | ---- |
| D=0, I=0 | 1/2  | 1/2 |
| D=1, I=0 | 3/5 | 2/5 |
| D=0, I=1 | 1/10 | 9/10 |
| D=1, I=1 | 2/5 | 3/5 |

| $\theta_S$ | S=0  | S=1  |
| ---------- | ---- | ---- |
| I=0        | 1    | 0    |
| I=1        | 1/6  | 5/6  |

| $\theta_L$ | L=0  | L=1  |
| ---------- | ---- | ---- |
| G=0        | 2/3  | 1/3  |
| G=1        | 0    | 1    |

二项分布是无序的多个Bernoulli分布，这里是有序的，由此我们可以很轻松地计算出：
$$
\begin{align}
P(\mathcal{D}|\boldsymbol\theta) = 
&p(D=(0,1,1,1,1)|\theta_D)\\
&p(I=(1,1,1,0,1)|\theta_I)\\
&p(G=(1,0,0,0,0)|D=(0,1,1,1,1),I=(1,1,1,0,1),\theta_G)\\
&p(S=(1,1,0,0,0)|I=(1,1,1,0,1),\theta_S)\\
&p(L=(1,0,1,0,1)|G=(1,0,0,0,0),\theta_L) \\
= &\frac{2}{5}(\frac{3}{5})^4 \times \frac{1}{4}(\frac{3}{4})^4 \times \frac{9}{10}(\frac{2}{5})^2\frac{3}{5}\frac{2}{5} \times (1)(\frac{1}{6})^2(\frac{5}{6})^2 \times (1)(\frac{1}{3})^2(\frac{1}{3})^2 \\
= &
\end{align}
$$
借助连乘符号的交换性质，我们得到了这样一种**Column wise - per random variable - per family**的角度，而之前的则是一种**Row wise - per data point**的角度。

## 4 MLE for DGM

### 4.1 A simple example

在3.1，我们通过完整的CPD参数和DAG结构，能够直接计算出似然函数。而如果CPD是未知的，而数据已知，那么我们就可以来使用MLE求模型参数。具体来说，对一个CPD，我们看具体的位置是什么，然后根据数据的发生次数来直接计算概率（MLE使用频率学派对概率的解释，即使用发生频率估计概率），简单的例子如图所示：

![MLE for CDT](.\2025-10-31 01_52_36-NVIDIA GeForce Overlay.png)

G=0时，L有两次为1，两次为0，因此有：
$$
P(L=0|G=0) = P(L=1|G=0) = \frac{2}{4}
$$
同理，G=1时，L只有一次为1，没有出现过0，因此有：
$$
P(L=0|G=1) = 0,\\
P(L=1|G=1) = 1
$$

这里的逻辑在于，CPD中的每一行都构成一个独立的互斥且完备的事件组，因此我们可以一行行地找参数，首先找到这一行的条件具体是什么，找到数据集中所有满足这个条件的数量，以之作为分母，再在这些数据中找到分别满足某个具体列的条件的数据的个数，这就是这一行，这一列的数据，以此类推。

### 4.2 Dive in to the deduction

在3.1的基础上，我们假设每一个随机变量$v \in V$都服从Categorical分布，定义$k \in S_v$表示随机变量$v$的取值**（CPD的列）**，$S_v$为随机变量$v$所有可能的取值的集合。$c \in C_v $表示当前随机变量$v$的所有parents的“联合”**（CPD的行）**，$C_v = \prod_{s \in pa(v)}S_s$表示$c$的所有可能取值，以卡式积的形式表示。

> Cartesian product:
> $$
> X \times Y = \{(x, y) \mid x \in X \wedge y \in Y\}
> $$

在此基础之上，我们定义CPDs，使用Cat分布来描述CPD中的一行:
$$
P(x_v|x_{pa(v)}=c) = \text{Cat}(\boldsymbol\theta_{vc})
$$
当$v$的取值为$k$时，定义其对应的概率为：
$$
\theta_{vck} = P(X_v=k|X_{pa(v)}=c)
$$
为了方便理解，我们给出一个简单的例子：

<img src=".\2025-11-10 23_50_12-Lecture_slides - 文件资源管理器.png" style="zoom: 50%;" />

为了避免混淆，我们再明确一下，这里对随机变量$g$，其取值有三种可能，而对于该随机变量的CPD，我们一共有12个参数，其中有8个需要独立估计的参数（12-4=8，因为每一行只有两个概率是独立的，另一个可以通过用1减去其他两个得到）

定义数据$\mathcal{D}=\{\mathbf{x}^1,\dots,\mathbf{x}^N\}$，其中每一个数据样本$\mathbf{x}^n = (x^n_1,\dots, x^n_V)$，我们可以把每一个数据样本理解成一个所有随机变量值都固定的DAG。

那么一样的，我们的似然函数仍然是使用按列计算的方式：
$$
p(\mathcal{D} | \theta) = \prod_{n=1}^{N} p(\mathbf{x}^n | \theta) = \prod_{n=1}^{N} \prod_{v=1}^{V} p(x_v^n | x_{pa(v)}^n, \theta_v) = \prod_{v=1}^{V} \prod_{n=1}^{N} p(x_v^n | x_{pa(v)}^n, \theta_v) = \prod^{V}_{v=1}p(\mathcal{D}_v|\mathcal{D}_{pa(v)},\theta_v)
$$
这里为了能够使用MLE方法，我们还需要计数：**（涉及到MLE的具体计算方式，我们会在后面计算的时候用到）**
$$
N_{vck} = \sum^N_{n=1}\mathbb{I}(x^n_v = k,x^n_{pa(v)}=c), \\
N_{vc} = \sum^N_{n=1}\mathbb{I}(x^n_{pa(v)}=c)
$$
这里的$\mathbb{I}(\cdot)$表示indicator function。

$N_{vck}$表示在整个数据集中，节点 $v$ 取值 $k$ 并且其父节点取值组合 $c$ 的样本总数。举个例子，$N_{G, \langle D=0, I=1 \rangle, G=2}$表示“难度低（D=0）且智力高（I=1）并且成绩为 2 (G=2)”的学生总数。

$N_{vc}$表示在整个数据集中，节点 $v$ 的父节点集合取值组合 $c$ 的样本总数。举个例子，$N_{G, \langle D=0, I=1 \rangle}$ 表示“难度低（D=0）且智力高（I=1）”的学生总数。

根据上述改写似然函数，得到：
$$
\begin{align}
p(\mathcal{D} | \theta) &= \prod_{n=1}^{N} p(\mathbf{x}^n | \theta) = \prod_{n=1}^{N} \prod_{v=1}^{V} p(x_v^n | x_{pa(v)}^n, \theta_v) \\
&= \prod_{v=1}^{V} \prod_{n=1}^{N} p(x_v^n | x_{pa(v)}^n, \theta_v) = \prod^{V}_{v=1}p(\mathcal{D}_v|\mathcal{D}_{pa(v)},\theta_v) \\
&= \prod_{v=1}^V \prod _{c \in C_v}\prod_{k\in S_v}(\theta_{vck})^{N_{vck}}
\end{align}
$$
这个最后得到的公式表达实际上就是具体到CPDs表格中的每一个元素了。从外到里的积分以此表达的是，对所有随机变量，对所有parents组合（CPD的列），对所有随机变量取值（CPD的行）遍历。注意到，如果数据集中不存在某个$\theta_{vck}$的对应样本，那么其对应的$N_{vck}=0$，体现在公式中就是乘上1，不影响结果。

> 在考虑这个公式的时候可以多看看3.1中的实际案例来理解。

注意到，在以表格形式展现的CPD中，每一行都是一个parent的组合，且行与行间都是互斥的，这意味着每一行都是一个完整的Categorical分布。我们可以参考1.4.1中的例子进行理解。因此，在MLE下的参数可以一行一行地进行计算：
$$
P(V=k|C=c)=\frac{V=k且Pa(v)=c的样本个数}{Pa(v)=c的所有样本个数}
$$
即：
$$
\theta^{\text{MLE}}_{vck}=\theta_{vck} = \frac{N_{vck}}{N_{vc}}
$$

实际上，这里的$\theta$就是通过一行行的计算具体的${vck}$在样本中出现的次数，比于${vc}$的样本出现的次数，也就是一行行的计算。能够这样做的原因是，由parents组$P(pa(v))$构成的样本空间是互斥的，其取值集合构成了一个互不相交的事件集，因此每一个基于parents组构成的条件空间$P(\cdot|pa(v))$都是完备且互斥的，因此我们可以独立计算每一个parents组样本条件下的当前节点$k$的条件概率$P(V|pa(k)=c)$的概率分布，这在CPD的表格中即以行的形式表示。

## 5 Bayesian Method for DGM

如果想使用贝叶斯方法求模型参数，就需要求取模型的后验概率分布$p(\boldsymbol\theta|\mathcal{D})$，其又可以写成似然与先验的乘积（忽略常数正则项$P(\mathcal{D})$）。因此在似然函数已知的情况下，我们需要知道先验$p(\boldsymbol\theta)$的函数表示。

延用上一章的例子（同时我们这里我们想获得封闭解），由于假定了$v$服从Categorical分布，因此为了获得封闭解，我们假设先验服从Dirichlet分布。同时，我们假定先验的参数$\boldsymbol\theta$在不同的随机变量上具备独立性。因此先验概率分布有以下表示：

$$
p(\boldsymbol{\theta}) = \prod_{v=1}^{V} p(\boldsymbol{\theta}_v) = \prod_{v \in [V]} \prod_{c \in S_{\text{pa}(v)}} \text{Dir}(\boldsymbol{\theta}_{vc} \mid \boldsymbol{\alpha}_{vc})
$$
在4.2中，我们知道了，CPD中的每一行就是随机变量$v$在一个确定的parents组下的cat分布，因此这里我们为了能够使得likelihood和prior两两配对，采用这种形式，这里的prior每一个分布可以对应CPD里的一行。

综上，后验概率可以被表示如下：
$$
\begin{align}
p(\boldsymbol\theta|\mathcal{D}) &\propto p(\mathcal{D}|\boldsymbol\theta)p(\boldsymbol\theta)\\
&=\prod^V_{v=1}p(\mathcal{D}_v|\mathcal{D}_{pa(v)},\boldsymbol\theta_v)p(\boldsymbol\theta_v)\\
&= \prod_{\substack{v \in [V] \\ c \in S_{\text{pa}(v)}}} \text{Cat}(N_{vc1}, \dots, N_{vc|S_v|} | \boldsymbol{\theta}_{vc}) \text{Dir}(\boldsymbol{\theta}_{vc} | \boldsymbol{\alpha}_{vc})\\
&\propto \prod_{\substack{v \in [V] \\ c \in S_{\text{pa}(v)}}} \text{Dir}(\boldsymbol{\theta}_{vc} | N_{vc1} + \alpha_{vc1}, \dots, N_{vc|S_v|} + \alpha_{vc|S_v|})
\end{align}
$$
这里$\text{Cat}(N_{vc1}, \dots, N_{vc|S_v|} | \boldsymbol{\theta}_{vc})$表示每一行的似然函数，它们由模型参数$\boldsymbol\theta_{vc}$参数化表示，且服从cat分布，前面的$N_{vc1},\dots, N_{vc|S_v}$则以计数的形式表示了观测数据。

> **为什么这些计数能表示观测数据？**
>
> 这里，计数$N_{vck}$被称为充分统计量（Sufficient Statistics），包含了获取的数据样本中对参数$\boldsymbol\theta$进行估计的所有信息，而数据中除此以外的任何其他信息都可以被安全的忽略。
>
> 回到例子中，我们看到，似然函数的形式是这样的$L(\boldsymbol{\theta}) \propto \prod_{v, c, k} \theta_{vck}^{N_{vck}}$（实际上就是多项分布），而这个函数中，唯一与数据样本有关的就是这个$N_{vck}$，因此只要我们获得了这些数，就获得了似然函数。$\prod_{v, c, k} \theta_{vck}^{N_{vck}}$也被称为核函数，因为整个分布除了核函数就是常数，而常数不影响求$\boldsymbol\theta$，所以核函数就是我们真正关注的部分。

最后，由于Dirichlet分布与多项分布的共轭关系，我们可以得出新的参数就是“先验+计数”从而得到最终的后验概率分布。

## 6 DGM and Conditional Independence

回顾一下条件独立：
$$
\begin{align}

&p(X,Y|Z) = p(X|Z)p(Y|Z) \\
\Rightarrow &p(X|Y,Z) = \frac{p(X,Y|Z)}{p(Y|Z)} = p(X|Z)
\end{align}
$$
上述两种表达方式等价，用$X \perp Y|Z$表示

### 6.1 Independence Map (I-MAP)

图 $G$：贝叶斯网络或马尔可夫随机场等图结构。

分布 $P$：随机变量的真实联合概率分布。

$I(G)$表示由图$G$暗示的条件独立关系

$I(P)$表示由分布$P$暗示的条件独立关系

如果$I(G) \subseteq I(P)$，那么$G$就是$P$的一个I-Map。换句话说，如果$G$就是$P$的一个I-Map，那么图 $G$ 中所表示的所有条件独立性假设，在真实的概率分布 $P$ 中都成立。

我们来看一个例子：

![](.\2025-11-13 00_25_29-Lecture_slides - 文件资源管理器.png)

p中的两个随机变量相互独立，q中的两个随机变量不相互独立，我们可以很简单的验证出来。在图模型中，如果两个节点之间没有连接，我们就认为它们是相互独立的。因此p可以被上面这三种图表示，而q无法被第三种形式表示，因此第三种形式不是q的I-Map。**（我们允许出现图G没有成功地判断出来P中具有的真实的独立性，但是不允许图G表示出的独立性不在P中，因此哪怕上述slide中的第一和第二种不能体现p中的真实独立关系，我们仍然认可它们是p的I-Map）**

总的来说就是允许漏判，不许错判。我们回想一下$P(A,B|C)$可以被用来表示在C发生时，AB共同发生的概率，这里对独立性并没有做出假设，不管A和B的条件独立性为何，这个式子总是对的，但是如果你把它拆成$P(A|C)P(B|C)$，那就是只有在A和B对C条件独立的时候才是对的。因此你不知道他是否独立，没关系，你总是对的，但是一旦错误地判断了独立性，公式就一定是错误的。这就是为什么我们允许出现漏，不允许错。

### 6.2 D-Separation

D-Separation是DAG中判断条件独立性的几何方法，其核心思想是，如果两个节点之间的所有路径都被阻断了，那么这两个节点就是条件独立的。

如图所示，有三种基本的阻断方式：

![](.\2025-11-13 00_49_57-Lecture_slides - 文件资源管理器.png)

#### 6.2.1 链式连接

- **结构：** $\mathbf{X \to Y \to Z}$
- **阻断条件：** 当且仅当**中间节点 $Y$ 被观测到** ($\mathbf{Y \in O}$) 时，路径被阻断。
- **物理意义：** **$Y$ 是信息的中介。** 知道 $Y$ 的值后， $X$ 和 $Z$ 之间的信息流被切断（条件独立）。
- 例子：车的离合坏了($X$)$\to$车不能开了($Y$)$\to$上班要迟到了($Z$)，一旦知道了车不能开了，那么车的离合坏了对上班要迟到了就是信息冗余的，信息流被知道车不能开了这件事切断了。

#### 6.2.2 分散连接

- **结构：** $\mathbf{X \leftarrow Y \to Z}$
- **阻断条件：** 当且仅当**中间节点 $Y$ 被观测到** ($\mathbf{Y \in O}$) 时，路径被阻断。
- **物理意义：** **$Y$ 是 $X$ 和 $Z$ 的共同原因。** 知道 $Y$ 的值后，它解释了 $X$ 和 $Z$ 之间的所有关联。
- 例子：基因 $Y$ $\to$ 表现 $X$；基因 $Y$ $\to$ 表现 $Z$，如果已经知道共同原因 $Y$ 的值，那么 $X$ 和 $Z$ 之间的所有相关性都已被 $Y$ 解释。它们在给定 $Y$ 的条件下是独立的。

#### 6.2.3 汇聚连接

- **结构：** $\mathbf{X \to Y \leftarrow Z}$
- **阻断条件：** 当且仅当**中间节点 $Y$ 及其任何后代都没有被观测到** ($\mathbf{Y \cup \text{desc}(Y) \cap O = \emptyset}$)。
  - **即：** $Y$ 未观测到，路径被阻断。
- **物理意义：** **$Y$ 是 $X$ 和 $Z$ 的共同结果。** 只有当你观测到结果 $Y$ 时，才会激活 $X$ 和 $Z$ 之间的依赖性（Explained Away 现象）。
- 例子：着火 ($X$) $\to$ 警报 ($Y$) $\leftarrow$ 地震 ($Z$)，独立性反转 (Explained Away)：观测到共同结果 $Y$ 会激活 $X$ 和 $Z$ 之间的依赖性，使得它们竞争解释 $Y$ 的发生。信息流被打开。

![](.\2025-11-13 01_15_19-Lecture_slides - 文件资源管理器.png)

进一步的，我们定义，A与B给定O是D-separated的，如果每一个A到B的无向路径都对O是D-separated的。

### 6.3 Soundness and Completeness

图结构 $G$ 必须是稳健的（Sound），即 $G$ 假设的独立性不能违反真实分布 $P$ 的事实。

我们可以把独立性看作一个判据，G里的判断，必须是对的，它可以没有判断出来某个path是独立的，但是不能错误地认定某个path是独立的。

因此我们计算的over DAG的随机变量的联合概率分布的factorization，只是实际的P的关系的一种表达方式，大部分时候这种表示都是漏掉了一些独立关系。

## 7 HMM Filtering

todo： optional视频

## Reference

[有向图-张振虎的博客](https://www.zhangzhenhu.com/probability_model/4.%E6%9C%89%E5%90%91%E5%9B%BE_lecture_2.html)