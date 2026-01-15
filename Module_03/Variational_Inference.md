# Variational Inference

VI是一种贝叶斯概率解释方法下，估计模型参数的numerical method

## 1 Introduction from example: Latent Dirichlet Model, LDA

在叙述VI之前，我们来介绍一下LDA，LDA是一个层级贝叶斯模型，我们以一个经典的主题模型（Topic Model）例子来介绍它：

![](.\Screenshot 2025-11-18 at 01.06.17.png)

这里，数据是M个文档，我们想要一个模型能够自己分析文档，找到文档中隐藏的“主题”

- 基本假设：每一篇文档都是由多种主题混合而成的（例如，一篇文章可能 70% 是关于“体育”，30% 是关于“经济”），而每一个主题又是许多单词的概率分布。

右图中则是主题模型的概率图模型：

- 圆圈代表变量：
  - $\alpha$：超参数，控制文档中主题分布的稀疏程度。
  - $\theta$：特定文档$m_i \in M$的主题分布（e.g.：这篇文章主要讲什么主题？）。（更直观地说，它是这篇文章中的每一个词的主题的概率分布）
  - $z$：文档中第 $n_i \in N$ 个词所对应的具体主题。
  - $w$：实际观测到的单词（这是唯一涂成灰色的圆圈，表示这是**观测变量**，即我们实际能看到的数据）。
  - $\beta$：特定主题下的词分布（e.g.：“体育”主题下，“足球”这个词出现的概率？或者“经济”主题下，“银行”这个词出现的概率？）。
- 方框代表重复结构：
  - $N$： 表示一篇文档中有 $N$ 个单词，所以 $z$ 和 $w$ 的过程会重复 $N$ 次。
  - $M$：表示语料库中有 $M$ 篇文档，所以整个文档生成的过程会重复 $M$ 次。

+ 箭头表示生成过程：$\alpha$ 生成 $\theta$，$\theta$ 决定 $z$，而 $z$ 和 $\beta$ 共同决定了最终看到的单词 $w$。

**在module2对图模型的学习中，只有样本作为随机变量以节点形式存在于DAG中，这里怎么会有$\theta$和$\alpha$这种参数？这是否意味着参数也是随机变量？**答案是肯定的，主题模型作为一个LDA，它同样也是一个层级贝叶斯模型，我们从它开始介绍。

### 1.1 Hierarchical Bayesian Models, HBMs

层级贝叶斯模型是对普通的贝叶斯模型更进一步的贝叶斯解释。

> 贝叶斯模型就是按照贝叶斯学派对概率的解释，根据数据求解概率分布形式及参数的方法，$P(\theta|D)= \frac{P(D|\theta)P(\theta)}{P(D)}$

在贝叶斯模型中，我们使用一个由$\theta$参数化表示的概率分布$P(D)$来描述事件的样本分布情况，因此$P(D)$也可以写作$P(D|\theta)$，这里的$\theta$实际上决定了概率分布的形状，即决定了概率本身。而由于在贝叶斯学派的观点下，概率是一个随机变量，因此$\theta$也应该是一个随机变量，因此$\theta$有自己参数化分布$P(\theta|\alpha)$。理论上，由此往上可以一直循环这个“随机变量总是可以被参数化表示，而参数本身也是随机变量”的过程，但是在实际的应用中，我们往往需要考虑实际情况和模型的运行效率，一般当我们对于一个参数没有任何先验知识的时候，就会假定这个参数是一个固定的值，也称之为超参数，在LDA的例子中，超参数就是$\alpha$与$\beta$。因此在这里我们就建立起来了一个超参数$\alpha$到参数$\theta$再到样本的条件依赖关系。用图模型表达起来是这样的：
$$
\alpha \rightarrow \theta \rightarrow z
$$
有人可能会有疑惑，在概率图模型中，我们不是被告知每一个节点都是一个随机变量吗，怎么在这里超参数$\alpha$是固定的值还能在图模型中以一个节点的形式存在？这里的主要原因是我们希望在图模型中表达这种条件依赖关系，因此放宽了节点的定义标准。

### 1.2 Topic Model

回到主题模型的例子中，同样以$\alpha \rightarrow \theta \rightarrow z$举例，其描述了一个数据似然与先验的乘积关系（当然这里$\alpha$作为超参数，被视为一个确定的值，因此不以概率的形式呈现）：
$$
P(\theta|\alpha) \times P(z|\theta)
$$
我们再将$\alpha$作为超参数给定，因此有：
$$
P(z|\theta) \times P(\theta)
$$
这实际上在贝叶斯方法中就是未归一化的后验概率分布。在LDA中，先验$P(\theta)$是一个dirichlet分布，而单词对应的主题概率$P(z|\theta)$是一个categorical分布。

### 1.3 Prediction

我们关注的事情是这样的，现在我们有一些数据，即文档中的词，先验分布已知，假设$\beta$表示的每个主题下的词分布也是已知的，如何获得单词的主题（分布）$z$？

最大似然的做法是从数据$D$中，估计一个参数$\theta_{ML}$，对于一个新的样本$x$，计算：
$$
y = L(\theta_{ML},x)
$$
而贝叶斯方法则是根据数据$D$，估计一个参数$\theta$的分布，再求预测结果$y$的分布$P(y|x,D)$：
$$
P(y|x, D) = \int_{\theta}P(y|x,\theta)P(\theta|D)\mathrm{d}\theta
$$
显然，要获得最终预测结果的分布，我们需要求得后验概率。我们在本部分介绍的VI方法就是在贝叶斯学派下的一种求得后验概率的数值方法。

### 1.4 Sketch for VI: Mean Field Approach

<img src=".\Screenshot 2025-11-19 at 17.26.20.png" style="zoom:50%;" />

对于LDA问题，我们想要计算的实际上是$P(\theta, \beta,z| w_{\text{data}})$。然而，对这个条件概率的求解是intractable的，首先，显然这里的$z \rightarrow w \leftarrow \beta$组成了一个v-structure，在观测到$w$之后，$z$与$\beta$条件不独立，这会带来复杂的依赖关系；其次，贝叶斯定理的分母涉及对所有隐藏变量的高维积分/求和$${P(w_\text{data})} = \int_{\theta} \sum_{z} P(w_\text{data}, \theta, z) d\theta$$，因此我们无法直接写出$P(\theta, \beta,z| w_{\text{data}})$的closed-form solution（说人话就是算不出来）。

由于无法计算真实的 $P$，我们转向变分推断方法，不试图精确计算 $P$，而是寻找一个结构简单、计算容易的近似分布 $Q$ 来代替 $P$。

具体的，我们使用Mean Field Assumption，如右图所示，我们做出了这样的独立性假设，最重要的就是我们假设了$\theta$与$z$是相互独立的，因此我们有：
$$
Q(\theta, z) = Q(\theta \mid \gamma) Q(z \mid \phi)
$$
现在我们的任务从计算P转变为计算Q，具体的方法是，使用KL散度来衡量P与Q之间的差距，目标是最小化$D_{KL}(Q \Vert P)$。回想一下，KL散度具备非对称性，这意味着：
$$
D_{KL}(Q \Vert P) \neq D_{KL}(P \Vert Q)
$$
习惯上，我们一般把前者称为KL divergence，后者称为reverse Kullback-Leibler divergence，那么为什么VI选用前者来作为我们的优化对象呢？最简单直接的原因是因为KL divergence更好计算。二者的区别如下：

<img src=".\Screenshot 2025-11-19 at 20.50.43.png" style="zoom:40%;" />

图中表示的是二维高斯分布的一、二、三个标准差的分布情况，绿色表示的是真实的P的分布，红色图像表示的是（优化结束后的）用来估计P的分布Q，左图和右图分别是KL散度和逆KL散度下的图象。（可以看到，由于我们对Q假设了变量间的独立性，因此红色图象都是一个正圆。）我们观察到，左图中的Q分布较为集中，而右图中的Q分布方差较大，这是由于KL散度的计算方式决定的，因为我们的目标是去最小化KL散度，因此对左图，根据公式：
$$
\text{KL}(q || p) = \int q(z) \ln \frac{q(z)}{p(z)} dz = \mathbb{E}_q [\ln q(z) - \ln p(z)]
$$
如果 $p(z)$ 在某个区域非常小（接近 0），为了避免让KL散度变得无穷大，$q(z)$ 必须也为 0。因此，$q$ 不敢去覆盖 $p$ 概率低的区域，因此它会被一定程度上限制在P内，即使用K散度来计算的话，算法倾向于找到并拟合分布的一个峰值，同时会低估方差。而对右图，则恰恰相反，Q会尽可能地覆盖P不为0的区域，算法会试图保留所有的概率质量，同时高估方差。

<img src=".\Screenshot 2025-11-19 at 21.11.10.png" style="zoom:50%;" />

上图展示了VI估计条件后验概率分布的主要方式，使用一个近似分布Q来代替P，并用减小Q和P的KL散度的方式更新Q的参数。实际上，我们通过最大化ELBO来间接最小化KL散度，我们会在下一章介绍ELBO。

## 2 Evidence Lower Bound, ELBO

从问题出发，推导ELBO，我们有隐变量$z$和可观测变量和$x$，我们想要求出$q(z)$用来估计后验条件概率分布$p(z|x)$。
$$
p(z|x) = \frac{p(x|z)p(z)}{p(x)}
$$
marginal likelihood函数$p(x)$即Evidence，我们要求它的下界，这也等价于求其对数$\ln p(x)$的下界。
$$
\begin{align}
\ln p(x) 
&= \ln p(x) \int_zq(z)\mathrm{d}z \\
&= \int_z q(z)\ln p(x)\mathrm{d}z \\
&= \int_z q(z) \ln \frac{p(z|x)q(z)p(x)}{p(z|x)q(z)}\mathrm{d}z \\
&= \int_z q(z)\ln \frac{p(x,z)q(z)}{p(z|x)q(z)}\mathrm{d}z\\
&= \int_zq(z)\ln \frac{p(x,z)}{q(z)}\mathrm{d}z + \int_zq(z)\ln \frac{q(z)}{p(z|x)}\mathrm{d}z \\
& = -\int_zq(z)\ln \frac{q(z)}{p(x,z)}\mathrm{d}z + \int_zq(z)\ln \frac{q(z)}{p(z|x)}\mathrm{d}z\\
&= -D_{\text{KL}}(q(z)\Vert p(x,z))+D_{\text{KL}}(q(z)\Vert p(z|x))

\end{align}
$$
这里我们记$\mathscr{L}(q(z)) = -D_{\text{KL}}(q(z)\Vert p(x,z))$，实际上这就是我们的Lower Bound。

注意到：
$$
\ln p(x) = \mathscr{L}(q(z)) + D_{\text{KL}}(q(z)\Vert p(z|x))
$$
由于$\ln p(x)$是一个常数，因此有：
$$
\begin{align}
\min_q D_{\text{KL}}(q(z)\Vert p(z|x))\ &= \min_q ( \ln p(x)-\mathscr{L}(q(z)))\\
&=\max_q(\mathscr{L}(q(z)))
\end{align}
$$
因此最小化KL散度就等价于最大化ELBO。

## 3 Coordinate Ascent Variational Inference, CAVI

坐标上升方法在这里是一种用于求解最大化ELBO的数值方法，使用该方法需要对随机变量的各个维数特征做出平均场假设（Mean Field Assumption, MFA），即假设随机变量$z$的各个维数的特征都是相互独立的：
$$
q(z) = \prod^n_{i=1}q_i(z_i) = \prod^n_{i=1}q(z_i)
$$
其中，$z = z_1, \dots, z_n$，且每一个$q(z_i)$都是tractable的。这里$q(z)$被拆成了多个独立的$z$的子特征表示的随机变量的分布的乘积，拆得越碎，对于解算来说越简单，拆得越少则越模型拟合程度越好（因为假设更弱了）。

在coodinate ascent算法中，我们一次更新一个$q(z_i)$，将其他的$q(z_i)$视为固定值，当遍历完$q(z_i)$后，重复这个更新过程，以期最大化ELBO，这也是为什么我们把ELBO$\mathscr{L}(q(z))$视作是$q(z)$的函数，在这里我们假定我们当前关注的分量是$z_j$，有：
$$
\begin{align}
\mathscr{L}(q(z)) &= \mathscr{L}(\prod q(z_i)) \\
&= \int_z \prod_i q(z_i) \ln \frac{p(x,z)}{\prod_l q(z_l)}\mathrm{d}z\\
&= \int_z \left[ \prod_i q(z_i) \right] \ln p(x,z)\mathrm{d}z
 - \int_z \left[ \prod_i q(z_i) \right] \sum _l \ln q(z_l) \mathrm{d}z \\
&= \int_{z_{j}}q(z_j) \left[ \int_{z_{-j}} \left[\prod_{i,i\neq j} q(z_i) \right] \ln p(x,z)\mathrm{d}{z_{-j}} \right] \mathrm{d}z_{j} - \sum _l \int _{z_{-l}} \left[\prod_{i,i \neq l}q(z_i) \right] \left[ \int_{z_l}q(z_l) \ln q(z_l)\mathrm{d}z_l\right]\mathrm{d}z_{-l}
\end{align}
$$

> 这里index名字的区别（$i$和$l$）是为了避免后续展开的时候引起变量名冲突
>
> 后两步推导实际上就是单独拿出来一个$z_j$ 和$z_l$
>
> $\int_z f(z)\mathrm{d}z$是一个多重积分，因为$z$是一个多元随机变量，$z_{-j}$表示多远随机变量z抛去一个分量$z_j$剩下的其他的分量

在第一项中，令：
$$
\ln \tilde{p}(x,z_j) =  \int_{z_{-j}} \left[\prod_{i,i\neq j} q(z_i) \right] \ln p(x,z)\mathrm{d}{z_{-j}}
$$

> 这里我们将$z_{i,i \neq j}$全部视为常数，因为在CAVI中，我们一次只更新一个分量，因此我们可以说，这一项是$x$和$z_j$的函数。

观察到：
$$
\begin{align}
\ln \tilde{p}(x,z_j) 

&= \int_{z_{-j}} \left[\prod_{i,i\neq j} q(z_i) \right] \ln p(x,z)\mathrm{d}{z_{-j}} \\

&= \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]

\end{align}
$$
而对第二项，对$z_{-l}$来说，第二个括号里的部分可以视作常数，此时剩余项对$z_{-l}$的积分恰好为对概率的积分，为1，因此有：
$$
\sum _l \int _{z_{-l}} \left[\prod_{i,i \neq l}q(z_i) \right] \left[ \int_{z_l}q(z_l) \ln q(z_l)\mathrm{d}z_l\right]\mathrm{d}z_{-l} = \sum_l \int_{z_l}q(z_l) \ln q(z_l)\mathrm{d}{z_l}
$$
因此我们可以将ELBO改写成这样：
$$
\mathscr{L}(q(z_j)) = \int_{z_j}q(z_j)\ln \tilde{p}(x,z_j) \mathrm{d}z_{j} - \sum_l \int_{z_l}q(z_l) \ln q(z_l)\mathrm{d}{z_l}
$$
我们此前假设$z_j$是我们当前关注的分量，因此有：
$$
\begin{align}
\mathscr{L}(q(z_j)) &= \int_{z_j}q(z_j)\ln \tilde{p}(x,z_j) \mathrm{d}z_{j} - \sum_l \int_{z_l}q(z_l) \ln q(z_l)\mathrm{d}{z_l} \\
&= \int_{z_j}q(z_j)\ln \tilde{p}(x,z_j) \mathrm{d}z_{j} - \int_{z_j}q(z_j) \ln q(z_j)\mathrm{d}{z_j} - \text{constant} \\
&\propto \int_{z_j}q(z_j)\ln \tilde{p}(x,z_j) \mathrm{d}z_{j} - \int_{z_j}q(z_j) \ln q(z_j)\mathrm{d}{z_j} \\
&= \int_{z_j}q(z_j) \ln \frac{\tilde{p}(x,z_j)}{q(z_j)} \mathrm{d}z_j \\
&= -D_{\text{KL}}(q(z_j) \Vert \tilde{p}(x, z_j))
\end{align}
$$
我们的目标是最大化ELBO，且根据KL散度的定义，$-D_{\text{KL}}(\cdot \mid \cdot) \leq 0$，当且仅当两个分布相等时等号成立，因此：
$$
\begin{align}
&\max \mathscr{L}(q(z_j))\\
\Leftrightarrow & \max \left(-D_{\text{KL}}(q(z_j) \Vert \tilde{p}(x, z_j))\right)\\
\Leftrightarrow & -D_{\text{KL}}(q(z_j) \Vert \tilde{p}(x, z_j)) = 0 \\
\Leftrightarrow & q(z_j) = \tilde{p}(x,z_j)\\
\Leftrightarrow & \ln q(z_j) = \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right] 
\end{align}
$$
令$\ln q(z_j) = \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]$相等是我们可以做到的，因此由此我们得到了最终的优化目标，整个CAVI算法可以被总结如下：

while not converge, do:

1. pick $z_j \in \{z_n\}$
2. upate $z_j$：$ \ln q(z_j) \leftarrow \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]$

这里在挑选$z_j$的时候，有两种方式：

+ 第一种是对所有的$\{z_n\}$，依次挑选每一个分量作为优化对象；
+ 第二种是从$\{z_n\}$中随机挑选分量优化。

那么什么时候可以视为算法收敛了呢？同样也有两种方式，

+ 第一种是计算ELBO，比如当参数更新后，我们计算ELBO的变量小于一个特定值就可以视为收敛了；
+ 第二种是计算$q(z)$，当更新参数后，我们发现其每一个分量$q(z_i)$的增量小于一个特定的值，可视为收敛。

另一件事情是我们该如何初始化$q(z)$，通常情况下来说，我们可以从一个人为指定的prior进行采样，获取$z_i$的值，这是一种随机的方式，但是如果我们发现使用这种参数初始化方式，算法并没有收敛，那么可以先使用一种Heuristic方法求解问题，获得一些值，再根据这些值使用CAVI进行求解，但总的来说这种方式并不是很理想，只是作为参数随机化方式不奏效时的补充。

## 4 CAVI for BMM(Bernoulli Mixture Model)

当我们说CAVI for BMM的时候，我们指的是观测数据服从BMM分布

### 4.1 Mixture Model and Bernoulli Mixture Model

混合模型是一种概率模型，用来表示一个总体分布是由若干个子分布（Components） 混合而成的。混合模型的数学定义如下：

假设随机变量 $X$ 服从一个混合模型，其概率密度函数（PDF）或概率质量函数（PMF）形式如下：
$$
P(x) = \sum_{k=1}^{K} \pi_k P(x \mid \theta_k)
$$

+ **$K$**：混合的组分数量（例如：男女，$K=2$）。
+ $\pi_k$ (Mixing Coefficients)：第 $k$ 个组分的权重（或先验概率）。
  + 约束：$\sum_{k=1}^K \pi_k = 1$ 且 $\pi_k \ge 0$。
  + 物理意义：任取一个数据点，它属于第 $k$ 类的概率。
+ $P(x \mid \theta_k)$ (Component Distributions)：第 $k$ 个组分的概率分布。
  - 通常假设所有组分属于同一个参数族（例如都是高斯分布），但参数 $\theta_k$ 不同（如均值 $\mu_k$ 和方差 $\Sigma_k$ 不同）。

从数学形式上来看混合模型就是同参数族概率模型的加权线性叠加（或者更严格地说，是同参数族概率模型的凸组合），简单来说，它的核心思想是：“数据不是来自单一的源头，而是来自 $K$ 个不同的源头，但我们不知道每个数据具体来自哪个源头。”

伯努利混合模型顾名思义，就是概率模型的形式是伯努利分布。

### 4.2 DAG for BMM

下图是一个典型的BMM模型下的概率模型的有向无环图模型（需要注意的是这里的BMM实际上是一个多维BMM）即：

<img src=".\Screenshot 2025-11-22 at 15.41.58.png" style="zoom:50%;" />

我们介绍一个每个变量的含义：

+ ${x}=x^1,\dots, x^N$表示所有的可观测数据，每个数据点为$x^n = x_1^n, \dots, x_L^n$，$n \in N$表示数据样本的个数，$L$表示每一个数据样本的长度（即特征数）。由于我们是BMM模型，因此这里的x的取值只有0和1。
+ $z=z^1,\dots, z^n$表示所有的隐变量，$z^n$则是对应于每一个$x^n$的隐变量（或者说就是我们期望得到的预测变量，通常来说以class label的形式呈现），同样有$N$个。隐变量的取值为$1$到$K$中的一个数，$z^n \in \{1, \dots, K\}$。
+ $\theta = \theta^1, \dots, \theta^K$表示生成可观测数据$x$的分布（或分布参数），具体地，由于我们的模型是多元BMM，因此每个$\theta^k = \theta^k_1,\dots, \theta^k_L$对应于一个一维伯努利分布的概率值。

在定义了基础的变量之后，我们需要进一步描述先验：

+ 我们使用一个beta分布来描述参数$\theta^k_l$的先验：$\theta^k_l \sim \text{Beta}(\beta, \beta')$。
+ 针对变量$z^n \in \{1,\dots, K\} $，根据其取值，显然服从categorical分布$z^n \sim \text{Cat}(\pi)$，

+ 我们使用一个由$\alpha$参数化表示的Dirichlet分布来描述参数$\pi$的先验$\pi \sim \text{Dir}(\alpha)$
+ 因此有了$z^n$和$\theta^k_l$的分布表示后，$x^n_l$的条件分布可以被表示为$x^n_l|(z^n=k) \sim \text{Ber}(\theta^k_l)$

> 这里的$\alpha$、$\beta$、$\beta'$和$\pi$实际上都是向量

我们的终极任务是要在给定$x$的情况下去找到：
$$
P(\pi, z, \theta| x)
$$
同时我们已经知道可以通过CAVI来近似估计这个值，那么跟据CAVI的算法，我们需要计算$\ln p(x,\theta,z, \pi)$。由上述图结构，我们可以写出联合概率分布：
$$
\begin{align}

P(\pi, z, x, \theta) &= P(\pi|\alpha)\left(\prod_nP(z^n|\pi)\right)\left(\prod_{k,l}P(\theta^k_l|\beta,\beta')\right) \left(\prod_{n,l}P(x^n_l|z^n,\theta)\right)\\

&\propto \prod_k\pi_k^{\alpha_k -1}\left( \prod_{n,k}\pi_k^{\mathbb{I}(z^n=k)}\right)\left( \prod_{k,l}(\theta^k_l)^{\beta-1}(1-\theta^k_l)^{\beta'-1} \right)\left( \prod_{n,l,k}\left((\theta_l^k)^{\mathbb{I}(x^n_l=1)}(1-\theta^k_l)^{\mathbb{I}(x^n_l=0)}\right)^{\mathbb{I}({z^n=k})} \right)

\end{align}
$$

> + 这里我们直接省略了每个分布的归一化常数
> + 这里第二行中的最后一项的对k的遍历及$(\cdot)^{\mathbb{I}(z^n=k)}$是因为这是一个**混合模型**，同时我们只要那个$z^n=k$的伯努利，其他的都不需要，所以在乘积项中以1体现就行。
> + 这里隐含了一个条件，即我们认为$\theta^k_l$对k和l都是独立的，这意味着，我们假设了子伯努利模型的独立性及特征之间的独立性，前者是BMM本身做出的假设，后者正是朴素贝叶斯的特征独立性假设；$x^n_l$同理，包含了数据样本之间的独立性及朴素贝叶斯的特征独立性。

因此，有：
$$
\begin{align}
\ln p(x,\theta, z, \pi) &\propto \sum_k \left[(\alpha_k-1)\ln \pi_k \right] + \sum_{n,k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right]\\ 

&+ \sum_{k,l}\left[ (\beta_l-1)\ln\theta^k_l + (\beta'_l-1)\ln(1-\theta^k_l) \right] \\

&+ \sum_{n,l,k}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right]
\end{align}
$$
同样的，在这里我们应用mean-field assumption，假设$q(\cdot)$中各个参数的独立性，定义：
$$
q(\theta, z,\pi) = q(\pi)\prod_{k,l}q(\theta^k_l)\prod_{n}q(z^n)
$$
这就是我们用于估计posterior的q，在第三章中我们获得了最终计算单个参数的q的方法，即：
$$
\ln q(z_j) = \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]
$$
因此这里需要分别计算每一个参数的$\ln q(\cdot)$，即$\ln q(\pi)$、$\ln q(\theta)$与$\ln q(z)$，我们一个个来看，首先计算$\ln q^*(\pi)$：
$$
\begin{align}
\ln q^*(\pi) &=\mathbb{E}_{q(\theta)q(z)}\left[\ln p(x, \pi, \theta, z)\right] \\
&\propto \mathbb{E}_{q(\theta)q(z)} \left[ \sum_k \left[(\alpha_k-1)\ln \pi_k \right] + \sum_{n,k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right] \right] \\
&= \sum_k \left[(\alpha_k-1)\ln \pi_k \right] + \mathbb{E}_{q(\theta)q(z)}\left[ \sum_{n,k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right]\right] \\
&= \sum_k \left[(\alpha_k-1)\ln \pi_k \right] + \mathbb{E}_{q(z)}\left[ \sum_{n,k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right]\right] \\
&= \sum_k \left[(\alpha_k-1)\ln \pi_k \right] +  \sum_{n,k} \left[ q(z^n=k) \ln \pi_k \right] \\
&= \sum_{k}\left[ \left((\alpha_k-1)+\sum_nq(z^n=k)\right)\ln \pi_k\right] \\
\end{align}
$$

> + 这里值得注意的是，我们在计算$\ln q(\cdot)$的时候，其余的不包含当前变量的项可以视为常数项，常数项最终只作为一个概率分布的归一化常数存在，因此可以省略。
> + 我们使用$(\cdot)^*$来表示这里的q应用来平均场独立性假设。
> + categorical分布的indicator function的期望就是事件发生的概率，证明如下：
>
> 	假设随机变量 $Z$ 服从某个分布，其取值为 $k$ 的概率是 $P(Z=k)$。
>
>   我们要计算指示函数 $f(Z) = \mathbb{I}(Z=k)$ 的期望值 $\mathbb{E}[f(Z)]$。
>
>   根据离散型期望的定义：$\mathbb{E}[g(Z)] = \sum_{\text{all } z} g(z) \cdot P(Z=z)$
>
>   把它套进去：
>
>   $$\begin{aligned} \mathbb{E}[\mathbb{I}(Z=k)] &= \sum_{j} \mathbb{I}(j=k) \cdot P(Z=j) \\ &= \underbrace{1 \cdot P(Z=k)}_{\text{当 } j=k \text{ 时}} + \underbrace{0 \cdot P(Z \neq k)}_{\text{当 } j \neq k \text{ 时}} \\ &= P(Z=k) \end{aligned}$$
>
>   所以：**指示函数的期望 = 事件发生的概率**。

得到了q的对数后，我们可以对它还原为q：
$$
q^*(\pi) \propto \prod_{k=1}^K \pi_k^{(\alpha_k + \sum_nq(z^n=k) - 1)}
$$
很显然，$q^*(\pi)$是一个Dirichlet分布，满足：
$$
\pi \sim \text{Dir}(\alpha_1+\sum_nq(z^n=1), \dots, \alpha_K + \sum_nq(z^n=K))
$$
沿着上面的思路，我们再来计算$ q^*(\theta^k_l)$。首先我们记：
$$
\mathbb{E}_{q(-\theta^k_l)} = \mathbb{E}_{q(z)q(\pi)\prod _{k'\neq k,l' \neq l}q(\theta^{k'}_{l'})}
$$
继而计算$\ln q^*(\theta^k_l)$：
$$
\begin{align}

\ln q^*(\theta^k_l) &= \mathbb{E}_{q(-\theta^k_l)}\left[\ln p(x,z,\theta,\pi)\right]\\

&\propto \mathbb{E}_{q(-\theta^k_l)} \left[ \sum_{k,l}\left[ (\beta_l-1)\ln\theta^k_l + (\beta'_l-1)\ln(1-\theta^k_l) \right] + \sum_{n,l,k}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right] \right] \\

&\propto \mathbb{E}_{q(-\theta^k_l)} \left[ \left[ (\beta_l-1)\ln\theta^k_l + (\beta'_l-1)\ln(1-\theta^k_l) \right] + \sum_{n}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right] \right] \\

&= \left[ (\beta_l-1)\ln\theta^k_l + (\beta'_l-1)\ln(1-\theta^k_l) \right] + \mathbb{E}_{q(-\theta^k_l)}\left[ \sum_{n}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right] \right]\\

&= \left[ (\beta_l-1)\ln\theta^k_l + (\beta'_l-1)\ln(1-\theta^k_l) \right] + \sum_{\{n|x^n_l=1\}}q(z^n=k) \ln \theta^k_l + \sum_{\{n|x^n_l=0\}}q(z^n=k) \ln(1-\theta^k_l)\\

&= \left(\sum_{\{n|x^n_l=1\}}q(z^n=k)+\beta_l-1\right) \ln \theta^k_l + \left(\sum_{\{n|x^n_l=0\}}q(z^n=k) + \beta'_l - 1\right) (1 - \theta^k_l)
\end{align}
$$

> 这里我们是把一个特定的$\theta^k_l$当作变量，因此我们其他的$\theta$还是被视为常数，因此在这里我们丢掉对$k$和$l$的求和$\sum_{kl}$

之后原则上我们应该直接对等式取以$e$为底的指数，从而获取$\ln q^*(\theta^k_l)$，但是这里我们提前知道了这是一个Beta分布，因此我们直接对beta分布的分布函数取自然对数，我们发现也是这样一个形式：
$$
(\alpha - 1)\ln\theta + (\beta-1)(1-\theta)
$$
因此$q^*(\theta^k_l)$是一个Beta分布，满足：
$$
\theta^k_l \sim \text{Beta}(\sum_{\{n|x^n_l=1\}}q(z^n=k)+\beta_l, \sum_{\{n|x^n_l=0\}}q(z^n=k) + \beta'_l)
$$
最后，计算$\ln q^*(z^n)$，我们计：
$$
\mathbb{E}_{q(-z^n)} = \mathbb{E}_{q(\theta)q(\pi)\prod _{n'\neq n}q(z^{n'})}
$$
因此有：
$$
\begin{align}
\ln q^*(z^n) &= \mathbb{E}_{q(-z_n)}[\ln p(x,z, \theta, \pi)]\\

&\propto \mathbb{E}_{q(-z_n)} \left[ \sum_{n,k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right] + \sum_{n,l,k}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right] \right]\\

&\propto \mathbb{E}_{q(-z_n)} \left[ \sum_{k} \left[\mathbb{I}(z^n=k) \ln \pi_k \right] + \sum_{l,k}\left[\mathbb{I}(z^n=k)\left( \mathbb{I}(x^n_l=1)\ln\theta^k_l + \mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)\right) \right] \right]\\

&= \sum_k\left[\mathbb{I}(z^n=k)\right]\left(\mathbb{E}_{q(-z^n)}[\ln\pi_k]+\sum_l\mathbb{E}_{q(-z^n)}[\mathbb{I}(x^n_l=1)\ln\theta^k_l] + \sum_l\mathbb{E}_{q(-z^n)}[\mathbb{I}(x^n_l=0)\ln(1-\theta^k_l)]\right)\\

&=\sum_k\left[\mathbb{I}(z^n=k)\right]\left(\mathbb{E}_{q(-z^n)}[\ln\pi_k]+\sum_{\{l|x^n_l = 1\}}\mathbb{E}_{q(-z^n)}[\ln\theta^k_l] + \sum_{\{l|x^n_l=0\}}\mathbb{E}_{q(-z^n)}[\ln(1-\theta^k_l)]\right)\\
\end{align}
$$

这里我们先假设期望项是可解的，同时计：
$$
\ln \gamma_k =\mathbb{E}_{q(-z^n)}[\ln\pi_k]+\sum_{\{l|x^n_l = 1\}}\mathbb{E}_{q(-z^n)}[\ln\theta^k_l] + \sum_{\{l|x^n_l=0\}}\mathbb{E}_{q(-z^n)}[\ln(1-\theta^k_l)]
$$
因此有：
$$
\begin{align}
&\ln q^*(z^n) \propto \sum_k\left[\mathbb{I}(z^n=k)\right] \ln\gamma_k\\
\Leftrightarrow &q^*(z^n) \propto \prod_k \gamma_k^{\mathbb{I}(z^n=k)}
\end{align}
$$
很显然，$q^*(z^n)$是一个典型的categorical分布，满足：
$$
z^n \sim \text{Cat}(\frac{\gamma_1}{\sum_k\gamma_k},\dots, \frac{\gamma_K}{\sum_k\gamma_k})
$$
我们再回过头来看一下两个期望项$\mathbb{E}_{q(-z^n)}[\ln \theta^k_l]$与$\mathbb{E}_{q(-z^n)}[\ln (1-\theta^k_l)]$，我们在之前的计算中得到$\theta^k_l$服从一个Beta分布，由此我们可以使用Digamma函数计算期望：
$$
\begin{align}
\mathbb{E}[\ln \theta] = \psi(\alpha) - \psi(\alpha + \beta)\\
\mathbb{E}[\ln (1-\theta)] = \psi(\beta) - \psi(\alpha + \beta)
\end{align}
$$
其中，$\psi(\cdot)$表示Digamma函数。

> $\theta_l^k$ 服从 Beta 分布。假设它的参数是 $\alpha$ 和 $\beta$（对应图中的更新后参数）：
>
> ​	$$\theta \sim \text{Beta}(\alpha, \beta)$$
>
> 我们想求的是 $\ln \theta$ 的期望。结论公式非常简单：
>
> ​	$$\mathbb{E}[\ln \theta] = \psi(\alpha) - \psi(\alpha + \beta)$$
>
> 同理，对于 $\ln(1-\theta)$：
>
> ​	$$\mathbb{E}[\ln (1-\theta)] = \psi(\beta) - \psi(\alpha + \beta)$$
>
> 这里的 $\psi(x)$ 就是 **Digamma 函数**。

因此我们的到了使用CAVI计算$q(\theta, z,\pi) = q(\pi)\prod_{k,l}q(\theta^k_l)\prod_{n}q(z^n)$中每个乘积项的方法，通过每次固定其余参数，只更新一个参数，遍历所有参数后，我们就得到了最终的$q(\theta, z, \pi)$，也就是我们最终对后验概率的估计。

> **CAVI的问题**：
>
> 在经过上述的分析之后，我们完整地过了一遍使用CAVI算法估计后验概率的流程。不难发现，在算法流程中，我们还是需要判定各个子参数各自的分布，继而求参数，这个过程需要每个分布都是我们熟悉的分布，同时我们对每个似然凑好了它的共轭先验，这使得在每个分布的参数都是可以直接计算得到封闭解的。但是当我们遇到一个不常用的分布函数的时候，CAVI算法就束手无策了，此时就得用到我们在后面即将介绍的SVI或者BBVI算法，本质上它们的解决方案就是放弃求解析解，转而使用蒙特卡洛采样估计一个数值解。

## 5 CAVI for Topic Model

在学习了CAVI在BMM上的应用后，现在我们进入Topic Model的分析与推导：

<img src=".\Screenshot 2025-11-25 at 21.43.33.png" style="zoom:50%;" />

+ D表示文档的总数
+ N表示每篇文档中包含的单词数量（注意N在D的方框里，说明每篇文章的N可以不同）
+ K表示topic的数量，比如如果主题有体育、经济、教育，那么K=3

在数学上，我们对主题的定义是，一个特定的包含了所有可能出现的词及对应的出现概率的分布。（因此我们可以把它想象成一个面数为词数量的骰子，每一面都有自己的发生概率），我们定义所有可能出现词的数量为$V$，因此也可以将它理解为一个长度为$V$的词典。

+ $\beta_k$是一个长度为V的向量，向量中的每一个元素$\beta_{k,v}$代表了在当前主题下，一个特定的词的发生概率，每一个主题下所有的词的发生概率在一起组成了一个完备的概率空间（$\sum_v^V\beta_{k,v} = 1$），$\beta_k$表示一个特定的主题$k$下的一个独立的分布，显然$\beta_v$服从一个Dirichlet分布，$\beta_v \sim \text{Dir}(\eta)$
+ $w_{d,n}$表示我们实际观测到的一个文档下的一个词，它是一个标量，其取值空间为字典里的所有词$w_{d,n} \in \{1,\dots,V\}$，从实际上来说，它应该是从一个categorical分布中采样得到的，但是由于它是观测量，是一个确定的值，因此不需要使用分布来表示它。
+ $z_{d,n}$表示一个文档下的一个词$w_{d,n}$对应的主题，它也是一个标量，其取值空间为主题空间中的所有主题$z_{d,n} \in \{1,\dots, K\}$，因此易知$z_{d,n}$应该服从一个Cat分布，$z_{d,n} \sim \text{Cat}(\theta_d)$
+ $\theta_d$是一个长度为K的概率向量，向量中的每一个元素$\theta_{d,k}$代表当前文档是一个特定的主题的概率，类似的，每一个文档下所有的主题的概率在一起组成了一个完备的概率空间（$\sum_{k}^K\theta_{d,k} = 1$），同样易得$\theta_d$服从一个Dirichlet分布，$\theta_{d} \sim \text{Dir}(\alpha)$
+ $\alpha$和$\eta$是分别控制两个Dirichlet分布的超参数

> $\alpha$、$\eta$都是向量

这里我们根据上述的描述补充一点定义：

$z = z_1, \dots, z_D$，$z_d = z_{d1},\dots, z_{dN}$

$w = w_1, \dots, w_D$，$w_d = w_{d1},\dots,w_{dN}$

$\theta = \theta_1, \dots, \theta_D$，$\theta_d = \theta_{d1}, \dots, \theta_{dK}$

$\beta = \beta_1,\dots,\beta_K$，$\beta_k = \beta_{k1}, \dots, \beta_{kV}$

为了方便后续公式推导，我们首先引入一个符号变更：
$$
z_{dn}=k \Leftrightarrow z_{dn}^k=1 \\
w_{dn}=v \Leftrightarrow w_{dn}^v=1
$$
这是一个one-hot表示方法，也是一种不那么严格符合数学符号使用规范的写法，对第一行的等价式，在左式中，$z_{dn}^k$是一个取值为$\{1,\dots,K\}$的标量，而在右式中$z_{dn}^k$（k表示上标），是一个长度为K的向量，它的第k个分量为1，其余的全部为0。第二行的等价式同理。

> 之后我们都应用这种记号，并且相应的，将$z_{dn}$和$w_{dn}$分别视为一个长度为k和v的向量。

接下来我们继续推导，与4.2类似，我们的目标是求出后验概率$p(\theta, \beta, z|w)$，但是因为它是intractable的，因此我们选择使用$q(\theta,\beta, z)$来估计后验概率，为了应用CAVI方法， 我们需要计算$p(\theta, \beta, z, w)$，根据DAG我们得到：
$$
\begin{align}
p(\theta,\beta, z,w) &= p(\theta)p(\beta)p(z|\theta)p(w|z,\beta)\\
&\propto \prod_dp(\theta_d)\prod_kp(\beta_k)\prod_{d,n}p(z_{dn}|\theta_d)\prod_{d,n}p(w_{dn}|z_{dn},\beta_k) \\

&\propto \prod_{d,k} \theta_{dk}^{\alpha-1} \prod_{k,v}\beta_{kv}^{\eta-1}\prod_{d,n,k}\theta_{dk}^{z_{dn}^k}\prod_{d,n,k,v}\beta_{kv}^{z_{dn}^k \cdot w_{dn}^v}\\


\end{align}
$$

> 这里对d的连乘假设了文档间的独立性（文档顺序可交换），对k的连乘假设了主题间的独立性（主题顺序可交换），对n的连乘假设了词与词之间的独立性（词顺序可交换）

因此我们可以得到：
$$
\begin{align}
	\ln p(\theta,\beta, z,w) &\propto \sum_{d,k}\left[(\alpha-1)\ln \theta_{dk}\right] + \sum_{k,v}[(\eta-1)\ln \beta_{kv}]+ \sum_{d,n,k}\left[z_{dn}^k \ln \theta_{dk}\right] + \sum_{d,n,k,v}\left[z_{dn}^kw_{dn}^v \ln \beta_{kv}\right]
\end{align}
$$
接下来我们使用$q(\theta,\beta, z)$来近似$p(\theta,\beta,z|w)$，应用mean-field assumption，有：
$$
q(\theta,\beta, z) = \prod_dq(\theta_d) \prod_k q(\beta_k) \prod_{d,n}q(z_{dn})
$$
根据CAVI的更新公式，我们分别计算各参数的$\ln q(\cdot)$：
$$
\begin{align}
\ln q^*(\theta_d) &= \mathbb{E}_{-\theta_d}\left[\ln p(\theta,\beta,z,w)\right] \\
&\propto \mathbb{E}_{-\theta_d}\left[ \sum_{d,k}\left[(\alpha-1)\ln \theta_{dk}\right] +  \sum_{d,n,k}\left[z_{dn}^k \ln \theta_{dk}\right]\right]\\

&= \mathbb{E}_{-\theta_d}\left[ \sum_{k}\left[(\alpha-1)\ln \theta_{dk}\right] +  \sum_{n,k}\left[z_{dn}^k \ln \theta_{dk}\right]\right]\\

&= \sum_{k}\left[(\alpha-1)\ln \theta_{dk}\right] + \sum_k\left[\sum_{n}\left[\mathbb{E}_z\left[z^k_{dn}\right]\right] \ln \theta_{dk} \right] \\

&= \sum_{k}\left[(\alpha-1)\ln \theta_{dk}\right] + \sum_k\left[\sum_{n}\left[q(z_{dn}=k)\right] \ln \theta_{dk} \right] \\
\end{align}
$$
因此，
$$
q^*(\theta_d) \propto \prod_k \theta_{dn}^{\alpha-1 + \sum_nq(z_{dn}=k)}
$$
说明$q^*(\theta_d)$是一个Dirichlet分布：
$$
\theta_d \sim \text{Dir}(\alpha+\sum_nq(z_{dn}=1),\dots,\alpha+\sum_nq(z_{dn}=K))
$$
继续：
$$
\begin{align}
	\ln q^*(\beta_k) &= \mathbb{E}_{-\beta_k}\left[\ln p(\theta,\beta,z,w)\right] \\
	
	&\propto \mathbb{E}_{-\beta_k}\left[ \sum_{k,v}[(\eta-1)\ln \beta_{kv}] + \sum_{d,n,k,v}\left[z_{dn}^kw_{dn}^v \ln \beta_{kv}\right] \right]\\
	
	&= \mathbb{E}_{-\beta_k}\left[ \sum_{v}[(\eta-1)\ln \beta_{kv}] + \sum_{d,n,v}\left[z_{dn}^kw_{dn}^v \ln \beta_{kv}\right] \right]\\
	
	&= \sum_{v}[(\eta-1)\ln \beta_{kv}] + \mathbb{E}_{-\beta_k} \left[ \sum_v \left[ \sum_{d,n}\left[z_{dn}^kw_{dn}^v \right]\ln \beta_{kv} \right] \right] \\
	
	&= \sum_{v}[(\eta-1)\ln \beta_{kv}] +  \sum_v \left[ \sum_{d,n}\left[q(z_{dn}=k) w_{dn}^v \right]\ln \beta_{kv} \right] \\
	
\end{align}
$$
因此，
$$
q^*(\beta_k) \propto \prod_v \beta_{kv}^{\eta-1 + \sum_{d,n}q(z_{dn}=k)w_{dn}^v}
$$
说明$q^*(\beta_k)$是一个Dirichlet分布：
$$
\beta_k \sim \text{Dir}(\eta+\sum_{d,n}q(z_{dn}=k)w^1_{dn},\dots,\eta+\sum_{d,n}q(z_{dn}=k)w^V_{dn})
$$
这里我们为上述的分布引入向量表示方法：
$$
\beta_k \sim \text{Dir}(\bar\eta+\sum_{d,n}q(z_{dn}=k)w_{dn})
$$
此时这里的$\bar\eta$和$w_{dn}$都是向量，其与之前的表示方法完全等价。

继续：
$$
\begin{align}
\ln q^*(z_{dn}) &= \mathbb{E}_{-z_{dn}} \left[\ln p(\theta,\beta,z,w)\right] \\

&\propto  \mathbb{E}_{-z_{dn}} \left[ \sum_{d,n,k}\left[z_{dn}^k \ln \theta_{dk}\right] + \sum_{d,n,k,v}\left[z_{dn}^kw_{dn}^v \ln \beta_{kv}\right] \right]\\

&\propto \mathbb{E}_{-z_{dn}} \left[ \sum_{k}\left[z_{dn}^k \ln \theta_{dk}\right] + \sum_{k,v}\left[z_{dn}^kw_{dn}^v \ln \beta_{kv}\right] \right]\\

&= \sum_k \left[ z_{dn}^k \left( \mathbb{E}_{\theta_{dk}}\left[ \ln \theta_{dk} \right]+\sum_v \left[ w_{dn}^k \mathbb{E}_{\beta_{kv}} \left[\ln \beta_{kv} \right] \right] \right) \right] \\

\end{align}
$$
计：
$$
\ln \gamma^*_k = \mathbb{E}_{\theta_{dk}}\left[ \ln \theta_{dk} \right]+\sum_v \left[ w_{dn}^k \mathbb{E}_{\beta_{kv}} \left[\ln \beta_{kv} \right] \right]
$$
得：
$$
q^*(z_{dn}) \propto \prod_k (\gamma_k^*)^{z_{dn}^k}
$$
说明$q^*(z_{dn})$是一个Categorical分布：
$$
z_{dn} \sim \text{Cat}(\frac{\gamma^*_1}{\sum_k \gamma^*_k},\dots, \frac{\gamma^*_K}{\sum_k \gamma^*_k})
$$
之后我们依然通过Digamma函数计算$\mathbb{E}_{\theta_{dk}}[\ln \theta_{dk}]$与$\mathbb{E}_{\beta_{kv}}[\ln \beta_{kv}]$，具体的计算方式参考4.2。

## 6 Summary

在这一部分的内容中，我们重点学习了使用CAVI方法估计后验概率的方法及其的两个实际应用。我们大致的思路链条是，后验概率P本身是难解的，因此我们需要使用一个概率分布Q近似P，为此需要让Q尽可能地贴近P，我们使用KL散度来衡量Q与P之间的近似程度的度量，因此我们需要最小化这两个分布之间的KL散度，而通过对对数证据函数的进一步展开和推导我们得到，最小化KL散度等价于最大化ELBO。

之后我们需要运用CAVI算法来最大化ELBO以实现使用Q对P的近似估计，CAVI方法的具体思路是，首先进行mean-field assumption假设参数间的独立性，在此基础之上对ELBO做每个独立的参数的factorication展开。之后，将其他的参数固定，只关注该参数分量的更新，通过一定的推导，能够得到最大化该参数分量的ELBO可以被转化成一个等式问题$\ln q(z_j) = \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right] + \text{const}$，这个等式中，RHS部分是能够求解的，因此直接依赖这个式子对该参数分量更新即可，当要更新其他参数分量时，同理将独立于它的其他的参数分量固定下来，继续按照这个公式更新，迭代上述过程，这就是CAVI的主要思想。需要注意的是，CAVI受到概率分布形式的限制，我们在定义模型的时候已经选好了似然概率分布及其对应的共轭先验，这是CAVI能够求得解析解的基础，一旦分布形式不满足于我们挑选好的分布形式，那么就无法使用CAVI直接求得Q的封闭解了。



### 补充：

（后续将这一部分的内容添加到合适的位置）我在这里有一个疑惑，既然CAVI提供的是解析解，那直接不就可以算出来吗？为什么还需要多轮迭代？答案是，因为我们在计算一个参数的最优估计时，需要将其他参数固定下来作为常数，那么在最开始更新的时候，当前使用的其他的参数的数值肯定是不准确的（实际上是通过超参数确定的），因此使用这些数据的优化结果也是不准确的。那么为什么通过迭代所有参数的独立更新过程就一定能收敛到近似最优呢？这正是CAVI的前两个字母表示的英文单词coordinate ascent的意义，从几何角度来说，每一次的更新，我们固定其余参数，永远在当前被视为变量的参数上往使得ELBO增大的方向走一步（实际上就是走到头），这个一步实际上就是Line Search 的解析解。然后再选择一个新的参数做为变量，迭代这过程，那么我们整个的路径就是一个锯齿状往上升的过程，只要ELBO函数本身是平滑的，就一定能够走到最优解，如果ELBO是凸函数，就能找到全局最优，如果是非凸的，说明函数是多峰的，那就可能会收敛到局部最优，这也是为什么CAVI非常依赖于参数初始化的原因。

## Appendix

4.2中的图模型下的联合概率分布中的样本的条件分布项也可以写成：
$$
\prod_{n,l}P(x^n_l|z^n,\theta^{k=z^n}_l)

\propto \prod_{n,l}(\theta_l^{k=z^n})^{\mathbb{I}(x^n_l=1)}(1-\theta^{k=z^n}_l)^{\mathbb{I}(x^n_l=0)}
$$
因为实际上正文中对k的遍历是为了挑选满足$k=z^n$的情况，$k \neq z^n$时的式子在连乘项中被indicator function置1，不改变式子。

