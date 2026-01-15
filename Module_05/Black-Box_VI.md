# Black-Box Variational Inference



## 1 Why SVI works

这份手写笔记虽然看起来有点潦草，但它非常关键！它实际上是在讲 SVI 算法背后的**数学引擎** —— **Robbins-Monro 算法（随机逼近理论）**。

简单来说，SVI 之所以能用“有噪声的梯度（只看一部分数据）”还能保证“收敛到正确结果”，全靠这张图里的数学定理撑腰。

作为教授，我帮你把这张“天书”翻译成清晰的数学逻辑：



### 1. 核心公式：随机更新规则

笔记中间写了一个更新公式：

$$x_{t+1} \leftarrow x_t + \rho_t h_t(x)$$

- **$x_t$**: 我们要优化的参数（在 SVI 里，这就是全局参数 $\lambda$）。
- **$\rho_t$**: **步长 (Step Size / Learning Rate)**。这是我们人为设定的，随着时间 $t$ 变化。
- **$h_t(x)$**: **有噪声的梯度估计**。
  - 如果是全量梯度下降，$h(x)$ 就是真梯度。
  - 但在 SVI 里，这是基于 Mini-batch 算出来的梯度（我们之前讨论过，它是真梯度的无偏估计，但包含了随机噪声）。

**笔记的意思是：** 我们虽然算不准梯度，但我们可以每次拿着这个“带噪声的指南针” $h_t(x)$，往前挪一小步 $\rho_t$。



### 2. 两个铁律：Robbins-Monro 条件

笔记最下方写了两个极其重要的不等式，这是保证算法**一定能收敛**的“法律条款”：

#### 条件一： $\sum_{t=1}^{\infty} \rho_t = \infty$

- **含义：** 步长的总和必须是无穷大。
- **物理直觉：** **“路漫漫其修远兮”。**
  - 不管你的初始点离最优解有多远（哪怕在天涯海角），只要你有足够的时间，你的步子加起来必须能走到那里。
  - 如果你设定的步长衰减太快（比如 $0.5^t$），总路程是有限的，万一最优解在终点之外，你就永远走不到了。

#### 条件二： $\sum_{t=1}^{\infty} \rho_t^2 < \infty$

- **含义：** 步长的平方和必须是有限的。
- **物理直觉：** **“不要一直抖”。**
  - 因为我们的梯度是有噪声的（方差 Variance），步长如果不快速减小，参数就会一直在最优解附近疯狂震荡，停不下来。
  - 平方和收敛限制了步长必须衰减得足够快，以此来抵消随机采样带来的噪声（Variance）。

常见的设置：

通常我们会设 $\rho_t = (t + \tau)^{-\kappa}$，其中 $\kappa \in (0.5, 1]$。这样既满足条件一（走得远），也满足条件二（收得住）。



### 3. 结论：收敛性 (Convergence)

笔记右下角写着：

$$x_* \text{ converges to a opt. of } f$$

这意味着：**只要满足上面两个关于步长 $\rho_t$ 的条件，即使每一步的梯度都是瞎蒙的（只要平均值是对的），经过无数次迭代后，参数 $x_t$ 一定会收敛到目标函数的（局部）最优解 $x^*$。** 

这里的f实际上是一个抽象的函数，可以是任何关于x的函数，而我们在这里想要计算的就是ELBO，因此f就是ELBO

### 教授的总结

这张 Slide 其实是在给 SVI 发“**安民告示**”：

> “大家不要怕用 Mini-batch 带来的噪声。数学家 Robbins 和 Monro 早就证明了，只要大家乖乖按照这两个规则去设定学习率 $\rho_t$，无论噪声多大，我们最终都能安全到达终点！”

这就是为什么你在 SVI 代码里看到学习率 $\rho_t$ 不能随便设，必须随着时间衰减的原因。





> AI给的内容不完整，1 comment里的内容还包含了其他一点的内容，需要后续检查（好吧其实本身就在说Robbins-Monro 算法的基本思想框架）
>
> 补充内容：
>
> Realization of Random Variables：可以理解为随机变量的具体观测结果



## 2 Unbiased Estimator of the Gradient of ELBO & Algorithm

推导ELBO的普通梯度的无偏估计

使用这个无偏估计更新q

但是BBVI的文章中提到了，在不使用Variance Reduction的前提下，原始方法基本用不了，因此必须得想办法降variance

Variance Reduction的方法有两种：

+ Rao Blackwellization / Collapsing
+ control variates



稍微总结一下，在BBVI中，我们暴力推导出generic的ELBO的梯度的无偏估计，这让我们能够采样q之后，更新q的参数（Robbins-Monro算法保证的），这个q一开始由超参数决定的或者直接随机得到，从q采样之后再利用采样得到的z更新这个q，然后迭代这个过程。想法很简单，但是问题在于，实际效果很差，原因在于单个采样得到的z方差太大了，因此现在的问题在于如何降低这个方差。

那么为什么在BBVI的普通版本中，方差很大呢，并且这个方差是怎么产生的，又是如何影响算法最终结果的？

答案在于我们计算得到的并不是真正的梯度，而是在单个样本下对梯度的无偏估计：

我们来看看 BBVI 最基础的梯度估计方法——**Score Function Estimator (REINFORCE)**。



首先我们需要证明普通梯度：$\nabla_\lambda\mathscr{L}(q(z)) = \nabla_\lambda \mathbb{E}_{q(z|\lambda)}\left[ \ln\frac{p(x,z)}{q(z|\lambda)} \right] = \mathbb{E}_{q(z|\lambda)} \left[ \nabla_\lambda \ln q(z|\lambda) \cdot (\ln p(x,z) - \ln q(z|\lambda)) \right]$，因为BBVI使用RHS的式子形式，证明如下：
$$
\begin{align}
	\nabla_\lambda\mathscr{L}(q(z)) 
	&= \nabla_\lambda \mathbb{E}_{q(z|\lambda)}\left[ \ln\frac{p(x,z)}{q(z|\lambda)} \right]\\
	
	&= \nabla_\lambda\int q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\mathrm{d}\lambda\\
	
	&= \int\nabla_\lambda\Bigg( q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda)) \Bigg)\mathrm{d}\lambda\\
	
	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda)) + \nabla_\lambda\Big( \ln p(x,z) - \ln q(z|\lambda) \Big)q(z|\lambda)\Bigg)\mathrm{d}\lambda\\
	
	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda + \int \Bigg(\nabla_\lambda\Big( \ln p(x,z) - \ln q(z|\lambda) \Big)q(z|\lambda)\Bigg)\mathrm{d}\lambda\\

	
\end{align}
$$
上式第二项：
$$
\begin{align}
	\int \Bigg(\nabla_\lambda\Big( \ln p(x,z) - \ln q(z|\lambda) \Big)q(z|\lambda)\Bigg)\mathrm{d}\lambda
	
	&= \int \Bigg(\Big( \nabla_\lambda\ln p(x,z) - \nabla_\lambda\ln q(z|\lambda) \Big)q(z|\lambda)\Bigg)\mathrm{d}\lambda\\
	
	&= \int \Bigg(\Big( 0 - \nabla_\lambda\ln q(z|\lambda) \Big)q(z|\lambda)\Bigg)\mathrm{d}\lambda\\

	
	
\end{align}
$$
其中，积分式中的第二项有：
$$
\begin{align}
\int \Big(\nabla_\lambda\ln q(z|\lambda)\Big) q(z|\lambda)\mathrm{d}\lambda

&= \int \frac{\nabla_\lambda q(z|\lambda)}{q(z|\lambda)} q(z|\lambda)\mathrm{d}\lambda\\

&= \int \nabla_\lambda q(z|\lambda)\mathrm{d}\lambda\\

&= \nabla_\lambda \int q(z|\lambda)\mathrm{d}\lambda\\

&= \nabla_\lambda (1) \\

&= 0
\end{align}
$$
因此，有：
$$
\begin{align}
	\nabla_\lambda\mathscr{L}(q(z)) 
	&= \nabla_\lambda \mathbb{E}_{q(z|\lambda)}\left[ \ln\frac{p(x,z)}{q(z|\lambda)} \right]\\
	
	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda\\

	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda\\
\end{align}
$$
又因为有：
$$
\nabla_\lambda \ln q(z|\lambda) = \frac{\nabla_\lambda q(z|\lambda)}{q(z|\lambda)} \Leftrightarrow \nabla_\lambda q(z|\lambda) = q(z|\lambda)\nabla_\lambda \ln q(z|\lambda)
$$
代入，得：
$$
\begin{align}
	\nabla_\lambda\mathscr{L}(q(z)) 
	&= \nabla_\lambda \mathbb{E}_{q(z|\lambda)}\left[ \ln\frac{p(x,z)}{q(z|\lambda)} \right]\\
	
	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda\\

	&= \int\Bigg( \nabla_\lambda q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda\\
	
	&= \int\Bigg( q(z|\lambda)\nabla_\lambda \ln q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg)\mathrm{d}\lambda\\
	
	&= \mathbb{E}_{q(z|\lambda)}\Bigg[\nabla_\lambda \ln q(z|\lambda)(\ln p(x,z) - \ln q(z|\lambda))\Bigg]
\end{align}
$$
证毕。

> 在这个推导中，最后的$\nabla_\lambda\ln q(z|\lambda)$被称为score function，对score function求对q的期望的计算结果为0:
> $$
> \mathbb{E}_{q(z|\lambda)}[\nabla \ln q(z|\lambda)] = 0
> $$
> 这是一个结论，证明过程在上述对ELBO的推导过程中。

之后，我们对这个ELBO使用Monte-Carlo方法得到无偏估计：
$$
\nabla_\lambda \mathscr{L} \approx \frac{1}{S} \sum_{s=1}^S \nabla_\lambda \log q(z^s|\lambda) \Big( \log p(x, z^s) - \log q(z^s|\lambda) \Big) \\

\text{where } \quad z^s \sim q(z|\lambda)
$$
根据上述推导，我们想计算的真实梯度是：

$$\nabla_\lambda \mathcal{L} = \mathbb{E}_{q(z|\lambda)} \left[ \nabla_\lambda \ln q(z|\lambda) \cdot \underbrace{(\ln p(x,z) - \ln q(z|\lambda))}_{\text{瞬间奖励 } R(z)} \right]$$

我们通过采样 $z \sim q(z|\lambda)$ 得到的单次估计量（Realization）是：

$$
\hat{g} = \nabla_\lambda \ln q(z|\lambda) \cdot R(z)
$$
方差产生的原因就在这：（我现在理解就是因为引入了这个估计）

1. **$R(z)$ 的波动极大：**
   - $R(z) = \ln p(x,z) - \ln q(z)$ 本质上是 ELBO 的一部分（类似于对数似然）。
   - 在复杂模型中，这个值可以在 $-\infty$ 到 $+\infty$ 之间剧烈震荡。也许这次采样的 $z$ 让 $R(z) = -1000$，下次采样的 $z'$ 让 $R(z') = -10$。
   - **这种巨大的数量级差异，直接乘在了梯度前面，导致梯度 $\hat{g}$ 的长度忽长忽短。**
2. **$\nabla \ln q$ 的方向随机：**
   - $\nabla_\lambda \ln q(z|\lambda)$ 叫做 **Score Function**。
   - 它的期望是 0（$\mathbb{E}[\nabla \ln q] = 0$）。这意味着它的方向是四面八方乱指的。
   - 当你用一个**剧烈波动的数值 $R(z)$** 去乘以一个**方向随机的向量**时，得到的结果 $\hat{g}$ 就会像疯了一样乱跳。







> Monte Carlo

在数学和统计学中，“用随机采样的平均值来估算一个积分（期望）” 的方法，它的学名就叫 蒙特卡洛积分 (Monte Carlo Integration)。

作为教授，我用三个步骤帮你把 BBVI 和 Monte Carlo 彻底锁死在一起。



### 1. 数学本质：期望 = 积分 = 蒙特卡洛



让我们回到 BBVI 中那个让我们头疼的梯度公式（比如 REINFORCE）：

$$\nabla \mathcal{L} = \mathbb{E}_{q(z)} \left[ \nabla \ln q(z) \cdot (R(z) - b) \right]$$

请注意那个大大的 **$\mathbb{E}$ (期望)**。在连续变量的世界里，期望的数学定义就是 **积分 (Integral)**：

$$\text{Target} = \int \underbrace{q(z)}_{\text{概率密度}} \cdot \underbrace{\left[ \nabla \ln q(z) \cdot (R(z) - b) \right]}_{\text{被积函数 } f(z)} \, dz$$

- **困境：** 这个积分太复杂了，甚至根本积不出来（解析解不存在）。
- **蒙特卡洛方法的介入：** 蒙特卡洛思想说：“积不出来没关系！只要你能从 $q(z)$ 里**抽样**，我们就能用**平均值**来代替**积分**。”

$$\int q(z) f(z) \, dz \approx \frac{1}{S} \sum_{s=1}^S f(z^{(s)}) \quad \text{where } z^{(s)} \sim q(z)$$

结论：

我们在 BBVI 里做的“采样 $z$，算梯度，取平均”这一套动作，本质上就是在做蒙特卡洛积分。所以这种方法被称为 Monte Carlo Gradient Estimation。

------



### 2. 为什么叫“黑盒”？(Why Black Box?)



这正是蒙特卡洛方法的精髓。

- 非蒙特卡洛（比如 SVI）：

  你需要知道 $p$ 和 $q$ 的具体解析形式（比如它们是共轭的），利用数学性质把积分号 $\int$ 通过代数运算消掉。你需要打开盒子看里面的结构。

- 蒙特卡洛（BBVI）：

  我不关心 $p$ 和 $q$ 这种积分积不积得出来，也不关心函数 $f(z)$ 长得有多扭曲。

  我只把它们当成一个黑盒子：

  1. 我扔一个随机数 $z$ 进去（Input）。
  2. 盒子吐出一个数值 $f(z)$（Output）。
  3. 我扔一万次，求个平均，完事。

这就是为什么它叫 **Black Box** —— **因为蒙特卡洛方法不需要知道函数的内部解析结构，只需要知道函数在采样点上的数值。**

------



### 3. 为什么“方差”这么重要？



既然 BBVI 的本质是蒙特卡洛积分，那么它就继承了蒙特卡洛方法的所有优缺点。

- **优点：** 普适性极强（万能）。
- **缺点：** 收敛速度取决于 $1/\sqrt{S}$（样本量的平方根）。这意味着要提高 10 倍精度，得采 100 倍的样。

而在蒙特卡洛文献中，**Control Variates (控制变量)** 是一个有着几十年历史的经典技术，专门用来解决蒙特卡洛积分方差过大的问题。

- 你刚才学的 $R(z) - b$，并不是机器学习发明的新招，而是统计学家用了半个世纪的 **Variance Reduction (方差缩减)** 技术在深度学习时代的“借尸还魂”。

------



### 教授的总结



你可以这样构建你的知识图谱：

1. **问题：** 我们要求一个由积分定义的梯度 $\nabla \mathcal{L} = \int \dots$。
2. **方法：** 积分太难，我们用 **蒙特卡洛积分**（采样取平均）来近似它。
3. **名字：** 所以这个算法叫 BBVI（基于蒙特卡洛的变分推断）。
4. **代价：** 蒙特卡洛方法天生自带 **采样噪声（方差）**。
5. **补丁：** 我们引入 **Control Variates**（比如 Baseline）来修补这个代价。





## 3 A Simple Example

为了解释variance在Monte Carlo估计方法的地位和重要性，我们举一个简单的例子，定义两个随机事件：掷一个头面为-1尾面为1的均质硬币；掷一个头面为-1000尾面为1000的均质硬币：
$$
f(x) = 
\begin{cases}
-1& \text{x=head} \\
1 & \text{x=tail}
\end{cases}
$$

$$
\hat f(x) = 
\begin{cases}
-1000& \text{x=head} \\
1000 & \text{x=tail}
\end{cases}
$$

能够简单地发现：
$$
\mathbb{E}\left[ f(x) \right] = \mathbb{E}\left[ \hat f(x) \right] = 0
$$
但是：
$$
\text{Var}\left(\mathbb{E}\left[ f(x) \right]\right)=1 \\
\text{Var}\left(\mathbb{E}\left[ \hat f(x) \right]\right) = 1000
$$
所以从方差的角度来说，第一个随机事件要更好。这给我们的提示是，对于具有相同期望的随机变量来说，我们要尽可能选择方差小的，或者换句话说，我们需要variance reduction的手段。

## 4 Rao-Blackwellization

我们来学习一下Rao-Blackwellization，又称Collapsing，是如何奏效的。

首先，对于一般的Monte-Carlo问题，我们需要计算一个对多变量的期望，他的一般形式是这样的：
$$
\mathbb{E}_{x,y}\left[ J(x,y) \right]
$$
定义：
$$
\hat J(x) =  \mathbb{E}_{y|x}[J(x,y)]=\mathbb{E}_y\left[ J(x,y)|x \right]
$$
那么有：
$$
\mathbb{E}_x[\hat J(x)] = \mathbb{E}_{x,y}[J(x,y)]
$$
说明我们可以应用Monte-Carlo方法于等式左边来计算等式右边的联合概率分布的多变量期望$\mathbb{E}_{x,y}[J(x,y)]$

> 这里$\hat J(x)$的定义用到了条件期望：
> $$
> \mathbb{E}_{y|x}[J(x,y)] = \int_y J(x,y)p(y|x)\mathrm{d}y
> $$

此外，可以证明有：
$$
\text{Var}(\hat J(x)) = \text{Var}(J(x,y)) - \mathbb{E}\big[\big(J(x,y)-\hat J(x)\big)^2\big]
$$
由于$\mathbb{E}\big[\big(J(x,y)-\hat J(x)\big)^2\big]$是一个平方项，恒大于等于0，因此：
$$
\text{Var}(\hat J(x)) \leq \text{Var}(J(x,y))
$$

> 具体的证明我们不关心，只要知道它是对的就行。

所以现在我们改为计算$\mathbb{E}_x[\hat J(x)]$就能获得不高于$\mathbb{E}_{x,y}[J(x,y)]$的方差。这里的原理在于，相比于直接对x和y求期望的做法，我们先对y进行积分，再对x求期望，相当于消除了一个维度的不确定性，因此消除了y维度的方差。

好了，现在来看看collapsing具体是怎么体现在算法中的。我们在之前的推导中已经知道了ELBO的梯度的generic计算方式，那么现在来看看具体对每一个变量$z_i$我们该如何计算，首先老规矩做MFA，有：
$$
\text{Ass. } q(z|\lambda) = \prod_{i=1}^N q(z_i | \lambda_i)
$$
同时：
$$
\text{Let } z_{(i)} = \{z_i\} \cup p\text{-markov blanket of } z_i
$$

> 注意这里的$\lambda_i$可以为向量

$z_{(i)}$表示一个集合，代表了 **“在更新 $z_i$ 时，我们需要关心的所有变量”**。它的组成部分有两个：

1. **$\{z_i\}$:** 变量自己。
2. **$p\text{-markov blanket of } z_i$:** 在真实模型 $p$（概率图）中，$z_i$ 的马尔可夫毯（父母、孩子、配偶）。

它告诉我们在计算 $\mathbb{E}[\ln p(x, z)]$ 时，虽然公式里写的是所有变量 $z$，但实际上只有集合 $z_{(i)}$ 里的变量对 $z_i$ 的更新有贡献。其他不在这个集合里的变量，全都是常数，可以直接忽略。

或者我们也可以将$z_{(i)}$理解成所有$\ln p(x,z)$包含$z_i$的项的变量。

> 我们想一想之前在CAVI和SVI中的更新方法，就是在获取对数joint中的包含了当前参数的项

因此在这种思路下，我们定义：
$$
\ln p_i(x,z) = \ln p_i(x,z_{(i)})
$$
就是我们刚才说的这些项，而：
$$
\ln p_{-i}(x,z)
$$
表示$\ln p(x,z)$中所有不包含$z_i$的项。

类似的，我们定义：
$$
q_{(i)}(z_{(i)}) = \prod_{z_j \in z_{(i)}}q({z_j | \lambda_j})
$$
OK，准备工作做完了，结合之前的ELBO梯度，现在我们来仔细看看ELBO对一个具体参数$\lambda_i$的梯度，我们给出一个proposition，等下证明它：
$$
\text{Prop.} \quad \nabla_{\lambda_i}\mathscr{L} = \mathbb{E}_{q_{(i)}}(z_{(i)})\Bigg[ \nabla_{\lambda_i}\ln q(z_i|\lambda_i)\Big(\ln p_i(x,z_{(i)})-\ln q(z_i|\lambda_i) \Big) \Bigg]
$$
事实上，我们会发现这个公式把$z_{(i)}$以外的参数都干掉了，这正是我们collapsing的来源。

如果我们对这个期望应用Monte-Carlo估计，有：
$$
\hat\nabla_{\lambda_i}\mathscr{L} = \frac{1}{S}\sum_{s=1}^S\Bigg[ \nabla_{\lambda_i}\ln q(z_i^s|\lambda_i)\Big(\ln p_i(x,z^s_{(i)})-\ln q(z^s_i|\lambda_i) \Big) \Bigg]
$$
其中$z^s_{(i)} \sim q_{(i)}(z_{(i)})$（当然$z_i$也包含在$z^s_{(i)}$中了）

这里再对$\nabla_{\lambda_i}\mathscr{L}$作一些说明，$\lambda_i$是向量，因此$\nabla_{\lambda_i}$实际上就是偏导数向量，$i$表示第$i$个参数$z_i$，每一个参数都有一个自己独立的$\nabla_{\lambda_i}\mathscr{L}$，它们之间互不共享。

定义：
$$
\nabla_{\lambda_i}\mathscr{L} \text{  is a vector \quad s.t.}\sum_{i=1}^N\nabla_{\lambda_i}\mathscr{L} = \nabla_{\lambda_i}\mathscr{L}
$$
这里实际上的操作是嵌入（Embedding）或者分块向量（Block Vector）运算，比如一个分量是$[a,b]^T$，另一个是$[c,d]^T$，那么给他们加起来就是$[a,b,c,d]^T$，在进行向量加和的运算时，我们实际进行的是$[a,b,0,0]^T+[0,0,c,d]^T$。

好了，现在开始证明这个Proposition是正确的：
$$
\begin{align}
\nabla_{\lambda_i}\mathscr{L}

&= \mathbb{E}_{q}(z)\Bigg[ \nabla_{\lambda_i}\ln q(z|\lambda)\Big(\ln p(x,z)-\ln q(z|\lambda) \Big) \Bigg]\\

&= \mathbb{E}_{q}(z)\Bigg[ \bigg(\nabla_{\lambda_i} \Big(\ln q_i(z_i|\lambda_i) + \sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j}) \Big)\bigg) \bigg(\ln p_i(x,z_{(i)})+\ln p_{-i}(x,z_{(-i)})-\ln q_i(z_i|\lambda_i)-\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})\bigg)\Bigg]\\

&= \mathbb{E}_{q}(z)\Bigg[ \bigg(\nabla_{\lambda_i} \Big(\ln q_i(z_i|\lambda_i) + {\color{red}\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})} \Big)\bigg) \bigg(\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)+ \ln p_{-i}(x,z_{(-i)})-\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})\bigg)\Bigg]\\

&= \mathbb{E}_{q_i}(z_i)\mathbb{E}_{q_{-i}}(z_{-i})\Bigg[ \nabla_{\lambda_i} \ln q_i(z_i|\lambda_i) \bigg(\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)+ \ln p_{-i}(x,z_{(-i)})-\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})\bigg)\Bigg]\\

&= \mathbb{E}_{q_i}(z_i)\Bigg[ \nabla_{\lambda_i} \ln q_i(z_i|\lambda_i)   \mathbb{E}_{q_{-i}}(z_{-i})\bigg[\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)+ \ln p_{-i}(x,z_{(-i)})-\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})\bigg]\Bigg]\\

&= \mathbb{E}_{q_i}(z_i)\Bigg[ \nabla_{\lambda_i} \ln q_i(z_i|\lambda_i)   \bigg(\mathbb{E}_{q_{-i}}(z_{-i})\bigg[\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)\bigg] + \mathbb{E}_{q_{-i}}(z_{-i})\bigg[\ln p_{-i}(x,z_{(-i)})-\sum_{j\neq i}\ln q_{j}(z_{j}|\lambda_{j})\bigg] \bigg)\Bigg]\\

&= \mathbb{E}_{q_i}(z_i)\Bigg[ {\color{blue}\nabla_{\lambda_i} \ln q_i(z_i|\lambda_i) } \bigg(\mathbb{E}_{q_{-i}}(z_{-i})\bigg[\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)\bigg] + {\color{blue}\text{const}} \bigg)\Bigg]\\

&= \mathbb{E}_{q_i}(z_i)\Bigg[ \nabla_{\lambda_i} \ln q_i(z_i|\lambda_i)   \mathbb{E}_{q_{-i}}(z_{-i})\bigg[\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)\bigg] \Bigg]\\

&= \mathbb{E}_{q_{(i)}}(z_{(i)})\Bigg[ \nabla_{\lambda_i} \ln q_i(z_i|\lambda_i)   \bigg(\ln p_i(x,z_{(i)}) -\ln q_i(z_i|\lambda_i)\bigg) \Bigg]\\



\end{align}
$$

> 注：$q_i \neq q_{(i)}$，$q_i = q_i(z_i|\lambda_i)$表示的是仅仅对$z_i$的q分布

> 第一步说明我们之前推导generic的结果，把$\nabla_\lambda$替换为$\nabla_{\lambda_i}$，结论依然是成立的。第二步则是把三个对数项拆成和zi有关的和和zi无关的。
>
> $\text{const} \times \text{score function}=0$ 
>
> 最后再把对$q_{-i}$的期望塞回到式首的期望里，但是此时我们已经成功的摆脱了一部分参数，因此这里的期望可以是对$q_{(i)}(z_{(i)})$的期望。

### 5 Control Variates

Control Variate表示有相同的期望的一类函数。（family of functions such that have the same expectation.）

> 实际上看到这里就知道我们为什么要引入这个概念了，为了降低函数的方差，如果我们能找到一个函数，使得这个新函数的期望与原函数一致的同时，方差最小，那么通过直接计算这个新函数的期望（Monte-Carlo估计），我们就能够在实际上减小运算结果的方差。

定义：
$$
f(z) \in F , \text{ if } \mathbb{E}[f(z)]= \mu
$$
这里的$F$表示函数族，$\mu$表示一个函数的期望，是一个常数。

因此：
$$
\forall f,\hat f \in F, \mathbb{E}_{q(z)}[f(z)] = \mathbb{E}_{q(z)}[\hat f(z)]
$$
那么现在的问题是，如何在给定$f$的情况下找到满足control variate条件的$\hat f$。

Construction：

定义$h(z)$为$z$的函数，那么如果$\hat f$满足control variate的条件，则有
$$
\hat f(z) = f(z) - a(h(z) - \mathbb{E}_{q(z)}[h(z)])
$$
其中$a$为一个常数。

我们记：
$$
\mathbb{E}[\hat f(z)] = \mathbb{E}[f(z)] = \mu
$$
如此我们就得到了$\hat f(z)$。

那么现在的问题是如何使：
$$
\forall g(z) \in F, \text{Var}(\hat f(z)) = \min\text{Var}(g(z))
$$
注意到：
$$
\begin{align}
\text{Var}[\hat f(z)] 
&= \mathbb{E}[(\hat f(z) - \mu)^2]\\
&= \mathbb{E}[\hat f^2(z) - 2\hat f(z)\mu + \mu^2]\\
&= \mathbb{E}[\hat f^2(z)] - 2\mu\mathbb{E}[\hat f(z)] + \mu^2\\
&= \mathbb{E}[\hat f^2(z)] - 2\mu^2 + \mu^2\\
&= \mathbb{E}[\hat f^2(z)] - \mu^2\\
\end{align}
$$
代入$\hat f(z) = f(z) - a(h(z) - \mathbb{E}_{q(z)}[h(z)])$，得：
$$
\begin{align}
\text{Var}[\hat f(z)] 
&= \mathbb{E}\Bigg[ \Big( f(z) - a(h(z) - \mathbb{E}_{q(z)}[h(z)]) \Big)^2 \Bigg] - \mu^2 \\
&= \mathbb{E}\Bigg[ f^2(z) - 2f(z)a\Big(h(z) - \mathbb{E}_{q(z)}[h(z)]\Big) + a^2\Big(h(z) - \mathbb{E}_{q(z)}[h(z)]\Big)^2 \Bigg] - \mu^2 \\
&= \mathbb{E}\Bigg[ f^2(z) - 2f(z)a\Big(h(z) - \mathbb{E}_{q(z)}[h(z)]\Big) + a^2\text{Var(h(z))} \Bigg] - \mu^2 \\
&= \mathbb{E}[f^2(z)] - 2a\mathbb{E}\Big[ f(z)h(z) - f(z)\mathbb{E}_{q(z)}[h(z)] \Big] + a^2\text{Var(h(z))} - \mu^2\\
&= \mathbb{E}[f^2(z)] - \mu^2 - 2a\mathbb{E}\Big[ f(z)h(z) - f(z)\mathbb{E}_{q(z)}[h(z)] \Big] + a^2\text{Var(h(z))}\\
&= \text{Var}(f(z)) + a^2\text{Var(h(z))} -2a\Bigg( \mathbb{E}_{q(z)}[f(z)h(z)] - \mathbb{E}_{q(z)}[f(z)]\mathbb{E}_{q(z)}[h(z)] \Bigg)\\
&= \text{Var}(f(z)) + a^2\text{Var(h(z))} -2a\text{Cov}[f(z),h(z)]\\
\end{align}
$$

> 方差的第二种表示形式：
> $$
> \begin{align}
> \text{Var}(\cdot) 
> &= \mathbb{E}[(\cdot)^2] - \mathbb{E}^2[(\cdot)]\\
> &= \mathbb{E}[(\cdot)^2] - \mu^2
> \end{align}
> $$

求$\min \text{Var}[\hat f(z)]$：
$$
\frac{\mathrm{d}\text{Var}[\hat f(z)]}{\mathrm{d}a} = 2a\text{Var}[h(z)] -  2\text{Cov}[f(z),h(z)]
$$
令$\frac{\mathrm{d}\text{Var}[\hat f(z)]}{\mathrm{d}a} = 0$，得：
$$
\begin{align}
& 2a\text{Var}[h(z)] -  2\text{Cov}[f(z),h(z)] = 0\\
\Rightarrow & a = \frac{\text{Cov}[f(z),h(z)]}{\text{Var}[h(z)]}
\end{align}
$$
在构造了a的表达后，SVI论文中的做法是使用Monte-Carlo分别对协方差和方差进行估计。

总的来说，对：
$$
\text{Var}[\hat f(z)] = \text{Var}(f(z)) + a^2\text{Var(h(z))} -2a\text{Cov}[f(z),h(z)]
$$
为了得到$\min \text{Var}[\hat f(z)]$，需要使得$\text{Var}(f(z))$尽量大而使得$\text{Cov}[f(z),h(z)]$尽量小。

回到ELBO的梯度上来：
$$
\nabla_\lambda\mathscr{L} = (\nabla_\lambda \log q(z|\lambda))R(z)
$$
最终我们是要计算它的期望，因此自然地，我们定义它为$f(z)$，选则score functoin为$h(z)$：
$$
h_i(z) = \nabla_{\lambda_i}\log q_i(z|\lambda_i)
$$
那么由于score function的期望为0，有：
$$
\begin{align}
\hat f(z) 
&= f(z) - a(h(z) - \mathbb{E}_{q(z)}[h(z)])\\
&= f(z) - a(h(z) - 0)\\
&= (\nabla_\lambda \log q(z|\lambda))R(z) - a\nabla_{\lambda}\log q(z|\lambda)\\
&= \nabla_\lambda \log q(z|\lambda)\Big(R(z)-a\Big)
\end{align}
$$
也就是说，对于ELBO梯度的期望，对reward function减去一项不影响整个期望的值，换句话说最终计算的还是ELBO梯度的无偏估计。

完整形式如下：
$$
\nabla_{\lambda_i}\mathscr{L} = \frac{1}{S}\sum_{s=1}^S \Bigg[ \nabla_i \log q_i(z^s|\lambda_i)\Big( \log p_i(x,z^s) - \log q(z^s|\lambda_i)- \hat a_i \Big) \Bigg]
$$
其中$\hat a_i$是通过Monte-Carlo采样估计得到的。（具体可参考SVI论文中的具体实现。）

## From SVI to BBVI（要不要给每个module都来个这个来保证逻辑的连贯）

在SVI中，我们假设了分布的EF形式，这使得我们能够计算ELBO的解析解，但是当$p(x,z)$的形式未知时，SVI就无能为力了，为了解决这个问题，BBVI应运而生，它能够处理分布形式未知的情况。

最原始的ELBO的形式是这样的：
$$
\mathcal{L}(\lambda) = \mathbb{E}_{q_\lambda(z)} [\log p(x, z) - \log q_\lambda(z)] 
$$
首先需要明确一个根本的地方，**我们不希望被计算梯度的式子中含有期望**，因为一旦含有期望项，梯度会中断导致无法计算。

而在SVI中，之所以我们可以计算它的梯度是因为，我们假设了分布属于Exponential Family，并且经过推导，证明了ELBO期望中的第一项的期望$\mathbb{E}_{q_\lambda(z)}[\log p(x,z)]$，是一个确定的函数。那么对于ELBO期望中的第二项$\mathbb{E}_{q_\lambda(z)}[\log q_{\lambda}(z)]$，它的期望是一个确定的函数吗？事实上，由于$q_{\lambda}(z)$本身作为一个用于估计真实的后验分布的分布，其形式本身就是人为指定的，通常来说，我们会假设$q_{\lambda}(z)$也属于EF，因此$\mathbb{E}_{q_\lambda(z)}[\log q_{\lambda}(z)]$和$\mathbb{E}_{q_\lambda(z)}[\log p(x,z)]$类似，再经过类似的推导后，也是一个确定的函数。至此我们的问题就全部解决了，即ELBO是一个完全解析的函数，外面的期望完全对梯度计算不产生负面影响，因此我们放心大胆地计算ELBO的梯度/自然梯度。

但是情况到了BBVI中就完全不一样了，由于在BBVI中，$p(x,z)$的分布形式虽然已知，但是不一定满足共轭性，因此对这一项的期望的计算得不到一个解析解，由于期望的存在，我们也因此无法计算梯度，事情出现了麻烦。

> 在 BBVI 中，所谓的“黑盒”，并不是说我们连 $p(x, z)$​ 是什么都不知道（如果连模型定义都没有，那根本无法做数学推断）。它的确切含义是，我们作为建模者，通过代码明确定义了 $p(x, z)$ 的具体计算过程（概率分布形式），但这个形式非常复杂、随意，它不需要满足共轭性，甚至不需要是可导的（针对 Score Function 方法），它只需要是“可计算的”（Evaluable）。

那么BBVI的解决方案是什么？它首先将ELBO的梯度转化成了这样的形式：
$$
\begin{align}
\nabla_\lambda \mathcal{L} 

&= \nabla_\lambda \mathbb{E}_{q_\lambda(z)} [\log p(x, z) - \log q_\lambda(z)]\\

&= \mathbb{E}_{q_\lambda(z)} \left[ \nabla_\lambda \log q_\lambda(z) \cdot (\log p(x, z) - \log q_\lambda(z)) \right]\\

\end{align}
$$
这就是经典的score function 乘 Reward function，在这个式子中，我们惊讶的发现，期望被拿到了梯度的外面，这意味着，梯度的计算现在是可以完成的了，因此虽然我们无法直接计算得到真实的ELBO的梯度，但是我们可以通过一定的采样方法（实际上采用的就是Monte-Carlo方法）去得到ELBO梯度的无偏估计：
$$
\nabla_\lambda \mathcal{L} \approx \frac{1}{S} \sum_{s=1}^S \underbrace{\nabla_\lambda \log q_\lambda(z_s)}_{\text{方向}} \cdot \underbrace{(\log p(x, z_s) - \log q_\lambda(z_s))}_{\text{权重 (Reward)}}
$$


这就是BBVI对SVI做出的最主要的改进。

需要注意的是，这里有一个经常容易被混淆的概念，在SVI中，我们采样数据点来估计参数lambda，而在BBVI中，我们既需要这种方法估计参数lambda，又得再估计ELBO的梯度（ELBO的梯度是参与参数lambda更新计算的一部分）

我们说方差实际上就存在于这里的估计中了，估计的好坏影响了方差的大小，而在BBVI中，由于存在两次估计，容易导致BBVI的方差很大，这也是为什么BBVI要引入variance reduction的方法。

降低方差这里给出了两种方法，第一个是collapsing，第二个是control variate，具体的做法参考前面的描述，这里给出基本理解。

collapsing的做法是，把对$z_i$的ELBO的梯度中的所有和$z_i$无关的项丢弃，减少$z$在采样时的带来的除了$z_i$以外的值的影响。

control variate的做法是，我们计算的期望里的东西A可以替换成另一个东西B，满足这个B的期望和A的期望一样，并且它的方差是所有和A有着相同期望的函数中最小的，那我们现在不计算A的期望了，计算B的期望，这两个是等价的，但是我们减小了方差。