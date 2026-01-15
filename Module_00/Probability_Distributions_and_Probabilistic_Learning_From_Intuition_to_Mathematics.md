# Probability, Distributions and Probabilistic Learning: From Intuition to Mathematics

## 1 Important Concepts in Probability

### 1.1 Random Variables（r.v.s.）

随机变量既不随机，也不变量，它是现实事件的结果到实数的映射，具体来说，随机变量将样本空间$\Omega$中的所有样本结果都一一映射到实数域。

### 1.2 Probability Distribution

在讨论概率分布之前，我们先来回答一个问题，什么是概率？最常见，也是最容易想到的答案是，事件发生的频率。实际上，这就是频率学派对于概率的解释，即概率是事件在大量重复试验中发生的极限频率，定义如下：
$$
P(E) \approx \lim_{N\rightarrow \infty}\frac{N_E}{N}
$$
频率学派认为，一个事件 $E$ 的概率 $P(E)$，可以通过重复进行 $N$ 次实验，并计算事件 $E$ 发生的次数 $N_E$ 来近似。我们暂时接受这种观点，那么现在我们对每一个随机变量的取值，都能将它映射到对应的概率值。那么这种映射关系，就被称为概率分布，对于离散随机变量，我们有PMF，对于连续随机变量，我们有PDF。

> 贝叶斯学派是另一种对概率的解释方法，这种观点认为，概率是一个对事件发生的信念或不确定度的量化，是基于先验知识和当前证据进行更新的主观度量，这种观点让我们能够在无法重复的试验上定义概率，其最核心的观念是认为概率不是一个固定的量。我们会在后面继续谈到。

这里值得注意的是，在频率学派对概率的解释之下，虽然概率分布是定义在随机变量上的函数，但是这种映射关系是固定的，即概率分布是事件的固有属性，它的存在是和事件存在本身决定的，是我们在进行试验开始之前就已经确定下来的（不论我们是否知道）。

### 1.3 Statistics（不是特别相关）

统计量将服从一定概率分布的一组样本数据映射到实数域上，他是一种对于获得的这组样本数据的泛化表达。比如一组数据的均值、方差、标准差等等这些都是统计量。

统计量可以视作是对样本空间中的样本映射到实数域的对象的再一次的映射，因此它也是一个随机变量。

让我们回顾随机变量 $X$ 的定义：
$$
X: \Omega \to \mathbb{R}
$$
$X$ 是一个将样本空间 $\Omega$ 中的结果 $\omega$ 映射到实数集的函数。由于 $\omega$ 是随机的，所以 $X$ 的值是随机的。

现在，我们定义一个新的变量 $Y$，它是 $X$ 的一个函数：
$$
Y = g(X)
$$
如果 $X$ 是一个随机变量，那么 $Y = g(X)$ 仍然满足随机变量的定义：它将样本空间 $\Omega$ 中的结果 $\omega$ 映射为一个实数。
$$
Y: \Omega \to \mathbb{R}
$$
具体映射过程是：
$$
\omega \xrightarrow{X} x \xrightarrow{g} y
$$
因此，$Y$ 本质上仍然是一个从 $\Omega$ 到 $\mathbb{R}$ 的映射，符合随机变量的定义。（因此实际上统计量也可以有自己的概率分布）



> 这里需要和概率分布的含义做出区分，二者虽然都是定义在随机变量上的函数，但两者的性质完全不同。

### 1.4 Parametric Family

参数族是一组类型相似的概率分布，它们之间的区别由一个或一组固定的参数（Parameters）决定。

一个参数化的概率分布可以被定义为$p_{\theta}(x)$或$f_\theta(x)$。

> 在实际场景中，使用参数化的概率分布意味着对实际概率分布做出了一种假设或估计。这种对于真实概率分布的估计很大程度上影响了最终应用结果的好坏

### 1.5 Common Distributions

常见的概率分布大多数是在实际的应用背景中被研究的，因此它们往往能和生活中的实际事件有所对应。

概率分布中的参数$\theta$可以被一组数据的统计量大概地表达，即可以通过统计样本进行估计。比如我们使用 **样本均值 $\bar{X}$** 来估计 **总体均值 $\mu$**；使用 **样本方差 $S^2$** 来估计 **总体方差 $\sigma^2$**，我们使用数据的统计量对真实值进行估计，从而得到概率分布。

也就是说，一旦我们确定了某组数据符合某个统计模型表示的概率分布，就可以通过直接计算这组数据的统计量来得到这个概率分布的估计$\hat f_{\theta}(x)$，而对于没有明确的常见的概率分布能够直接表示的数据，就需要通过一些方法（MLE、MAP、Bayesian Method）来获取概率分布模型的结构及参数。

#### 1.5.1 Uniform Distribution

$$
X \sim U(a,b)
$$

**discrete or continuous**

均匀分布描述了进行一次等概率事件的试验结果

#### 1.5.2 Bernoulli Distribution

$$
X \sim \text{Bernoulli}(p)
$$

**discrete**，随机变量的取值只有0和1
$$
\begin{align}
f_p(x) &= \begin{cases}
p & \text{if } x = 1 \\
1-p & \text{if } x = 0
\end{cases} \\
&=p^x(1-p)^{1-x}, x\in \{0,1\}
\end{align}
$$
随机变量$X$在这里常对应于**成功事件**（即事件1或事件0）的发生。Bernoulli分布描述的是一次二元随机变量的试验结果。

> 所有一次性的yes-no的问题都可以被建模成Bernoulli分布，比如投掷一枚硬币，正面朝上和反面朝上

#### 1.5.3 Binomial Distribution

$$
X \sim \text{Binomial}(n,p)
$$

**discrete**，
$$
f_{n,p}(x) = \binom{n}{x} p^x (1-p)^{n-x}
$$
随机变量$X$在这里常对应于**成功事件**的发生次数。二项分布描述的则是进行$n$次二元随机变量的试验结果，这$n$次试验是相互独立的。

> 投掷n次硬币，正面朝上和反面朝上

#### 1.5.4 Poisson Distribution

$$
X \sim \text{Poisson}(\lambda)
$$

**discrete**,
$$
f_{\lambda}(x) = \frac{\lambda^ke^{-\lambda}}{k!}
$$

#### 1.5.5 Gaussian/Normal Distribution

$$
X \sim \mathcal{N}(\mu, \sigma^2)
$$

**continuous**,
$$
f_{\mu, \sigma}(x) = \frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{1}{2}(\frac{x-\mu}{\sigma})^2}
$$

#### 1.5.6 Categorical Distribution

$$
X \sim \text{Cat}(\mathbf{p}), \mathbf{p} = (p_1, p_2, \dots, p_K)
$$

**discrete**，随机变量的取值在Bernoulli分布的基础上进行了扩充，不只有0和1，因此Cat分布也是Bernoulli分布在样本空间上的推广。
$$
f_p(x_i) = \prod_{i=1}^K p_i^{x_i}\\
\sum_{i=1}^{K} p_i = 1 \\

x_i \in \{0, 1\}, \sum_{k=i}^{K} x_i = 1
$$
这里需要注意的是，随机变量的取值采用one-hot编码方式，即$x_i$在发生的时候为1，不发生的时候为0，我们习惯上用向量表示，举个例子，当$K=6$且$x_4=1$时，$x=[0,0,0,1,0,0]$。因此，$p_i$对应的是$x_i$的发生概率。

另一种表示方式是使用indicator function：
$$
f_p(x) = \sum_{i=1}^{K} p_i \cdot \mathbb{I}\{x = i\}, \\

\mathbb{I}\{X = i\} = \begin{cases} 1 & \text{if } X \text{ takes the value } i \\ 0 & \text{if } X \text{ does not take the value } i \end{cases}
$$

或：
$$
f_p(x) = \prod_{i=1}^K p_i^{\mathbb{I}\{x=i\}},\\
\mathbb{I}\{X = i\} = \begin{cases} 1 & \text{if } X \text{ takes the value } i \\ 0 & \text{if } X \text{ does not take the value } i \end{cases}
$$
这两种表达方式是完全等价的。

#### 1.5.7 Multinomial Distribution

$$
X \sim \text{Multinomial}(n,\mathbf{p}), \mathbf{p} = (p_1,p_2, \dots, p_K)
$$

**discrete**，多项分布既可以看作是二项分布在样本空间上的扩充，也可以看作是Categorical分布在试验次数上的扩充。
$$
f_{n,\mathbf{p}}(\mathbf{x}) = \frac{n!}{\prod_{i=1}^Kx_i!}\prod^K_{i=1}p_i^{x_i}
$$
随即变量$\mathbf{x}$中的每一个元素$x_i$表示第$i$类在总数为$n$的试验中出现的次数，因此有：

+ 非负性：$p_i \geq 0$
+ 随机变量$\mathbf{x}$分量和为$n$：$\sum^K_{i=1}x_i = n$
+ 参数变量$\mathbf{p}$分量和为$1$：$\sum_{i=1}^kp_i = 1$

#### 1.5.8 Multivariate Gaussian/Normal Distribution

略

#### 1.5.9 Beta Distribution

$$
X \sim \text{Beta}(\alpha, \beta)
$$

**continuous**，Beta分布是一个比较特殊的分布，它定义在$[0,1]$上，因此刚好可以被表示为对概率（比例、百分比）本身的不确定的建模。从这个角度来说，我们可以将Beta分布中的随机变量$X$理解为一个概率值，对应在图像上即表示对这个$X$的真实性的确定程度。整个概率分布表示我们对于真实概率$p$的信念强度。（真实概率$p$从0-1的不确定性情况）
$$
\begin{align}
f_{\alpha,\beta}(x) &= \frac{1}{B(\alpha, \beta)}x^{\alpha-1}(1-x)^{\beta-1} \\
&= \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)}x^{\alpha-1}(1-x)^{\beta-1}, \\

\frac{1}{B(\alpha, \beta)} = &\frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)} = \int^1_0 u^{\alpha-1}(1-u)^{\beta-1}du

\end{align}
$$
beta分布只能够描述样本空间为2的概率的不确定性（成功与失败；0与1，对应着抛硬币），其中$\alpha$与$\beta$可以分别看成对成功或失败的次数的虚拟量化，或者我们也可以将它们理解成一种强度，$\alpha+\beta$的值越大，表示我们对于发生概率越确定，分布越窄。$\Gamma(z)$表示Gamma Function，$B(\alpha, \beta)$表示Beta Function，是一个归一化常数。Beta分布的均值为$\frac{\alpha}{\alpha+\beta}$。

| **α vs β**              | **形状**                              | **物理意义**                                             |
| ----------------------- | ------------------------------------- | -------------------------------------------------------- |
| $\alpha = 1, \beta = 1$ | **均匀分布 (Uniform)**                | 对 $p$ 没有任何先验信息，所有概率 $p$ 发生的可能性相等。 |
| $\alpha = \beta > 1$    | **对称的钟形曲线**                    | 相信 $p$ 接近 $0.5$，且有一定信心。                      |
| $\alpha < \beta$        | **右偏 (Skewed Right)**（尾巴在右边） | 相信 $p$ 很小（接近 0）。                                |
| $\alpha > \beta$        | **左偏 (Skewed Left)**（尾巴在左边）  | 相信 $p$ 很大（接近 1）。                                |
| $\alpha < 1, \beta < 1$ | **U 形**                              | 相信 $p$ 趋向于**极端值**（0 或 1），对中间值不信任。    |

> 这里我们注意一下，我们在引入均匀分布和Beta分布时，提供了不同的物理意义分析，前者的x轴表示样本，后者的x轴表示发生概率，但是实际上物理意义并不改变其数学本质，因此只要二者的数学形式相同，那就可以被视作两个完全相同、等价的分布。因此我们可以说，当$\alpha=\beta=1$时，beta分布就是均匀分布，此时如果将原先对均匀分布的x轴的理解替换为发生概率，那我们就可以说，所有发生概率的可能性相等。

> 此外，我们会注意到，$\alpha=\beta=1$被视作没有先验知识，但是直观上$0$而不是$1$更适合代表“无”的概念。选择$1$的原因在于，对Beta分布，指数$\alpha-1$和$\beta-1$的存在使得分子的形式和分母的被积分项保持一致，这是为了数学上的整洁。

#### 1.5.10 Dirichlet Distribution

$$
X \sim \text{Dir}(\boldsymbol{\alpha}), \boldsymbol\alpha = (\alpha_1, \alpha_2, \dots, \alpha_K)
$$

**multivariate、continuous**，Dirichlet分布是Beta分布在样本空间上的推广，在beta分布中我们只有一个概率（成功概率）用来描述样本空间数为2的概率的不确定性，但是在Dirichlet分布中，对应于样本空间（大于2）中的每一个可能样本，我们都有一个对应的发生概率，这些样本互为互斥事件，共同构成了一个完整的概率空间（想象一下掷骰子）。
$$
f_{\boldsymbol{\alpha},K}(\mathbf{x}) = \frac{\Gamma(\sum^K_{i=1}\alpha_i)}{\prod^K_{i=1}\Gamma(\alpha_i)}\prod^K_{i=1}x_i^{\alpha_i-1}
$$
Dirichlet分布的随机变量是一个$K$维向量$\mathbf{x} = (x_1,\dots, x_K)$，满足：

+ 非负性：$x_i \geq 0$
+ 随机变量分量和为$1$：$\sum^K_{i=1}x_i = 1$

$x_i$在物理意义上可以**表示在样本空间下，共$K$个互斥事件的完整的概率向量**（这K个事件组成了样本空间中的完备事件集），对比于Beta分布中的随机变量$x$表示的是一个事件的概率。

参数向量$\boldsymbol{\alpha} = (\alpha_1, \dots, \alpha_K)$，同Beta分布类似，参数向量中每一个参数表示其对应样本的发生概率的强度（虚拟量化计数），$\sum_{i=1}^K \alpha_i$越大，表示不确定度越低，模型对发生概率的信念就越强。

#### 1.5.11 Gamma Distribution

略

### 1.6 Joint Probability Distribution

$$
P(A,B)
$$

### 1.7 Conditional Probability

$$
P(A|B) = \frac{P(A,B)}{P(B)}
$$

表示在B发生的前提下，A发生的概率，这里B事件已知相当于在大的概率空间中创造了一个小的概率空间（$P(B)$发生），此后所有的事情在这个小的概率空间中进行描述，举个简单的例子。对于：
$$
P(A,B|C) = \frac{P(A,B,C)}{P(C)}
$$
我们将他解释为，在事件C发生的基础之上，A，B同时发生的概率，而**不会解释为**在事件C发生的基础之上，B发生，同时A发生的概率。

### 1.8 Law of total probability

$$
P(A) = \sum_{i=1}^{N}P(A|B_i)P(B_i)
$$

也就是说，在我们得到了一组互斥且完备的事件集及一组与之关联的条件概率后，我们可以求取事件单独的概率分布。

### 1.9 Bayes‘ Theorem

$$
P(A|B) = \frac{P(B|A)P(A)}{P(B)}
$$

### 1.10 Product Rule

$$
P(A, B) = P(A|B)P(B)
$$

### 1.11 Sum Rule (Marginalization) and Marginal Probability

$$
P(A) = \sum_B P(A,B) \\

P(A) = \int_B P(A,B)
$$

对一组联合概率分布，可以以这种方式提取其中一个随机变量的概率分布，这里我们也称最后得到的$P(A)$是边缘概率，这个过程是对A的marginalize。

边缘概率可以视作是联合概率分布对某个随机变量边缘化（在本例中是A）之后的概率分布，它在形式上是单个变量的独立概率，但是是通过**联合概率分布**计算得到的。

举个例子

|      | X=0  | X=1  |
| ---- | ---- | ---- |
| Y=0  | 0.05 | 0.35 |
| Y=1  | 0.30 | 0.30 |

表中的每个元素表示的是$P(X=x, Y=y)$的概率

边缘概率之所以能够被上述公式表达是因为，我们认为随机变量下的所有可能事件构成了一组随机事件组。举个例子，对于随机变量A，所有可能事件集合为$\{A_i|i \in 1,\dots,N \}$，则
$$
P(A_1) + \dots + P(A_i) + \dots + P(A_N) = 1
$$



## 2 Estimate Parameters

重点的来了，上述的概念都是为了引出我们最终的要介绍的参数估计方法，重点介绍MLE、MAP和Bayesian Inference。

在介绍这三种参数估计方法前，我们分析一下为什么我们需要这些方法，即为什么我们需要估计参数？

答案非常简单，因为我们需要知道一个随机变量的概率分布，那为什么我们需要知道它？

因为我们现在有一些数据样本，想要从这些数据样本中了解整体（这句话有点抽象，从哲学上来说，我们对任何事物的认识都存在或多或少的缺陷，而不可能是完备的，我们认识事物的方式论是通过了解很多具体事物的发生建立的，我们的大脑会经过一定的处理，从这些具体事物的发生中找到一定的模式和规律，从而对下一次事物的发生做出一定的预测和判断），这就是最本质的目的。而如果我们应用统计推断方法，就需要假设样本是从一个真实存在的概率分布中采样得到的。通常来说，我们不直接从无到有估计一个概率分布，而是预先假设真实的概率分布有一个大概的形状，这个“大概的形状”就是我们的统计模型，由于对不同的问题，不同的统计模型设定是人为参与完成的，因此也可以说，我们使用统计模型来表达我们对真实概率分布的经验知识。因此，我们的任务由原先的“估计一个真实的概率分布”变成了“估计预设的统计模型的参数”。而参数估计方法顾名思义，正是估计模型参数的方法。有了这些参数，我们就能够对新的数据做出预测和分析。

### 2.1 Maximum Likelihood Estimation (MLE)

最大似然估计是频率学派对于参数估计的基本方法，这种方法的基本思想是，选择能够使得当前观测数据$D$的发生概率最大化的参数$\hat\theta$

#### 2.1.1 Likelihood Function

似然函数$L(\theta)$或$L(\theta;D)$定义如下：
$$
L(\theta) = P(D|\theta)
$$
其物理意义为，从一个以$\theta$为参数的概率分布中采样得到数据样本$D$的概率，**这里需要注意的是，似然函数的获取是通过从数据中获取与样本x有关的信息，并以此把统计模型表示的概率分布中的与x相关的统计学数值表示为一个确定的常数，从而获得只有一个“自变量”$\theta$的函数**。从公式中不难看出，MLE只在乎数据，是一个纯粹的数据驱动的估计方法。

在形式上，似然函数$L(\theta)$是$\theta$的函数，而$P(D|\theta)$看起来则像是$D$的函数，但实际上，当其表示似然函数的时候，真正的“自变量”仍是$\theta$。

> 对于一个统计模型表示的概率分布，我们一共有两种“自变量”，一种是和数据本身相关的$x$，他表示样本中的信息，一种是模型的参数$\theta$，是需要估计的对象。当我们有参数$\theta$，给定数据$x$，我们能够推出分布$p(x)$，在这个时候，变量只有$x$，而当我们有数据$x$想估计参数$\theta$的时候，$\theta$则成为了变量，此时$x$则通过提取数据集的信息得到，具体如何提取，提取谁，是由统计模型的类型决定的。（我们可以这样理解，但是$\theta$本质上还是参数，不是自变量）

#### 2.1.2 MLE Calculation 

$$
\hat\theta_{\text{MLE}} = \arg \max_{\theta}L(\theta) = \arg \max_{\theta}P(D|\theta)
$$

在实际操作中，为了简化计算，我们经常计算似然函数的对数：$\log L(\theta)$，这也被称为对数似然函数：
$$
\ell(\theta) = \log L(\theta) = \log P(D \mid \theta)
$$
它的好处显而易见，能将连乘变成连加，由于我们取对数不改变单调性，且我们需要的不是实际的最大值，而是能取得最大值的参数，因此对数似然函数的应用更为广泛。

简单说一下计算过程，首先获得对数似然函数，再求它的导数，其导数为0对应的点就是最大值点，此时的参数就是我们想要的$\hat\theta_{\text{MLE}}$

（这里缺少用MLE做Inference和MLE做求参的例子）

### 2.2 Maximum A Posterior (MAP)

MAP不同于MLE，是一种贝叶斯学派下，对统计模型参数$\theta$的估计方法。贝叶斯学派强调用分布来表达不确定性，并允许不确定性在获取了新知识后进行更新。MAP与之前介绍的MLE最本质的区别是，MAP方法是建立在承认参数$\theta$是随机变量的基础上的，这就是参数随机性。

#### 2.2.1 Bayesian statistics

这里我们重新介绍一下贝叶斯定理在统计模型对概率分布的估计中的应用：
$$
P(\theta|D) = \frac{P(D|\theta)P(\theta)}{P(D)}
$$
在这个式子中，每一小项表达的物理意义从左到右从上到下依次是后验概率、似然函数、先验概率、证据。

+ 似然函数表达的是，如果$\theta = \theta_i$，那么数据$D$发生的概率有多少

+ 后验概率表达的是，在看过数据$D$后，如果$\theta = \theta_i$，那么$\theta_i$发生的概率有多少

> likelihood以事件发生概率的形式衡量参数空间中的每一个$\theta$对固定数据$D$的解释能力
>
> posterior则是一个给定$D$之后的新的概率空间中，定义在参数$\theta$上的纯粹的概率分布
>
> evidence可以被表示为$D$的边缘概率$P(D) = \sum_{\theta}P(D,\theta) = \sum_\theta P(D|\theta)P(\theta)$，因此也被理解为给定数据$D$后，整个模型（模型结构（由式中的$P(D|\theta)$体现，因为它构成了这个概率形状在总体参数空间上的表达）+先验信念（由式中的$P(\theta)$体现，因为他是参数分布））对数据$D$的解释能力。在数学上，它则是归一化手段。
>
> prior是一个模型形式、参数由人为确定的概率分布，它表示当前对模型在现有知识下的认识。

这就是一种贝叶斯学派在参数估计中的对概率分布的表达，它体现了一种对概率分布的更新。

#### 2.2.2 MAP Calculation

$$
\hat{\theta}_{\text{MAP}} = \arg \max_{\theta}P(\theta|D) = \arg \max_{\theta} \ P(D| \theta)  P(\theta)
$$

等号成立的原因是$P(\theta|D) \propto P(D|\theta)P(\theta)$。MAP的物理意义为，选择能够使得后验概率最大的模型参数

从数学上来看，对MAP的计算只是在MLE式子的基础之上增加了一个先验项，但是能这么做的基础，是你承认参数$\theta$是一个随机变量，并且有自己对应的概率分布$P(\theta)$，在MLE中，参数$\theta$被视为一个固定的常量，完全没有Bayesian Statistics的参与，这就是MLE和MAP的本质不同。

具体的计算过程类似上述MLE的计算过程，只不过增加了一个先验概率。

> 补充一下，当先验 $P(\theta)$ 是均匀分布（Uniform Distribution）时，MAP 就会退化为MLE。因为均匀分布意味着我们认为所有随即变量的取值的概率是一样的，这表示我们对先验参数没有什么实际的认识。这从数学上统一了两者。

（这里缺少用MAP做Inference和MLE做求参的例子）

#### 2.2.3 MLE and MAP

略（讨论MAP是MLE加了正则项）

### 2.3 Full Bayesian Inference

如前述，MAP是一个应用了贝叶斯学派方法论的参数估计方法，它将参数$\theta$本身视为一种随机变量，承认参数随机性，但是如同MLE一样，MAP最终得到的是一个对参数$\theta$的**点估计**。贝叶斯学派一直在强调，对应概率分布的统计模型的参数值$\theta$是变化的，是会根据知识更新的，但是MAP的贝叶斯参与的部分本质上只有prior，后续采用的仍然是求最值的点，其最终方案对应的是一个唯一确定的$\theta$值，直觉上来说就不太符合贝叶斯**用分布来表达不确定**的思想。**（概率分布的宽度就是一种不确定的体现）**

因此，要想彻底贯彻贝叶斯学派的思想，我们实际需要的是关于概率分布的不确定性的描述方法，具体来说，就是参数$\theta$的概率分布。这里，关键还是要求得给定数据$D$后，参数$\theta$的概率分布$P(\theta|D)$。由于Bayesian Inference方法始终将$\theta$视作一个不确定的分布的采样结果，因此我们也称这种方法是Full Bayesian Method，区别于之前介绍的革命不彻底的MAP方法。

那么如何求得参数$\theta$继而获得后验概率分布$P(\theta|D)$呢？我们有两种途径，一种是求解析解，一种是求数值解，显然，由于$P(\theta|D)$的计算形式是这个样子：
$$
P(\theta|D) = \frac{P(D|\theta)P(\theta)}{P(D)}
$$
分子部分很难将$\theta$显式的表达出来（分母是一个normalization常数，很多时候并不重要），因此绝大多数时候，我们只能够求得数值解。那么有没有一种比较好的$P(D|\theta)P(\theta)$能够给我们$\theta$的解析封闭解呢？答案是有的，只要$P(\theta)$是$P(D|\theta)$的共轭先验，$P(\theta|D)$的统计模型形式就会和$P(\theta)$保持已知，此时我们就能够获得$\theta$的显式表达。

#### 2.3.2 Conjugate Prior

共轭先验的具体定义为，如果将先验分布 $P(\theta)$ 和似然函数 $P(D|\theta)$ 相乘后，得到的后验分布 $P(\theta | D)$ 仍然属于先验分布 $P(\theta)$ 所在的同一个parametric family，那么这个先验分布 $P(\theta)$ 就是似然函数的共轭先验。

我们通过引入Beta Distribution和Dirichlet Distribution的两个例子来详细理解共轭先验：

Beta Distribution是二项分布的共轭先验，推导如下：
$$
\text{Prior}: P(\theta) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\theta^{\alpha-1}(1-\theta)^{\beta-1} \\
\text{Likelihood}: P(D | \theta) = \binom{n}{k} \theta^{k} (1-\theta)^{n-k} \\
\text{Posterior}:P(\theta|D) \propto \theta^{\alpha+k - 1}(1-\theta)^{\beta+n-k-1}
$$

常数项$\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}$与$\binom{n}{k}$不改变函数的形式，因此可以省略，最终我们得到新的$\alpha^{new}$与$\beta^{new}$：

$$
\begin{align}
&\alpha^{new} = \alpha+k \\
&\beta^{new} = \beta+n-k
\end{align}
$$

因此，有：
$$
P(\theta|D) = \frac{\Gamma(\alpha+k+\beta+n-k)}{\Gamma(\alpha+k)\Gamma(\beta+n-k)}\theta^{\alpha+k - 1}(1-\theta)^{\beta+n-k-1}
$$
Dirichlet Distribution是multinomial distribution的共轭先验，推导如下：
$$
\begin{align}
\text{Prior}:P(\theta) = \frac{\Gamma(\sum_{i=1}^K\alpha_i)}{\prod_{i=1}^K\Gamma(\alpha_i)}\prod_{i=1}^K\theta^{\alpha_i-1} \\
\text{Likelihood}:P(D|\theta) = \frac{n!}{\prod_{i=1}^Kx_i!}\prod^K_{i=1}\theta_i^{x_i} \\ 
\text{Posterior}: P(\theta|D) \propto  \prod_{i=1}^K\theta_i^{\alpha_i+x_i-1}
\end{align}
$$

同样的，常数项不改变函数形式，省略后得到新的$\boldsymbol\alpha^{new}$：
$$
\boldsymbol\alpha^{new} = (\alpha^{new}_1, \dots,\alpha^{new}_K), \alpha^{new}_i =\alpha_i + x_i
$$
因此，有：
$$
P(\theta|D) = \frac{\Gamma(\sum^K_{i=1}\alpha_i+x_i)}{\prod^K_{i=1}\Gamma(\alpha_i+x_i)}\prod^K_{i=1}x_i^{\alpha_i+x_i-1}
$$
如果我们要求的所后验概率都能写成似然与共轭先验的积的形式就好了，因为此时我们有唯一的封闭解，但是在大多数时候，事情并不能这么美好，因此我们需要使用各种数值手段求得后验（比如坐标下降、梯度下降），不过这就是后面的内容了。

#### 2.3.1 Prediction using Bayesian Method

在使用Bayesian Inference方法做Prediction的时候，不像MLE和MAP这种方便的点估计方法，直接使用确定的参数，将新的数据塞入参数化的统计模型，直接给出答案，由于仅有对参数$\theta$的后验分布，我们需要搭建一个使用该分布连接已知数据$D$和基于数据$D$的预测结果的桥梁。此时我们不再计算$P(y|x,\theta^\star)$（因为没有一个明确的$\theta^\star$），而是计算$P(y|x,D)$，这消除了对特定$\theta$的依赖。

从结果上来说，观测数据$D$固定了$\theta$的分布，因此我们可以引入$\theta$，首先计算$P(y,\theta|x, D)$：
$$
P(y,\theta|x,D) = P(y|x,\theta,D)P(\theta|x,D)
$$
在统计模型中，我们通常假设新的观测$x$和旧的数据$D$为独立同分布的（i.i.d.），这是$x$与$D$在$\theta$上条件独立的充分条件，而条件独立有以下两种等价表达：
$$
\begin{align}
P(x,D|\theta) &= P(x|\theta)P(D|\theta)\\
\Leftrightarrow P(x|D,\theta) &= P(x|D)
\end{align}
$$
 因此我们可以改写原式为：
$$
P(y,\theta|x,D) = P(y|x,\theta)P(\theta|x,D)
$$
此外，又因为$x$和$\theta$是边际独立的，我们有：
$$
P(y,\theta|x,D) = P(y|x,\theta)P(\theta|D)
$$
我们想要的是$P(y|x,D)$，因此进一步对取$y$的边际分布：
$$
P(y|x,D) = \int_\theta P(y|x,\theta)P(\theta|D)d\theta
$$
它的物理学解释为，每一个独立的模型参数$\theta$都能够被用来作预测，那么我们对所有$\theta$的预测取加权和，就能够得到总体的预测结果，而我们的加权来自于我们的后验概率对于$\theta$分布的后验认识，概率更大（可信度更高）的$\theta$会被分配到更高的权重。

## 3 Frequentist and Bayesian

简单来说，频率学派将概率解释为一种随机变量的固有属性，是固定不变的。贝叶斯学派则认为概率是根据现有知识对随机变量的一种主观推断，这种主观推断会随着现有知识的更新而不断变化，因此概率是会根据经验变化的。

似乎频率学派的解释更直观和好理解，以掷匀质骰子的例子为例，是个人都知道每个数字对应的概率都是$\frac{1}{6}$，怎么会是变动的呢？

想象一个场景，如果你问1000年前的人，人类登上月球的概率有多少，绝大多数的人应该会回答你，0，很好理解，对吧？但是如果你问现在的人相同的问题，他可能会思索一番，然后告诉你大概等于我们的载人登月航天器成功着陆月球的概率。而或许在掌握了传送技术的未来，我们有了“TP”这一将我们送到月球的新的路径，那么问题的答案可能会变成在之前的基础上加上使用这种新方法登上月球的概率。相同的问题，不同的答案，这似乎意味着概率是会变化的，沿着这种思维路径继续抽象，我们最终能够得到贝叶斯学派对于概率的解释。

> 这种解释的好处在于，他维持了一种“修修补补，错了就改”的观点。从频率学派的角度出发，人类登上月球的概率是个确定的值$p, p\neq 0$，但是你跟1000年前的人说人类登上月球的概率不为0（考虑到后来人们的智慧能将人类送上地球），他们只会把你当成傻子或者更坏的情况，一个疯狂了的异端，你会得到宗教裁判所对你的惩罚——钉上十字架（幸运的是，多年后人们会证实的你观点是正确的，你会被正名为一个为真理牺牲的“布鲁诺”）。相比之下，贝叶斯学派的观点则更加实际，他会在1000年前说，人类登上月球的概率看起来确实是0，但也会在现在说，概率肯定是一个非0的数。

回到掷骰子的例子中，如果我们按照贝叶斯学派的方式对其进行解释，我们会发现“是个人都知道每个数字对应的概率都是$\frac{1}{6}$”这个观点本质上是根据已有经验对于该事件的判断。想象一下，你对于掷骰子这个事情本身如果一无所知，你一开始可能会有一个比较差的概率估计，比如$\frac{1}{5}$？而随着你对整个事件的认识（**可能是记录下一个表格，包含多次试验的结果**）你会逐渐更新你的估计，在理想的情况下，会逐渐收敛到真实值$\frac{1}{6}$，在贝叶斯理论下，概率是个会更新的量。

> 一点思考：
>
> + “可能是记录下一个表格，包含多次试验的结果”：但是我们认识一个事物，很多时候对其做出初始的判断就是正确的，而不是依赖于这个事件本身的经验，这是因为我们有很多类似的事物的经验，我们有高度抽象的能力，一旦理解了更为抽象的概念，我们就能够运用其对对应的具体事物做出判断。比如我们掌握了“均匀”这个概念后，只要一个事物满足了这个概念的条件，其就会遵从这个概念带来的一些性质。
> + 唯心和唯物：贝叶斯学派和频率学派对于概率的解释有点类似于唯心主义和唯物主义对于事物存在的解释。

