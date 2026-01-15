# Stochastic Variational Inference

## 1 Exponential Family

定义$p(X|\eta)$属于EF，如果它可以被如下形式表示：
$$
\begin{align}
P(X|\eta) &= h(X)g(\eta)e^{\eta^Tt(X)}\\
\text{or}\quad P(X|\eta) &= h(X)e^{\eta^Tt(X)-a(\eta)}
\end{align}
$$
上述两式是等价的，前者是Bishop的表示方法，后者是Hoffman的表示方法。

其中，$\eta$表示一个列向量，物理意义是自然参数Natural Parameter自然参数，它通常是对标准参数的某种函数形式，在SVI中，它也通常就是我们的优化目标；$t(X)$也表示一个列向量，物理意义是分布中的参数的充分统计量。

> 对于一个参数未知，形式已知的分布，我们有一组从该分布采样得到的数据X，那么充分统计量t(X)就是能够估计这个分布中的参数的从X中提取出来的量，比如均值，方差。

上述两种表示方法可以由以下式建立联系：
$$
g(\eta) = e^{-a(\eta)};\\
1 = e^{-a(\eta)}\int_Xh(X)e^{\eta^Tt(X)}\mathrm{d}X
$$
这里的$g(\eta)$被称为norm/normalizer，${a(\eta)}$被称为log-norm/log-normalizer

在本部分的学习中我们主要使用Hoffman的定义。

### 1.1 Bernoulli in EF

我们以Bernoulli分布为例子，说明它属于EF，这里我们只推导它的离散形式，连续形式的推导非常类似，只需要把求和换成积分。
$$
\begin{align}
p(X|\mu) &= \mu^X(1-\mu)^{1-X}\\
&=e^{\ln(\mu^X(1-\mu)^{1-X})} \\
&=e^{X \ln \mu+ (1-X)\ln(1-\mu)} \\
&= e^{(\ln \frac{\mu}{1-\mu})X+\ln(1-\mu)}
\end{align}
$$
接着我们将得到的式子与EF的基本形式做对应，可以得到：
$$
t(X) = X;\\
\eta = \ln \frac{\mu}{1-\mu}
$$
也就是说，Bernoulli分布中变量X的充分统计量就是X，而这里的$\eta$则是Bernoulli分布在EF表示下的参数。

我们仍需要进一步推导，将自然参数和log-norm表示为$\eta$的函数
$$
\begin{align}
&e^\eta = \frac{1}{\frac{1}{\mu}-1} \\
\Rightarrow &\frac{1}{\mu} - 1 = \frac{1}{e^\eta}\\
\Rightarrow &\frac{1}{\mu}  = \frac{1}{e^\eta}+ 1\\
\Rightarrow &\frac{1}{\mu}  = \frac{e^{-\eta}+1}{1}\\
\Rightarrow &{\mu}  = \frac{1}{1+e^{-\eta}} = \sigma(\eta)\\
\end{align}
$$
这正是sigmoid函数的形式，说明$\mu$是$\eta$的sigmoid函数。

因此，
$$
\begin{align}
a(\eta) &= -\ln (1-\mu)\\
&= -\ln (\frac{e^{-\eta}}{1+e^{-\eta}})\\
&= -\ln (\frac{1}{1+e^{\eta}})\\
&= -\ln (\sigma(-\eta))
\end{align}
$$
此外，$h(X)=1$，至此我们得到了所有的元素。

### 1.2 Univariate Normal in EF

现在我们再来看看一元高斯分布的例子
$$
\begin{align}
P(X|\mu,\tau^{-1}) &= \sqrt{\frac{\tau}{2\pi}}e^{-\frac{\tau}{2}(X-\mu)^2}\\
&= \sqrt{\frac{\tau}{2\pi}}e^{-\frac{\tau}{2}(X^2-2\mu X + \mu^2)}\\

\end{align}
$$
推导到这里之后，注意我们的$t(X)$必须与参数$\eta$解耦，也就是说，必须将$t(X)$写成一个向量的形式。此外，由于$h{(X)}$中只能包含常数及X相关的项而不能包含参数项，因此我们将$\tau$提取到指数项中，得到：
$$
t(X) = (X,X^2)^T;\\
\eta = (\eta_1,\eta_2)^T = (\tau\mu, -\frac{\tau}{2})^T;\\
h(X) = \sqrt{\frac{1}{2\pi}};\\
a(\eta) = -\frac{1}{2}\ln (-2\eta_2) - \frac{\eta_1^2}{4\eta_2}
$$

> 省略简单的推导过程。

## 2 Euclidean and Symmetric KL

本部分我们讨论如何度量分布之间的差异/距离。

来看这样一个例子，我们有两组一元高斯分布，每组中有两个分布：

<img src=".\Screenshot 2025-12-02 at 21.41.23.png" style="zoom:40%;" />

+ 第一组的方差相等，均为100，均值分别为0和10
+ 第二组的方差也想等，均为0.001，均值分别为0和1

现在的问题是，这两组分布中，那一组中的分布区别更大呢？

如果我们以均值的差值来看的话，那么第一组的差值（10）要大于第二组的差值（1），那这就意味着第一组中分布的区别更大吗？

<img src=".\Screenshot 2025-12-02 at 21.50.03.png" style="zoom:40%;" />

<img src=".\Screenshot 2025-12-02 at 21.48.03.png" style="zoom:40%;" />

当我们仔细看这两组分布时，能够发现，第一组中分布的PDF重合的部分相对较多，而第二组中分布的PDF重合部分极少，因此直观上来说，应该是第二组的差别更大，这和我们之前使用均值的差值来度量方案的结果是相悖的。

我们之前学习过，使用KL散度来度量分布之间的差别，那不妨来分别计算一下这两组分布各自组下的分布的KL散度，我们先计算一个通解，对$p = \mathcal{N}(\mu_p,\sigma^2_p), q = \mathcal{N}(\mu_q,\sigma^2_q)$，有：
$$
D_{KL}(p\Vert q) = \ln(\frac{\sigma_q}{\sigma_p})+\frac{\sigma_p^2+(\mu_p-\mu_q)^2}{2\sigma_q^2} - \frac{1}{2}
$$
此时若方差相等，即$\sigma_p = \sigma_q$，有：
$$
D_{KL}(p\Vert q) = \frac{(\mu_p - \mu_q)^2}{2\sigma_q^2}
$$
我们分别带入第一组和第二组的值，可以得到：

+ 第一组：$D_{KL} = \frac{1}{2\times 1} = 0.5$
+ 第二组：$D_{KL} = \frac{1}{2\times 0.001}=500$

这告诉我们第一组的区别比第二组的小，这与我们的直觉吻合。

实际上，对两个方差相等均值不等的一元高斯分布，他们的KL散度退化成了欧氏距离与方差的比值。

同时，想得到symmetric KL也很简单：
$$
D_{J} := \frac{1}{2}D_{KL}(q\Vert p)+ \frac{1}{2}D_{KL}(p\Vert q)
$$
这也被称为Jefferys Divergence。同样以上述案例为例，我们会得到相同的计算结果。

## 3 The Gradient of the Log-Norm

考虑Hoffman表示形式下的EF：
$$
q(\beta|\lambda) = h(\beta)e^{\lambda^Tt(\beta) - a(\lambda)}
$$
注意这里的$\lambda = [\lambda_1, \dots,\lambda_I]^T$和$t(\beta) = [t_1(\beta),\dots, t_I(\beta)]^T$都是列向量，我们想要求log-norm，即$a(\lambda)$的微分/梯度

推导如下：
$$
\begin{align}

& \int_\beta q(\beta|\lambda) \mathrm{d}\beta= \int_\beta h(\beta)e^{\lambda^T t(\beta)-a(\lambda)} 
\mathrm{d}\beta \\
\Leftrightarrow & 1 = \int_\beta h(\beta)e^{\lambda^T t(\beta)-a(\lambda)} 
\mathrm{d}\beta= e^{-a(\lambda)} \int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta\\

\Rightarrow &e^{a(\lambda)} = \int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta\\

\Rightarrow &{a(\lambda)} = \ln \int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta\\
\end{align}
$$
因此：
$$
\begin{align}
\frac{\partial a(\lambda)}{\partial \lambda_i} &= \frac{\partial\left( \ln \int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta \right)}{\partial\lambda_i}\\ 

&=\frac{1}{\int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta} \frac{\partial\left(\int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta \right) }{\partial\lambda_i}\\

&= \frac{1}{\int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta}\frac{\partial\left(\int_\beta h(\beta)e^{\sum_i\lambda_i t_i(\beta)}\mathrm{d}\beta \right) }{\partial\lambda_i}\\

&= \frac{1}{\int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta} \int_\beta t_i(\beta) h(\beta)e^{\sum_i\lambda_i t_i(\beta)}\mathrm{d}\beta  \\

&= \frac{1}{e^{a(\lambda)}} \int_\beta t_i(\beta) h(\beta)e^{\sum_i\lambda_i t_i(\beta)}\mathrm{d}\beta  \\

&= \frac{1}{e^{a(\lambda)}} \int_\beta t_i(\beta) h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta  \\

&= \int_\beta t_i(\beta) h(\beta)e^{\lambda^T t(\beta)-a(\lambda)}\mathrm{d}\beta  \\

&= \int_\beta t_i(\beta)q(\beta|\lambda)\mathrm{d}\beta \\

&= \mathbb{E}_{q(\beta|\lambda)}\left[ t_i(\beta) \right]
\end{align}
$$

> 我们在推导过程中假设了微分可以和积分交换顺序，同时在第五步应用了$a(\lambda) = \ln \int_\beta h(\beta)e^{\lambda^T t(\beta)}\mathrm{d}\beta$。

因此梯度为：
$$
\begin{align}
{\nabla_\lambda a(\lambda)} &= \left[\frac{\partial a(\lambda)}{\partial \lambda_1}, \dots, \frac{\partial a(\lambda)}{\partial \lambda_I}\right]^T\\

&= [\mathbb{E}_{q(\beta|\lambda)}\left[ t_1(\beta) \right],\dots, \mathbb{E}_{q(\beta|\lambda)}\left[ t_I(\beta) \right]]^T \\

&=\mathbb{E}_{q(\beta|\lambda)}[t_1(\beta), \dots, t_I(\beta))]^T\\

&= \mathbb{E}_{q(\beta|\lambda)}[t(\beta)]
\end{align}
$$

## 4 Model for SVI

在本部分中，我们讨论SVI论文中的模型及对应的ELBO，我们首先来看一下这个模型：

<img src=".\Screenshot 2025-12-03 at 00.27.23.png" style="zoom:40%;" />

+ $\beta$：global variable，我们这么称呼它是因为对于$N$个$z_n$和$x_n$来说，$\beta$只有一个
+ $\alpha$：$\beta$表示的分布的prior的参数
+ $x_n$：被观测变量，也是一个local variable，$x_n = [x_{n1},\dots, x_{nj},\dots,x_{nJ}]$
+ $z_n$：local variable，$z_n = [z_{n1},\dots, z_{nj},\dots,z_{nJ}]$
+ $N$：重复的次数，或者说个数

>  这是一个抽象程度略微高一些的模型，我们可以将之前的Topic Model或者BMM通过一定的方式表达为这个模型框架。

记：
$$
\begin{align}
x &= [x_1, \dots, x_n, \dots, x_N];\\
z &= [z_1, \dots, z_n, \dots, z_N]
\end{align}
$$
根据DAG，我们得到joint：
$$
\begin{align}
p(x,z,\beta|\alpha) &= p(\beta|\alpha)\prod_{n=1}^{N}p(z_n|\beta)\prod_{n=1}^{N}p(x_n|z_n, \beta)\\

&= p(\beta|\alpha)\prod_{n=1}^Np(x_n,z_n|\beta)
\end{align}
$$
注意，这里实际上我们能够导出一个结论：
$$
p(x_n,z_n|x_{-n},z_{-n},\beta,\alpha) = p(x_n,z_n|\beta, \alpha)
$$

> 这里我们把\alpha也看作是一个参数，其实拿掉也所谓，拿掉之后会和joint的式子更贴合一点。

这个结论有两种解释，一种是**代数解释**：

+ 将从DAG得到的$\prod_{n=1}^Np(x_n,z_n|\beta)$展开，得到：
  $$
  \prod_{n=1}^Np(x_n,z_n|\beta) = p(x_n,z_n|\beta)\prod_{-n}^Np(x_{-n},z_{-n}|\beta)
  $$
  因此我们计算$p(x_n,z_n|x_{-n},z_{-n},\beta)$：
  $$
  \begin{align}
  p(x_n,z_n|x_{-n},z_{-n},\beta) &= \frac{p(x,z,\beta)}{p(x_{-n},z_{-n},\beta)}\\
  
  &= \frac{{\color{red}p(\beta)}p(x_n,z_n|\beta)\color{red}\prod_{-n}^Np(x_{-n},z_{-n}|\beta)}{\color{red}p(\beta)\prod_{-n}^Np(x_{-n},z_{-n}|\beta)}\\
  
  &= p(x_n,z_n|\beta)
  \end{align}
  $$

  > 这里我们省略了alpha，不影响最终结果。

第二种是**几何解释**：

+ 很显然，从DAG中我们可以发现，$x_n$与其他的$x_{-n}$通过$\beta$构成了一个fork结构，而由于$\beta$没有被观测，因此x之间是d-seperated的，同理z也是这样的，因此每一组$x_n,z_n$在组与组之间是在$\beta$上条件独立的，由此可以导出最终的结论。

接下来我们做出两个假设，假设$p(\beta|\alpha)$和每一个$p(x_n,z_n|\beta)$都是属于EF，且具有这样的形式：
$$
\begin{align}
	(1) \quad &p(x_n,z_n|\beta) = h(x_n, z_n)e^{\beta^Tt(x_n,z_n)-a_l(\beta)}\\
	(2) \quad &p(\beta|\alpha) = h(\beta)e^{\alpha^Tt(\beta)-a_g(\alpha)}
\end{align}
$$
由于$\alpha$是一个超参数，即常数，我们之后会将$p(\beta|\alpha)$略写为$p(\beta)$。这里的$a_g(\alpha)$被称为global log-norm，因为它是glocal variable $\beta$的log-norm，同理$a_l(\beta)$被称为local log-norm。

在原始的Hoffman的SVI论文中，理论上local variable和global variable都是通过nature gradient更新的，但同时他们证明了，自然梯度下降（Natural Gradient Descent）在步长为1时，等价于 CAVI，因此在这里我们对local variable使用CAVI更新。

回想我们在计算CAVI的时候，最终的更新是通过这个式子完成的：
$$
\ln q(z_j) = \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]
$$
这要求我们计算出来一个对数joint $\ln p(\cdot)$对吧？但是回想一下实际上我们在计算过程中，会将与当前参数$z_j$无关的项视为常数项丢弃，而更准确的说，其实就是在计算这样一个显式数学表达式：
$$
\begin{align}
\ln q(z_j) &= \mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(x,z)\right]\\
&=\mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(z_j|z_{-j},x)+\ln p(z_{-j},x)\right]\\

&=\mathbb{E}_{\prod_{i,i \neq j}q(z_i)}\left[\ln p(z_j|z_{-j},x)\right]
\end{align}
$$
因此可以说，在CAVI中我们通过隐式的代数方法，通过直接删去与当前参数$z_j$无关的项，在实质上表达了上式的数学概念。实际上，正是因为上述这种关系，我们可以说，full conditional和joint成正比。这里的$p(z_j|z_{-j},x)$的条件部分包含了模型中所有可能影响 $z_{j}$ 的变量，因此我们可以说$p(z_j|z_{-j},x)$是$z_j$的一个full conditional。

废话这么多，就是为了引入我们在SVI论文中使用的模型的$z_{nj}$的full conditional：
$$
(3) \quad p(z_{nj} | x_n, z_{n-j}, \beta) = h(z_{nj}) e^{\eta_l(x_n, z_{n,-j}, \beta)^T t(z_{nj}) - a_l(\eta_l(x_n, z_{n,-j}, \beta))}
$$

> 这里的$z_{n-j}$的下标指的是$n,-j$

由于这里我们并不需要对它进行nature gradient descent，因此没有必要把它写成EF的形式，不过在原始的SVI论文中，它是和(4)一起作为条件出现的，原始的论文假设了(3)和(4)，然后推导出(1)和(2)，我们则是假设(1)和(2)，推导出(4)，(3)由于我们直接使用CAVI更新local variable，因此可以不管。

> 录课里老师说了半天哼哼唧唧说不清楚，连蒙带猜研究半天，最后终于整明白了但是发现这个根本不需要计算，真的难绷😅

我们实际上要证明推导的式子是这个对$\beta$的full conditional：
$$
\begin{align}
(4) \quad &p(\beta|x,z,\alpha) = h(\beta)e^{\eta_g(x,z,\alpha)^Tt(\beta)-a_g(\eta_g(x,z,\alpha))}; \\

s.t.\ &t(\beta) = (\beta,-\alpha_l(\beta))^T,\\
&\alpha = (\alpha_1,\alpha_2)^T,\\
&\eta_g(x,z,\alpha) = (\alpha_1+\sum^N_{n=1}t(x_n,z_n),\alpha_2+N)^T

\end{align}
$$
需要注意，这个式子说明了对$\beta$的full conditional的分布形式和$\beta$的先验$p(\beta|\alpha)$的分布形式是保持一致的，容易看出$h(\beta),t(\beta)$在(2)、(4)中都是同一个。

那么现在我们需要证明联式(1)(2)，能够推出式(4)，对$p(\beta|x,z,\alpha) $，有：
$$
\begin{align}
p(\beta|x,z,\alpha) &\propto p(x,z,\beta|\alpha)\\

&= p(\beta|\alpha)\prod^N_{n=1}p(x_n,z_n|\beta)\\

&=  h(\beta)e^{\alpha^Tt(\beta)-a_g(\alpha)}\prod^N_{n=1}\left[h(x_n, z_n)e^{\beta^Tt(x_n,z_n)-a_l(\beta)}\right] \\

&\propto h(\beta)e^{\alpha^Tt(\beta)+\beta^T \sum_{n=1}^N \left[t(x_n,z_n)-a_l(\beta)\right]}\\

&= h(\beta)e^{\alpha^Tt(\beta)+\beta^T \sum_{n=1}^N \left[t(x_n,z_n)\right]-Na_l(\beta)}

\end{align}
$$

> 这个推导最开始的比例关系能够成立的原因是，在这里我们将beta视为变量，后面的joint可以视为一个包含了前面的full conditional的一个式子（因为joint可以拆成这个full conditional和其他没有beta项的概率的乘积），其实和上面描述过的解释是类似的。
>
> 第二个比例关系的建立则依赖于，将所有不含beta的项视为常数项。

现在我们要证明这个式子和(4)是等价的，由于(4)中指数项中的log-norm项$a_g(\eta(x,z,\alpha))$仅仅是一个归一化项，只要证明了sufficient statiscs项中是对应的，这个自然就能算出来，因此我们暂时忽略这一项，尝试证明：
$$
h(\beta)e^{\eta_g(x,z,\alpha)^Tt(\beta)} \Leftrightarrow h(\beta)e^{\alpha^Tt(\beta)+\beta^T \sum_{n=1}^N \left[t(x_n,z_n)\right]-Na_l(\beta)}\\
\begin{align}
s.t.\ t(\beta) &= (\beta,-\alpha_l(\beta))^T,\\
\alpha &= (\alpha_1,\alpha_2)^T,\\
\eta_g(x,z,\alpha) &= (\alpha_1+\sum^N_{n=1}t(x_n,z_n),\alpha_2+N)^T
\end{align}
$$
其实也算不上是证明了，只能算是验证了，直接把约束条件的三式代入等价号左侧运算就能得到右边的结果。唯一需要注意的地方是$\beta^T$的出现是应用了向量内积的交换律的结果。

接下来我们来推导ELBO，这里为了估计intractable的posterior$p(z,\beta|x)$，我们引入一个$q(z,\beta)$。同样我们做出mean-field assumption，同时我们假设$q(z_{nj}|\phi_{nj})$与$z_{nj}$的full conditional具有同样的EF形式，$q(\beta|\lambda)$与$\beta$的full conditional具有相同的EF形式：
$$
q(z,\beta) = q(\beta|\lambda)\prod_{n=1}^N\prod_{j=1}^Jq(z_{nj}|\phi_{nj})\\
\begin{align}
s.t. \quad q(z_{nj}|\phi_{nj}) &= h(z_{nj})e^{\phi_{nj}^Tt(z_{nj})-a_{g}(\phi_{nj})}\\

q(\beta|\lambda) &= h(\beta)e^{\lambda^Tt(\beta) - a_g(\lambda)}

\end{align}
$$

> 这里我们显式地提供了$q(\cdot)$的参数$\lambda,\phi_{nj}$

那么ELBO为：
$$
\begin{align}
\mathscr{L}(q(z,\beta)) &= \mathbb{E}_{q(z,\beta)}\left[ \ln\frac{p(x,z,\beta)}{q(z,\beta)} \right]\\

&= \mathbb{E}_{q(z,\beta)}\left[ \ln{p(x,z,\beta)}-\ln{q(z,\beta)} \right]\\

&= \mathbb{E}_{q(z,\beta)}\left[ \ln{p(x,z,\beta)}\right]-\mathbb{E}_q\left[\ln{q(z,\beta)} \right]

\end{align}
$$
根据定义，$-\mathbb{E}_{q(z,\beta)}\left[\ln{q(z,\beta)} \right]$表达的正是$z,\beta$的entropy，联立之前的mean-field assumption给出的式子，得到：
$$
\begin{aligned}
-\mathbb{E}_{q(z,\beta)}\left[\ln{q(z,\beta)} \right] &= -\mathbb{E}_{q(z)q(\beta)} \left[ \ln (q(z) \cdot q(\beta)) \right] \\
&= -\mathbb{E}_{q(z)q(\beta)} \left[ \ln q(z) + \ln q(\beta) \right] \\
&= -\mathbb{E}_{q(z)q(\beta)} [\ln q(z)] - \mathbb{E}_{q(z)q(\beta)} [\ln q(\beta)]
\end{aligned}
$$
此外，有：
$$
\begin{aligned}
-\mathbb{E}_{q(z)q(\beta)} [\ln q(z)]&= -\int \int q(z)q(\beta) \ln q(z) \, d\beta \, dz \\
&= -\int q(z) \ln q(z) \left( \underbrace{\int q(\beta) \, d\beta}_{=1} \right) \, dz \\
&= -\mathbb{E}_{q(z)} [\ln q(z)]
\end{aligned}
$$
同理，第二项也就变成了 $-\mathbb{E}_{q(\beta)} [\ln q(\beta)]$，因此：
$$
-\mathbb{E}_{q(z,\beta)}\left[\ln{q(z,\beta)} \right] = -\mathbb{E}_{q(z)}\left[\ln{q(z)} \right] -\mathbb{E}_{q(\beta)}\left[\ln{q(\beta)} \right]
$$





TODO:解释-lambda

。。。从上面如何得到gradient of the elbo






$$
\nabla_\lambda \mathscr{L}(\lambda) \propto \nabla_{\lambda}^2a_g(\lambda)\left( \mathbb{E}_{-\lambda}\left[ \eta_g(x,z,\alpha) \right]-\lambda \right)
$$
最后得到的式子是一个Hessian times （一个期望减去lambda），实际上如果直接将lambda设置为这个期望，就等价于CAVI的更新方式了，至于为什么，现在不是很清楚。

目前为止我们实际上是把分布当作了欧几里得空间中的参数来处理，举个例子，我们得到了最后的式子，同时把lambda这个向量当作是一组确定的数字，当我们计算普通的梯度 $\nabla \mathcal{L}$ 并使用更新公式 $\lambda_{new} = \lambda - \rho \nabla \mathcal{L}$ 时，我们隐含了一个假设：参数数值变化的大小，等同于分布变化的大小。此时如果我们直接用普通梯度下降（$\lambda_{new} = \lambda - \rho \nabla^{\text{Euclidean}}$），我们就不得不面对那个噩梦般的 Hessian。但是在第二章我们已经证明了这个观点是counter-intuition的。而之后当我们使用symmetric KL方法来衡量分布之间的距离的时候，情况就会不一样了，同时这个讨厌的Hessian项会消失，大大简化了计算。



这里我们本质上纠结的是，该如何更新参数lambda，最主要的是他的更新方向应该是什么？然后我们发现，使得更新方向与梯度方向一致是最快的，因此我们把梯度作为方向，learning rate作为单次更新的强度，加给lambda old，就得到了lambda new。但是这种本质上是一种将向量lambda中的所有分量视作欧几里得空间中地位等价的变量的行为，而如果这些分量被分配为了概率分布中的参数这种实际物理的意义，这种度量方式就不再符合直觉了，因为分布的距离不能简单通过这种方式衡量。

专业一点来说，

+ 普通梯度是**欧几里得空间**里的最速下降方向。
+ 普通梯度假设参数空间是平坦且均匀的，具有各向同性（isotropy）



## 5 Hessian derivation of the second order gradient 

推导 Fisher矩阵的逆



## 6 Gradient vs. Updates

这里主要介绍对于最后一个式子，为何把lambda置为前面的期望就等价于CAVI更新方法。

记：
$$
\hat\nabla_{\lambda}\mathscr{L}(q) = \mathbb{E}_{-\lambda}\left[ \eta_g(x,z,\alpha) -\lambda \right]
$$

对global variable $\beta$应用CAVI更新，有：

$$
\begin{align}
\ln q^*(\beta) &= \mathbb{E}_{-\beta} [\ln p(x, z, \beta)] \\
&= \mathbb{E}_{-\beta} [\ln p(\beta | x, z) + \ln p(x, z)] \\
&\propto \ln h(\beta) + \mathbb{E}_{-\lambda} [\eta_g(x, z, \alpha)^T] t(\beta) \\
&\propto \ln h(\beta) + \underbrace{\mathbb{E}_{-\lambda} [\eta_g(x, z, \alpha)^T]}_{\lambda^*} t(\beta) - a_g(\mathbb{E}_{-\lambda}[\eta_g(x, z, \alpha)^T]) \\

\end{align}
$$

两边取自然指数，得到：
$$
\begin{align}
q^*(\beta) &= h(\beta) e^{\mathbb{E}_{-\lambda}[\eta_g(x, z, \alpha)^T] t(\beta) - a_g(\mathbb{E}_{-\lambda}[\eta_g(x, z, \alpha)^T])}\\
 &= h(\beta)e^{\lambda^*t(\beta)-a_g(\lambda^*)}
\end{align}
$$
说明CAVI得到的最优分布的参数$\lambda^*$就正好是我们在计算普通梯度中的第二部分（实际上就是自然梯度）吻合，因此更新CAVI就等价于自然梯度的一步更新。

我们拿topic model来举例进一步的说明，首先根据topic模型我们能得到：
$$
\begin{align}
p(\beta | \theta, Z, W) &\propto p(\theta, \beta, Z, W) \\
&= \prod_{d,k} \theta_{dk}^{\alpha-1} \prod_{k,v} \beta_{kv}^{\eta-1} \prod_{d,n,k} \theta_{dk}^{z_{dn}^k} \prod_{d,n,k,v} \beta_{kv}^{w_{dn}^v z_{dn}^k} \\

&\propto \prod_{k,v} \beta_{kv}^{\eta-1} \prod_{d,n,k,v} \beta_{kv}^{w_{dn}^v z_{dn}^k} = \prod_k \prod_v \beta_{kv}^{\eta-1 + \sum_{dn} w_{dn}^v z_{dn}^k} \\

\end{align}
$$
在最终的推导结果中，$\prod_v \beta_{kv}^{\eta-1 + \sum_{dn} w_{dn}^v z_{dn}^k}$就是我们实际对$\beta_{kv}$的dirichlet分布，前面对k的连乘是因为有k个主题，而对v的连乘表示这个是一个完整的dirichlet分布。

> 更新的时候虽然是一个参数一个参数更新的，但是我们在写分布的时候，要写一个有完整分布意义的式子比如$q(\beta_k)$，而不会写$q(\beta_{kv})$

额外补充一点，由于我们假设beta是一个dirichlet，dirichlet很显然也是属于EF的，具体来说，有：
$$
\psi \sim \text{Dir}(b_1, \dots, b_V), \text{ i.e.,} \\
p(\psi) = \frac{\Gamma(\sum b_i)}{\sum \Gamma(b_i)} \prod \psi_i^{b_i-1} = e^{(b_1-1, \dots, b_V-1) \begin{pmatrix} \ln \psi_1 \\ \vdots \\ \ln \psi_V \end{pmatrix} - a(b_1, \dots, b_V)}
$$
当我们做CAVI更新的时候，有：
$$
\begin{align*}
\ln q^*(\beta_k) &\overset{+}{=} \mathbb{E}_{-\beta_k} [\ln p(\beta_k |\theta, w, z)] \\
&= \mathbb{E}_{-\beta_k} \left[ \ln \prod_{v} \beta_{kv}^{\eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k} \right] \\
&= \sum_{v} \mathbb{E}_{-\beta_k} \left[ \eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k \right] \ln \beta_{kv} \\
\Rightarrow q^*(\beta_k) &= \prod_{v} \beta_{kv}^{\mathbb{E}_{-\beta_k} \left[ \eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k \right]}
\end{align*}
$$
现在我们能够获得：
$$
\ln q^*(\beta_k) = \prod_{v} \beta_{kv}^{\mathbb{E}_{-\beta_k} \left[ {\color{green}\eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k} \right]} \\

\nabla_{\lambda_k} \mathcal{L} = \nabla_{\lambda_k}^2 a(\lambda) \left( \mathbb{E}_{-\beta_k} \left[ {\color{green}\eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k} \right] - \lambda_k \right)\\

\widehat{\nabla}_{\lambda_k} \mathcal{L} = \mathbb{E}_{-\beta_k} \left[ {\color{green}\eta - 1 + \sum_{dn} w_{dn}^v z_{dn}^k} \right] - \lambda_k
$$
至此证明了topic模型中CAVI更新与梯度/自然梯度更新一步的统一。

上述这种是topic模型中的例子，我们给出更一般的形式：
$$
q^*(\beta) \text{ has param. } \lambda^* = \mathbb{E}_{-\lambda} [{\color{green}\eta_g(x, z, \alpha)^T}]\\

\nabla_{\lambda} \mathcal{L} = \nabla_{\lambda}^2 a(\lambda) \left( \mathbb{E}_{-\lambda} [{\color{green}\eta_g(x, z, \alpha)^T}] - \lambda \right)\\

\widehat{\nabla}_{\lambda} \mathcal{L} = \mathbb{E}_{-\lambda} [{\color{green}\eta_g(x, z, \alpha)^T}] - \lambda
$$
所以这里还有一个衍生结论就是，在共轭指数族分布（Conjugate Exponential Family）的框架下，CAVI 的更新公式与自然梯度（Natural Gradient）之间存在着一种极其简单、直接的对应关系。因此如果我们获得了CAVI更新式，我们就能够计算出对应的自然梯度。

从这个角度看似乎SVI和CAVI区别不是很大？实际上SVI的贡献在于提供了一个使用minibatch迭代求解后验估计的合理化数学解释，在后续描述minibatch的时候会提到这个事情。

## 7 Hessian of Log-Normalizer 

暂时省略，因为实际上我们最后不关心这个的计算，但是如果想了解就去看第六个视频

## 8 Nature Gradient, Mini-Batching and Generic Algorithms

我们在第2章中介绍了，相比于直接将分布的参数视为欧几里得空间中的点从而衡量分布间的距离，symmetric KL是一个更好的判断不同分布的距离的手段：
$$
D(q,q') = \frac{1}{2}(D_{KL}(q\Vert q')+D_{KL}(q' \Vert q))
$$
回想一下微分和梯度的定义，我们会发现它们其实都取决于对“距离”这个概念的定义，那么在普通的欧几里得空间中依赖该空间定义的梯度我们就叫它（普通）梯度$\nabla$，而使用symmetric KL作为距离度量手段时，我们也定义一个自然梯度$\hat{\nabla}$。

我们以$\mathscr{L}(\lambda)$的自然梯度$\hat\nabla\mathscr{L}(\lambda)$为例，实际上，Amari在1998年证明了$\hat\nabla\mathscr{L}(\lambda)$的等价形式：
$$
\hat\nabla\mathscr{L}(\lambda) = \left( \nabla_\lambda^2 a_g(\lambda) \right)^{-1}\nabla_\lambda\mathscr{L}(\lambda)
$$
我们在前面的学习中，得到了：
$$
\nabla_{\lambda} \mathscr{L}(\lambda) \propto \nabla_{\lambda}^2 a_g(\lambda) \left( \mathbb{E}_{-\lambda} [{\eta_g(x, z, \alpha)^T}] - \lambda \right)
$$
联上式，我们发现Hessian项被消掉了：
$$
\nabla_{\lambda} \mathscr{L}(\lambda) \propto  \mathbb{E}_{-\lambda} [{\eta_g(x, z, \alpha)^T}] - \lambda
$$
同时，在之前的学习中我们又知道：
$$
\eta_g(x,z,\alpha) = (\alpha_1+\sum^N_{n=1}t(x_n,z_n),\alpha_2+N)^T
$$
因此：
$$
\begin{align}
\mathbb{E}_{-\lambda} [{\eta_g(x, z, \alpha)^T}] &= \mathbb{E}_{-\lambda}\left[(\alpha_1+\sum^N_{n=1}t(x_n,z_n),\alpha_2+N)^T\right] \\

&= (\alpha_1+\sum^N_{n=1}\mathbb{E}_{-\lambda} \left[t(x_n,z_n)\right],\alpha_2+N)^T
\end{align}
$$
观察发现，最后的期望落在取over local varibale的充分统计量上，这意味着自然梯度能够计算出来。那么一个自然的参数更新想法就是，首先我们使用CAVI更新各个local variables，最后在使用上述公式计算global variable的梯度，再按照一定的learning rate更新参数global variable。但是事实上，这里的$\sum_{n=1}^N$还暗示了一个重要的发现，即由于数据点之间是**条件独立**的，总的统计量等于每个数据点统计量的**简单加和**，因此我们可以使用minibatch的方式更新参数。事实上，在SVI的原论文中，Hoffman设置minibatch为1。

具体的，我们来看SVI论文中的算法：

<img src=".\Screenshot 2025-12-05 at 00.06.28.png" style="zoom:40%;" />

我们一步一步拆解，

+ 首先我们需要对global variable的分布的参数$\lambda$初始化
+ 设定超参数step size，其实就是步长大小，或者也可以称为learning rate
+ 之后开始循环：
  + 从数据样本中随机采样（均匀分布）出一个数据点$x_i$（这里的引入的随机性就是SVI中的stochastic的由来），论文中是只采样一个数据点，当然也可以采样一个mini batch，这里为了保证前后的统一，我们按照论文中的方法来
  + 通过CAVI更新local variables
  + 使用刚刚得到的local variables的值来更新一个global parameters的intermediation（为了后续计算自然梯度做准备），这里的细节我们放到下面说
  + 使用通用的梯度更新公式更新global variable的参数，这里也有几个细节放到下面说

+ 收敛后终止循环，这里的收敛判据也同样和CAVI一样有两种，其一是ELBO变化小于特定值，其二是参数变化小于一定值

针对intermediation的计算，这里实际上就是mini batch介入的地方了，这里我们实际上需要计算的对象是：
$$
\begin{align}
\mathbb{E}_{-\lambda} [\eta_g(x, z, \alpha)^T] &= \mathbb{E}_{-\lambda} \left[ (\alpha_1 + \sum_{n=1}^{N} t(x_n, z_n), \alpha_2 + N)^T \right] \\
&= (\alpha_1 + \sum_{n=1}^{N} \mathbb{E}_{-\lambda} [t(x_n, z_n)], \alpha_2 + N)^T
\end{align}
$$
我们会发现，如果N特别大的时候，计算起来会极其消耗计算资源和空间，SVI提供的解决方案就是，现在我们实际上不选用整个数据集，而是用之前从数据集中采样出来的那个mini batch，当然在原论文中mini batch=1，我们就按照采样一个点来看：
$$
\mathbb{E}_{i \sim \text{Uniform}(N)} \left[ N \mathbb{E}_{-\lambda} [t(x_i, z_i)] \right] = \sum_{i=1}^N \frac{1}{N} \left( N \mathbb{E}_{-\lambda} [t(x_i, z_i)] \right) = \sum_{i=1}^N \mathbb{E}_{-\lambda} [t(x_i, z_i)]
$$
这说明针对我们采样的这个点，我们把它复制N次之后，整个的期望是对充分统计量的期望的一个无偏估计。这证明了我们可以用 **“单个样本的期望值（乘上总样本数 $N$）”** 来作为 **“全样本总和”** 的一个无偏估计。

> 这里实际上就是代码中scale的由来，假设我们采样M个样本，那么我们要单独计算每一个样本的期望，加起来再除以M，最后乘以N

针对最后的更新，实际上应用梯度更新步骤的结果应该是这个：
$$
 \lambda_{new} = \lambda_{old} + \rho (\hat{\lambda} - \lambda_{old})
$$
在整理之后，就能得到：
$$
\lambda_{new} = (1-\rho)\lambda_{old} + \rho \hat{\lambda}
$$
这种形式的物理意义在于，我们保留一部分的旧参数的成分，加入一定的新参数的成分，总成分比例还是100%，那么这里的$\rho$就表示了，在更新参数的时候有多激进，或者说有多信任新的参数。

>注意，在图中的公式中，$\lambda^{(t)}$表示t时刻的$\lambda$

此外，更新公式里的$\rho$并不能随意选择，它需要满足Robbins-Monro条件：
$$
\sum_{t=1}^\infty \rho_t = \infty \\
\sum_{t=1}^\infty \rho_t^2 < \infty
$$
在 SVI 的原始论文（Hoffman et al.）以及像 Gensim、Sklearn 的 LDA 实现中，$\rho_t$ 通常被设计成这样的函数：
$$
\rho_t = (t + \tau)^{-\kappa}
$$
其中：$t$表示当前的迭代次数。$\tau \geq 0$表示**延迟参数 (delay)**。用来防止早期的步长过大，导致参数这一开始就被甩飞太远。$\kappa \in (0.5, 1]$表示**遗忘率 (forgetting rate)**。

**检验一下 RM 条件：**

- 如果 $\kappa = 1$（例如 $\rho_t = 1/t$）：
  - $\sum \frac{1}{t} = \infty$ （满足条件一，调和级数发散）。
  - $\sum \frac{1}{t^2} < \infty$ （满足条件二，收敛）。
  - **这是最稳健的设置。**
- 如果 $\kappa = 0.5$：
  - $\sum \frac{1}{\sqrt{t}} = \infty$ （满足）。
  - $\sum \frac{1}{t} = \infty$ （**不满足**条件二！噪声消不掉）。

所以在 SVI 中，如果你要手动调参，$\kappa$ 通常设置在 **$(0.5, 1]$** 之间。

（可以继续观看视频，有提到RM条件）



> 这里我同样产生了一个疑问，为什么在普通的梯度更新方法中，和learning rate相乘的是梯度，而在自然梯度更新中，和learning rate相乘的是一个新的参数本身？答案是，在自然梯度的更新中，和 learning rate ($\rho$) 相乘的其实依然是“梯度”，只不过这个自然梯度恰好长成了“目标参数 - 当前参数”的样子。而展开后的这个形式让我们知道了自然梯度的实际物理意义就是一个**“差值向量”**，它指向了从“当前位置”到“目标位置”的方向。

## 9 SVI for Topic Model

我们使用SVI来解决老朋友主题模型：

<img src=".\Screenshot 2025-12-05 at 03.42.46.png" style="zoom:30%;" />

废话不多说，从之前的知识我们知道需要计算的实际上是这三个分布（我们显式地给出参数）：
$$
q(\beta_k|\lambda)\\
q(\theta_d|\gamma_d)\\
q(z_{dn}|\phi_{dn})
$$

> 这里的zdn的类型其实更准确说是categorical

表格中给出的conditional表示对该参数计算full conditional时的重要的量，Relevant Expectations表示计算过程中需要计算的期望的函数形式，比如Digamma函数之类的。





。。。





<img src=".\Screenshot 2025-12-05 at 04.10.11.png" style="zoom:40%;" />

这里对主题模型的更新和之前说的一般的形式有点区别

有两点：

一是之前的通用 SVI 假设“局部变量只有一层”，一算就算出来了。但 LDA 的局部变量有“两层”（$\theta$ 和 $z$），它们互相纠缠，所以在局部步骤（Local Step）里，不能一步到位，必须先在内部“打乒乓球”直到收敛。



二是这里我们能看到在对样本采样后，我们每一次都对theta的参数gamma初始化为1，因为theta是一个dirichlet，**$\gamma = 1$** 代表 **均匀分布 (Uniform Distribution)**。物理意义是表示在没有进一步的信息的情况下，暂时假设“这篇文章属于每个主题的概率是相等的”。这是一个最“不偏不倚”的**计算起点**。



之后都和generic SVI的形式一样









需要注意的是：

这段话其实是在讨论 SVI 算法在工程实现中的一个非常实际的问题：**“我们只看 Mini-batch，会不会看漏了什么？”** 老师在这里建议我们添加一些**检查机制 (Sanity Checks)**。

作为教授，我带你拆解这段话背后的工程智慧和算法隐患。

------



第一段话：覆盖率检查 (Coverage Check)



**原文：**

> "But maybe we would sort of like to include some sort of check that we've looked at all the documents because we're sampling 1 uniformly here."

解释：

SVI 是随机采样的。理论上，如果你采样无数次，确实每个文档都会被看很多遍。

但在有限的迭代次数内，可能会出现这种倒霉情况：

- 文档 A 被抽到了 10 次。
- 文档 B 一次都没被抽到。

如果有些文档一次都没看过，那么全局模型 $\beta$ 就完全没有吸收这些文档的信息。这可能导致模型偏差，特别是当文档 B 包含某些罕见主题时。

建议：

老师建议在代码里加个计数器。比如：

- 记录每个文档被采样的次数。
- 确保在算法结束前，所有文档至少被看过一次（或者大多文档都被看过）。这叫 **"Epoch"** 的概念（遍历一遍全量数据）。





 第二段话：时间敏感性 (Time Awareness / Freshness)

**原文：**

> "And maybe we also want to see that... we visited all the documents or a fair amount of them since the last change of the land [lambda]."

解释：

这里提到的 "change of the land [lambda]" 是指全局参数 $\lambda$ 发生了显著变化。

这就好比你在装修房子（更新 $\lambda$）：

1. **初期 ($\lambda$ 变动剧烈)：** 你刚开始刷墙。这时候如果你只看了客厅（部分文档），没看卧室，那卧室的装修风格可能就跟客厅完全不搭。
2. **后期 ($\lambda$ 趋于稳定)：** 房子快装好了。这时候即使有些角落没看，影响也不大了。

潜台词：

老师在提醒我们：数据的“新鲜度”很重要。

如果 $\lambda$ 已经发生了翻天覆地的变化（比如迭代了 1000 轮），但某些文档上一次被“临幸”还是在第 1 轮（那时候的 $\lambda$ 还是个婴儿），那么这些文档对当前模型的贡献其实是“过时”的。

建议：

我们希望确保在 $\lambda$ 发生重大变化后，我们要重新把所有文档（或者大部分）都再过一遍，确保所有局部变量 $z$ 都是基于最新的全局观算出来的。



老师这两段话其实是在从**“纯随机算法”**转向**“有组织、有纪律的随机算法”**。

在实际写 SVI 代码时，我们通常不会真的完全随机采样，而是采用 **Shuffle + Epoch** 的策略：

1. 先把所有文档顺序打乱（Shuffle）。
2. 然后按顺序切分成一个个 Mini-batch。
3. 遍历完所有 Batch（完成一个 Epoch）后，再重新打乱。

这样做既保证了随机性（符合 SVI 假设），又保证了覆盖率（老师担心的漏看问题）。这才是工业界最标准的做法。





1. 检查每个文档的利用性
2. 对整个文档多来几次（多epoch）

## Reference

[Exponential Family](https://people.eecs.berkeley.edu/~jordan/courses/260-spring10/other-readings/chapter8.pdf)
