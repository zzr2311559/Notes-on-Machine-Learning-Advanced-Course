# Variational Auto-encoder

VAE将深度学习和Variational Inference结合在一起

## 1. Model and the Q distribution

<img src=".\Screenshot 2025-12-06 at 17.23.06.png" style="zoom:40%;" />

$p_\theta(\mathbf{z}),p_{\theta}(\mathbf{x}|\mathbf{z}),q_{\phi}(\mathbf{z}|\mathbf{x})$都是我们很熟悉的老朋友了，分别表示的是真实的先验、真实的似然和我们估计的后验。在VAE的论文中，$p_\theta(\mathbf{x}|\mathbf{z})$被称为Decoder，$q_{\phi}(\mathbf{z}|\mathbf{x})$被称为Encoder。这里我们需要注意到，由于神经网络的存在，q是显式地依赖于数据x的。

我们以VAE论文中的例子来理解这个算法， 首先，我们的prior是一个multivariate normal$\mathcal{N}(\mathbf{z}|\mu=\mathbf{0},\sigma^2=I)$，likelihood也是一个multivariate normal$\mathcal{N}(\mathbf{x}|m_\theta(\mathbf{z}),s_{\theta}^2(\mathbf{z})\mathbf{I})$，比较特殊的是，这里的$m_\theta$和$s_\theta^2$都是神经网络。esitimated posterior同样也是一个multivariate normal$\mathcal{N}(\mathbf{z}|\mu_\phi(\mathbf{x}),\sigma_{\phi}^2(\mathbf{x})\mathbf{I})$，$\mu_\phi$和$\sigma_\phi^2$都是神经网络。

> 注意这里的神经网络可以有theta/phi以外的参数

目标：我们的目标是给定大量数据$\mathbf{x}$，估计$\phi$和$\theta$​。

这能带给我们什么呢？显然，我们能够学会将高维数据映射到一个低维度的隐空间中（通常来说z空间的维度低于x空间）；这同时也是一种数据降维的方法；由于z空间很小，被迫只保留数据最核心的特征，而丢弃无关的随机噪声，所以也是一种denoise的方法；同时又可以是一种Prediction / Generation，如果从先验 $p(z)$里随机采样一个 $z$，扔给 Decoder，就能**生成**出一张从未见过的新图片。而如果把学到的 $z$ 作为特征向量，喂给Encoder，就是做**预测**（因为 $z$ 往往比原始像素 $x$ 更具有语义代表性）。

OK，看上去如果成功达成了这个目标会有很多好处，那么问题来了，我们该如何，估计这些参数呢？显然如果按照之前学的VI的思路，会出现问题，问题就在于这个神经网络上（举个例子，ELBO中的各种期望怎么计算？）。在正常的神经网络更新中，我们直接计算y对x的微分/梯度来优化y的值，但是在这里我们遇到了一个问题，那就是我们想要优化的对象是从一个分布中采样得到的，而梯度会在这个采样操作中中断，因此这里似乎无法使用back propagation算法更新神经网络参数了，因此我们需要引入一个reparameterization技巧，使得梯度能够继续计算，具体的方法我们放到之后再说。

## 2 . ELBO

在VAE的更新中，ELBO同样也是很重要的，因此我们在这里以VAE论文（Kingma）的符号形式回顾ELBO的推导，当然这里的推导会与CAVI等中的略有不同。

在推导ELBO前我们按照Kingma论文中的形式定义符号：

数据集$\text{D} = \{ \mathbf{x}^{i} \}_{i=1}^N$也写成$\{ \mathbf{x}^i \}$后续简化符号，x不再加粗

ELBO为：
$$
\begin{align}
\mathscr{L}(\theta,\phi;x) &= -D_{KL}(q_{\phi}(z|x)\Vert p_\theta(x,z) )\\

&=\mathbb{E}_{q_\phi(z|x)}\left[ \log\frac{p_\theta(x,z)}{q_{\phi}(z|x)} \right]\\



\end{align}
$$
现在我们来推导出ELBO：
$$
\begin{align}
D_{KL}(q_\phi(z|x) \| p_\theta(z|x)) &= \mathbb{E}_{q_\phi(z|x)} \left[ \log \frac{q_\phi(z|x)}{p_\theta(z|x)} \right] \\
&= \mathbb{E}_{q_\phi(z|x)} \left[ \log \frac{q_\phi(z|x) p_\theta(x)}{p_\theta(x,z)} \right] \\
&= D_{KL}(q_\phi(z|x) \| p_\theta(x,z)) + \mathbb{E}_{q_\phi(z|x)} [\log p_\theta(x)] \\
&= D_{KL}(q_\phi(z|x) \| p_\theta(x,z)) + \log p_\theta(x)
\end{align}
$$
整理得到：
$$
\log p_\theta(x) = \mathscr{L}(\theta, \phi; x) + D_{KL}(q_\phi(z|x) || p_\theta(z|x))
$$
由于KL散度是大于等于0的，因此有：
$$
\log p_\theta(x) \ge \mathscr{L}(\theta, \phi; x)
$$
因此当我们对ELBO最大化的时候，一边是对p的似然的marginal最大化，即最大化x的发生概率，另一方面是去挤占KL散度的空间，最小化KL散度，即减小真实后验和估计后验的差距。

## 3. Approach for Gradient 

### 1. 初衷 (The Approach)



**"Approach: differentiate w.r.t. $\phi$ and $\theta$"**

- 我们的目标没变：依然是要最大化 ELBO。
- 手段：既然 $\phi$（Encoder 参数）和 $\theta$（Decoder 参数）都是神经网络的权重，那最自然的想法当然是**直接求导（Differentiate）**，然后用梯度下降。



### 2. 问题 (The Problem)



**"Problem: these contains NN weights, so we cannot diff without input (to the NN), i.e., $z$."**

- 这是一个很痛的点。我们要对 Decoder 的 $\theta$ 求导，就需要计算 $\nabla_\theta \ln p_\theta(x|z)$。
- 但是，Decoder 的输入是 $z$。如果你不知道 $z$ 是多少，你怎么算梯度？
- $z$ 是个隐变量，我们只有它的分布 $q(z|x)$，没有它的具体值。



### 3. 初步方案 (Naive Solution)



**"Solution: Monte Carlo, i.e., Sample $z$"**

- 既然不知道 $z$，那就从 $q(z|x)$ 里**采样**一个 $z$ 出来代进去算呗！（这就是 BBVI 的思路）。



### 4. 新的难题 (New Problem)



(图中有两处 "Problem")

当你决定采样 $z$ 时，你会发现你卡住了：

- 对于 $\theta$ (Decoder)：采样 $z$ 是没问题的，因为 $\theta$ 只影响 $p(x|z)$ 的函数形状，不影响 $z$ 的采样过程。
- **对于 $\phi$ (Encoder)：麻烦大了！**
  - $z$ 是从 $q_\phi(z|x)$ 里采样出来的。
  - 采样的动作（掷骰子）本身是**不可导的**。
  - 如果你直接采样，梯度 $\nabla_\phi$ 在 $z$ 那里就断了（Gradient Blocking）。你没法告诉 $\phi$：“嘿，刚才采出来的 $z$ 不好，下次能不能采个大一点的？”



### 5. 终极解决方案 (Two Real Solutions)



幻灯片最后给出了两条路：

1. **Reparameterize (重参数化):**
   - 这就是 **VAE** 的选择。
   - 把随机性剥离出去，让梯度能流过 $\phi$。
2. **Handle prior analytically (解析处理):**
   - 这通常指利用共轭性或者其他技巧（如 SVI），但这要求模型比较简单，不能是深层神经网络。

## 4. The Reparameterization Trick

通常来说：
$$
z \sim\mathcal{N}(\mu_\phi(x), \sigma^2_\phi(x)\mathbf{I})
$$
而重参数化技巧就是先从$\mathcal{N}(\mathbf{z}|\mu=\mathbf{0},\sigma^2=I)$中采样出来一个值$\epsilon$，再计算：
$$
z = \mu_\phi(x) + \epsilon \odot \sigma_{\phi}^2(x)
$$
重参数化技巧后得到的z和直接对采样的z是完全一样的，并且这种方法对整个EF来说都是有效的。

> 为什么要用 $\odot$？
>
> 因为我们要对 $z$ 的每一个维度单独进行缩放和平移：
>
> - 对于第 1 个维度：$z_1 = \mu_1 + \epsilon_1 \cdot \sigma_1$
> - 对于第 2 个维度：$z_2 = \mu_2 + \epsilon_2 \cdot \sigma_2$
> - ...

我们记：
$$
z = g_\phi(x,\epsilon)
$$
我们先看看没有重参数化的式子，这时的梯度在期望外，在$q_\phi$下的期望阻断了$\phi$传递到梯度的计算中：
$$
\nabla_\phi \mathscr{L}(\theta, \phi,x) = \nabla_\phi \mathbb{E}_{q_\phi(z|x)}\left[ \log\frac{p_\theta(x,z)}{q_{\phi}(z|x)} \right]\\
$$
那么我们如何将重参数化技巧运用到ELBO梯度的计算中呢：
$$
\begin{align}
\nabla_\phi \mathscr{L}(\theta, \phi,x) 

&= \nabla_\phi \mathbb{E}_{q_\phi(z|x)}\left[ \log\frac{p_\theta(x,z)}{q_{\phi}(z|x)} \right]\\

&= \nabla_\phi \mathbb{E}_{\mathcal{N}(\epsilon|\mathbf{0},\mathbf{I})}\left[ \log\frac{p_\theta(x,g_\phi(x,\epsilon))}{q_{\phi}(g_\phi(x,\epsilon)|x)} \right]\\

&= \nabla_\phi \int_{\epsilon}\mathcal{N}(\epsilon|\mathbf{0},\mathbf{I})\log\frac{p_\theta(x,g_\phi(x,\epsilon))}{q_{\phi}(g_\phi(x,\epsilon)|x)} \mathrm{d}\epsilon \\

&= \int_{\epsilon}\mathcal{N}(\epsilon|\mathbf{0},\mathbf{I})\nabla_\phi\log\frac{p_\theta(x,g_\phi(x,\epsilon))}{q_{\phi}(g_\phi(x,\epsilon)|x)} \mathrm{d}\epsilon \\

&= \mathbb{E}_{\mathcal{N}(\epsilon|\mathbf{0},\mathbf{I})}\left[\nabla_\phi\log\frac{p_\theta(x,g_\phi(x,\epsilon))}{q_{\phi}(g_\phi(x,\epsilon)|x)} \right]\\
\end{align}
$$
观察最后得到的结果，因为此时的期望在最外面，我们可以采用Monte-Carlo估计方法，通过单个或多个样本估计整体：
$$
\nabla_\phi \mathscr{L}(\theta, \phi,x) \approx \frac{1}{L} \sum_{l=1}^L \nabla_\phi \log \left( \frac{p_\theta(x, z^{(l)})}{q_\phi(z^{(l)} | x)} \right),\\
\begin{align}
\text{s.t.}\quad 
&z^{(l)} = g_\phi(x, \epsilon^{(l)}),\\
&\epsilon^{(l)} \sim \mathcal{N}(0, I)
\end{align}
$$
这就是对ELBO梯度w.r.t.$\phi$的无偏估计，那么现在在解决了所有问题后，我们可以直接将其运用于算法的实现上。

（对theta的梯度计算比较简单，可以后续自己推导并理解）

## 5. Algorithm with Mini-Batches

这是Kingma在VAE论文中提供的算法：

<img src=".\Screenshot 2025-12-07 at 02.36.12.png" style="zoom:50%;" />

同样的，这里的minibatch方法的有效性是由monte-carlo估计方法保证的。

在从noise distribution$p(\epsilon)$中采样时，Kingma论文中提到，采样L个不同的epsilon计算ELBO的梯度的效果和只使用一个epsilon的效果差不多，所以在实际操作中，我们直接将上述ELBO梯度公式中的L置1。

此外，minibatch的对数证据下界等于各个数据点的对数证据下界的标量和，同时，对数据点的ELBO的标量和就等于minibatch的ELBO，再加上他们的不等关系，我们有：
$$
\log p(X^M) = \sum_{x \in X^M} \log p(x)  \ge \sum \mathcal{L}(\theta, \phi, x) = \mathcal{L}(\theta, \phi, X^M)
$$
在算法中另一个重点就是我们训练的q(z|x)是一个跨越所有数据样本的通用模型，这意味着我们拿到一个新的数据点x，以它为参数采样对应的z的时候，我们的基于神经网络的q是综合了之前训练的所有样本x的知识的，这意味着神经网络的权重 $\phi$ 存储了从所有历史数据中学到的通用规律，这也是VAE中提到的Amortized。Jens提到了这使得Minibatch能够被实际应用，原因在于：



你可能会想：“SVI 不也是用 Mini-batch 吗？为什么到了 VAE 这里，没有摊销（Amortization）就不行了？”

答案在于：**SVI 的局部步骤（Local Step）是极其简单的（因为共轭性），而 VAE 如果没有摊销，其局部步骤将变成一场计算灾难。**

作为教授，我从 **计算流（Computational Flow）** 的角度为你对比这两种情况，你就能明白为什么“没有摊销就没法做高效的 Mini-batch”。

------



### 情况 1：如果没有摊销（类似 SVI，但用于深度学习模型）



假设我们想训练一个 VAE，但我们**不训练 Encoder 网络**，而是像 SVI 那样，为每一个数据点 $x_i$ 维护独立的参数 $\phi_i$。

当我们拿到一个 Mini-batch（比如 128 张图）时，我们需要做两步：

1. **E-Step (针对这 128 张图求最优 $\phi$):**

   - 因为 VAE 的似然函数是神经网络（非共轭、非凸），我们**没有解析解**（不像 LDA 那样可以直接套公式）。

   - 我们必须对这 128 个 $\phi_i$ 进行**迭代优化（Gradient Descent）**。

   - **后果：** 这意味着在训练的**每一步（Step）**里，你都要在内部再跑几百次梯度下降，直到这 128 个 $\phi_i$ 收敛。

   - *代码大概长这样：*

     Python

     ```
     # 外层循环：训练全局参数 (Decoder)
     for batch in data_loader:
         # 内层循环：训练局部参数 (没有 Encoder，只能硬算)
         phi_local = init_randomly()
         for _ in range(100): # 必须迭代很多次！
             loss = compute_elbo(batch, phi_local, theta)
             grad_phi = compute_gradient(loss, phi_local)
             phi_local = phi_local + lr * grad_phi
     
         # 现在 phi_local 准了，才能更新 theta
         loss = compute_elbo(batch, phi_local, theta)
         loss.backward() # 更新 Decoder
     ```

2. **M-Step:** 更新全局参数 $\theta$。

**为什么这不行？**

- **太慢了！** 你的训练速度会慢 100 倍（因为内层循环）。深度学习模型本来就要训练很久，再慢 100 倍是不可接受的。
- **内存爆炸（或遗忘）：**
  - 要么你把所有 $N$ 个数据的 $\phi_i$ 都存在硬盘里（百万级参数量，读写慢）。
  - 要么你每次随机初始化（像上面代码），那就得迭代更多次才能收敛。

------



### 情况 2：有了摊销（VAE / Amortized Inference）



现在我们引入了 **推断网络 (Encoder)** $f_\psi$。

当我们拿到一个 Mini-batch（128 张图）时：

1. **E-Step (前向传播):**

   - 我们不需要迭代优化 $\phi_i$。
   - 我们直接把 $x$ 扔进 Encoder：$\phi_i = f_\psi(x_i)$。
   - **后果：** 这是一个 $O(1)$ 的操作，只是一次矩阵乘法，瞬间完成。

2. **联合更新 (Joint Update):**

   - 我们计算 Loss，然后反向传播。

   - **关键点：** 梯度同时流向了 Decoder ($\theta$) 和 Encoder ($\psi$)。

   - *代码长这样：*

     Python

     ```
     # 只有一个循环
     for batch in data_loader:
         # 瞬间完成推断
         phi_local = encoder(batch) 
     
         # 计算 Loss 并反向传播
         loss = compute_elbo(batch, phi_local, theta)
         loss.backward() 
     
         # 同时更新 Encoder 和 Decoder
         optimizer.step()
     ```

------



### 教授的总结



为什么没有这个特性（摊销），就不能用 Mini-batch？

严格来说，**是可以用的**，但是**代价大到不可通过**。

- **SVI (LDA) 能用 Mini-batch**，是因为它的 E-Step 是**解析解**（公式一算就算出来了），或者是极快收敛的凸优化，几乎不耗时。
- **深度生成模型 (VAE)** 如果没有摊销，它的 E-Step 是一个**高维非凸优化问题**。如果在每个 Mini-batch 里都要解几百个非凸优化问题，这在工程上是完全不可行的。

**摊销 (Amortization)** 的作用，就是把那个昂贵的“内层优化循环”，变成了一个廉价的“函数前向传播”。这就是让深度学习能够处理大数据的核心魔法。



## 6. Lower Variance (The other way)



## 7. Understand VAE

注意到VAE中数据的生成和标签的生成是完全解偶的，而在传统的VI中，q的公式中一般也包含了数据生成分布p(x,z)的参数，

####  架构上：确实“各过各的” (Architectural Independence)

在 VAE 中，你说它们“独立”是非常准确的。

- **$q_\phi(z|x)$ (Encoder)**：这是一个由参数 $\phi$ 定义的网络。
- **$p_\theta(x|z)$ (Decoder)**：这是一个由参数 $\theta$ 定义的网络。
- **区别**：在传统 VI（如 LDA 的变分推断）中，你更新 $q$ 的公式里往往直接包含了 $p$ 的参数（比如先验 $\alpha$）。但在 VAE 中，$\phi$ 和 $\theta$ 是**完全独立的参数集**。你可以随意更换 Encoder 的网络结构（比如从 MLP 换成 CNN），而不需要改动 Decoder。