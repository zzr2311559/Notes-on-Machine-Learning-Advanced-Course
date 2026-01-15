import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt

# --- Seed for Reproducibility ---
torch.manual_seed(0)


# --- Device Configuration ---
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


DEVICE = get_device()
print(f"Running on device: {DEVICE}")

# --- Hyperparameters ---
PRIOR_MU = 0.0
PRIOR_SIGMA = 1.0
N_TRAIN = 1000
BATCH_SIZE = 256
NUM_EPOCHS = 2500
LEARNING_RATE = 0.002
TARGET_KL_WEIGHT = 0.1


# --- Bayesian Layer (Unchanged) ---
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.w_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.b_mu = nn.Parameter(torch.Tensor(out_features))
        self.w_rho = nn.Parameter(torch.Tensor(out_features, in_features))
        self.b_rho = nn.Parameter(torch.Tensor(out_features))

        self.reset_parameters()
        self.prior_mu = PRIOR_MU
        self.prior_sigma = PRIOR_SIGMA

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.w_mu, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w_mu)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.b_mu, -bound, bound)
        initial_rho = math.log(math.expm1(0.05))
        nn.init.constant_(self.w_rho, initial_rho)
        nn.init.constant_(self.b_rho, initial_rho)

    def forward(self, x, sample=True):
        w_sigma = torch.log(1 + torch.exp(self.w_rho))
        b_sigma = torch.log(1 + torch.exp(self.b_rho))

        if self.training or sample:
            w_eps = torch.randn_like(self.w_mu)
            b_eps = torch.randn_like(self.b_mu)
            weight = self.w_mu + w_sigma * w_eps
            bias = self.b_mu + b_sigma * b_eps
        else:
            weight = self.w_mu
            bias = self.b_mu

        output = F.linear(x, weight, bias)
        kl_loss = self._kl_divergence(self.w_mu, w_sigma, self.w_rho) + \
                  self._kl_divergence(self.b_mu, b_sigma, self.b_rho)
        return output, kl_loss

    def _kl_divergence(self, mu, sigma, rho):
        term1 = 2 * (math.log(self.prior_sigma) - torch.log(sigma))
        term2 = (sigma.pow(2) + (mu - self.prior_mu).pow(2)) / self.prior_sigma ** 2
        term3 = -1
        return 0.5 * (term1 + term2 + term3).sum()


# --- MODIFIED: BNN with Aleatoric Output ---
class BNN_Aleatoric(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = BayesianLinear(input_size, hidden_size)
        self.layer2 = BayesianLinear(hidden_size, hidden_size)

        # Output size is now 2: [Mean, Log_Variance]
        self.layer_out = BayesianLinear(hidden_size, 2)

    def forward(self, x, sample=True):
        kl_sum = 0
        x, kl = self.layer1(x, sample)
        x = F.relu(x)
        kl_sum += kl

        x, kl = self.layer2(x, sample)
        x = F.relu(x)
        kl_sum += kl

        # Raw output contains both mu and rho (for aleatoric sigma)
        out, kl = self.layer_out(x, sample)
        kl_sum += kl

        # Split output: index 0 is Mean, index 1 is Aleatoric control
        pred_mu = out[:, 0].unsqueeze(1)
        pred_rho = out[:, 1].unsqueeze(1)

        # Convert rho to sigma (ensure positive) using Softplus
        pred_sigma = F.softplus(pred_rho) + 1e-6  # Adding epsilon for stability

        return pred_mu, pred_sigma, kl_sum


# --- Helper: Generate Data ---
def generate_data(n_samples=N_TRAIN):
    X = torch.rand(n_samples, 1) * 10.0
    # Add heteroscedastic noise (noise varies with X) to test aleatoric capture
    noise_scale = 0.1 + 0.05 * X  # Noise gets louder as X increases
    y = torch.sin(X) + noise_scale * torch.randn(n_samples, 1)
    return X, y


# --- MODIFIED: Training Loop with Gaussian NLL ---
def train_bnn(model, X_train, y_train, device, X_mean, X_std):
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    print("Starting training with Aleatoric Uncertainty...")

    for epoch in range(NUM_EPOCHS):
        anneal_steps = 1000
        kl_weight = TARGET_KL_WEIGHT * min(1.0, epoch / anneal_steps)

        epoch_nll = 0
        epoch_kl = 0

        for batch_idx, (X_batch, y_batch) in enumerate(loader):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            X_batch_norm = (X_batch - X_mean) / X_std

            optimizer.zero_grad()

            # Forward pass returns mu and sigma
            pred_mu, pred_sigma, kl_sum = model(X_batch_norm)

            # Loss: Negative Log Likelihood of Gaussian
            # NLL = log(sigma) + 0.5 * log(2pi) + (y-mu)^2 / (2*sigma^2)
            nll_loss = F.gaussian_nll_loss(pred_mu, y_batch, pred_sigma.pow(2), reduction='sum')

            kl_scaling_factor = BATCH_SIZE / N_TRAIN
            loss = nll_loss + kl_sum * kl_scaling_factor * kl_weight

            loss.backward()
            optimizer.step()

            epoch_nll += nll_loss.item()
            epoch_kl += kl_sum.item()

        if (epoch + 1) % 500 == 0:
            avg_nll = epoch_nll / len(loader)
            avg_kl = epoch_kl / len(loader)
            print(f"Epoch {epoch + 1} | NLL: {avg_nll:.2f} | KL: {avg_kl:.2f}")


# --- MODIFIED: Prediction with Uncertainty Decomposition ---
def predict_bnn(model, X_test, device, X_mean, X_std, n_samples=100):
    model.eval()
    X_test = X_test.to(device)
    X_test_norm = (X_test - X_mean) / X_std

    mus = []
    sigmas = []

    with torch.no_grad():
        for _ in range(n_samples):
            mu, sigma, _ = model(X_test_norm, sample=True)
            mus.append(mu)
            sigmas.append(sigma)

    # Shape: [n_samples, n_test_points, 1]
    mus = torch.stack(mus)
    sigmas = torch.stack(sigmas)

    # 1. Predictive Mean
    mean_prediction = mus.mean(dim=0).cpu()

    # 2. Aleatoric Uncertainty (Data Noise)
    # Average of the variances predicted by the network
    aleatoric_variance = (sigmas.pow(2)).mean(dim=0).cpu()

    # 3. Epistemic Uncertainty (Model Ignorance)
    # Variance of the means predicted by the network
    epistemic_variance = mus.var(dim=0).cpu()

    # 4. Total Uncertainty
    total_std = torch.sqrt(aleatoric_variance + epistemic_variance)

    return mean_prediction, total_std, torch.sqrt(aleatoric_variance), torch.sqrt(epistemic_variance)


# --- Main ---
if __name__ == "__main__":
    X_train, y_train = generate_data()
    X_MEAN = X_train.mean().to(DEVICE)
    X_STD = X_train.std().to(DEVICE)

    bnn_model = BNN_Aleatoric(1, 200, 1).to(DEVICE)
    train_bnn(bnn_model, X_train, y_train, DEVICE, X_MEAN, X_STD)

    X_test = torch.linspace(0, 10, 200).unsqueeze(1)
    mu_pred, total_std, aleatoric_std, epistemic_std = predict_bnn(bnn_model, X_test, DEVICE, X_MEAN, X_STD)

    # Visualization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    X_test_np = X_test.cpu().numpy()
    mu_np = mu_pred.squeeze().numpy()
    std_total_np = total_std.squeeze().numpy()
    std_aleatoric_np = aleatoric_std.squeeze().numpy()
    std_epistemic_np = epistemic_std.squeeze().numpy()

    # Plot 1: Prediction + Total Confidence
    ax1.plot(X_test_np, mu_np, color='red', label='Predictive Mean')
    ax1.fill_between(X_test_np.squeeze(), mu_np - 2 * std_total_np, mu_np + 2 * std_total_np, color='red', alpha=0.2,
                     label='Total Uncertainty (2$\sigma$)')
    ax1.scatter(X_train.numpy(), y_train.numpy(), s=5, alpha=0.5, color='blue')
    ax1.set_title("BNN Prediction with Heteroscedastic Aleatoric Uncertainty")
    ax1.legend()

    # Plot 2: Decomposition of Uncertainty
    ax2.plot(X_test_np, std_aleatoric_np, label='Aleatoric (Data Noise)', color='green')
    ax2.plot(X_test_np, std_epistemic_np, label='Epistemic (Model Uncertainty)', color='orange')
    ax2.set_title("Uncertainty Decomposition")
    ax2.set_xlabel("Input X")
    ax2.legend()

    plt.show()