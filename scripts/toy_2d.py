"""Phase 3 check: learn a 2D toy distribution with two clusters.

Done when samples land on both clusters, not in between.
Points are (B, 2) instead of (B, 16, 2). Gaussian_Diffusion only uses
x_t.ndim, so it works on either shape.

Run from the repo root:
    python scripts/toy_2d.py
"""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from diffusion import Gaussian_Diffusion


def two_clusters(n, std=0.05):
    """Half the points around (-0.5, -0.5), half around (0.5, 0.5).

    Returns:
        torch.Tensor: (n, 2)
    """
    centers = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
    which = torch.randint(0, 2, (n,))  # (n,) 0 or 1, which cluster each point is in
    return centers[which] + std * torch.randn(n, 2)


class ToyMLP(nn.Module):
    """eps_theta for 2D points: model(x_t, t) -> eps_hat.

    Predicts the noise that was added to a point. The step t is scaled to
    [0, 1) and given to the network as a third input, so it knows how
    noisy x_t is.

        x_t      (B, 2)
        t        (B,)    long, 0..T-1  ->  t / T as a float, (B, 1)
        concat   (B, 3)
        net      (B, 3) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> (B, 2)

    Args:
        timesteps (int): number of diffusion steps T, used to scale t
        hidden (int): width of the hidden layers. Default 128
    """
    def __init__(self, timesteps, hidden=128):
        super().__init__()
        self.timesteps = timesteps
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t, t):
        """
        Args:
            x_t (torch.Tensor): (B, 2) noisy points
            t (torch.Tensor): (B,) long step indices

        Returns:
            torch.Tensor: (B, 2) predicted noise eps_hat
        """
        # (B,) long -> (B, 1) float in [0, 1)
        t = t.float().unsqueeze(1) / self.timesteps
        x = torch.cat([x_t, t], dim=1)  # (B, 3)
        return self.net(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    T = 100

    steps = 3000
    batch_size = 256

    data = two_clusters(5000)  # (5000, 2)
    model = ToyMLP(T)
    diffusion = Gaussian_Diffusion(model, timesteps=T)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # train: pick a random batch of clean points, noise them, predict the noise
    for step in range(steps):
        idx = torch.randint(0, len(data), (batch_size,))
        batch = data[idx]  # (256, 2)

        loss = diffusion.loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 500 == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")

    # sample: start from pure noise and run the reverse chain back to x_0
    samples = diffusion.sample((1000, 2))  # (1000, 2)

    # the check: samples should sit on both clusters, not between them
    left = (samples[:, 0] < 0).float().mean().item()
    print(f"fraction of samples in the left cluster: {left:.2f}  (want about 0.5)")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    axes[0].scatter(data[:1000, 0], data[:1000, 1], s=3)
    axes[0].set_title("data")
    axes[1].scatter(samples[:, 0], samples[:, 1], s=3, color="tab:orange")
    axes[1].set_title("samples")
    for ax in axes:
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
    plt.savefig("results/toy_2d.png", dpi=150)
    print("saved results/toy_2d.png")
