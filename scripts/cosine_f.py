"""Plot f(t), the squared-cosine curve behind the cosine noise schedule."""
import math
import os

import matplotlib.pyplot as plt
import torch


def f(t, T, s=0.008):
    """Squared-cosine curve used to build alpha_bar in the cosine schedule.

    f(t) = cos^2( (t/T + s) / (1 + s) * pi/2 )

    Args:
        t (torch.Tensor): timestep indices, 0..T
        T (int): number of diffusion steps
        s (float): small offset so the first betas aren't ~0. Default 0.008

    Returns:
        torch.Tensor: f(t), same shape as t. Goes from ~1 at t=0 to 0 at t=T
    """
    return torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2


if __name__ == "__main__":
    T = 100
    t = torch.arange(T + 1, dtype=torch.float64)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(10, 4))

    # left: whole curve, right: zoom on the first few steps where s matters
    for ax in (ax_full, ax_zoom):
        ax.plot(t, f(t, T, s=0.0), linewidth=2, label="s = 0")
        ax.plot(t, f(t, T, s=0.008), linewidth=2, label="s = 0.008")
        ax.set_xlabel("t")
        ax.set_ylabel("f(t)")
        ax.grid(alpha=0.3)

    ax_full.set_title(f"f(t), T={T}")
    ax_zoom.set_title("zoom: first 5 steps")
    ax_zoom.set_xlim(0, 5)
    ax_zoom.set_ylim(0.99, 1.0005)
    ax_full.legend()

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/cosine_f.png")

    # alpha_bar_t = f(t) / f(0), so it starts at exactly 1
    f_t = f(t, T, s=0.008)
    alpha_bar = f_t / f_t[0]

    plt.figure(figsize=(5, 4))
    plt.plot(t, alpha_bar, linewidth=2)
    plt.xlabel("t")
    plt.ylabel("alpha_bar_t")
    plt.title(f"alpha_bar_t = f(t) / f(0), T={T}, s=0.008")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/cosine_alpha_bar.png")
