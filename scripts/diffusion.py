"""Diffusion core for action chunks.

Cosine noise schedule, forward noising, noise-prediction loss and reverse sampler.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_betas(timesteps, s=0.008, max_beta=0.999):
    """Betas for the cosine schedule (Nichol & Dhariwal, 2021).

    alpha_bar_t = f(t) / f(0), then beta_t = 1 - alpha_bar_t / alpha_bar_{t-1},
    clipped at max_beta so the last step isn't exactly 1.

    Args:
        timesteps (int): number of diffusion steps T
        s (float): small offset so the first betas aren't ~0. Default 0.008
        max_beta (float): upper clip on beta. Default 0.999

    Returns:
        torch.Tensor: (T,) float64 betas
    """
    t =torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f/ f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=max_beta)


class Gaussian_Diffusion(nn.Module):
    """Discrete-time DDPM over action chunks: cosine schedule, forward
    noising, loss and reverse sampler.

    Schedule constants are computed once in float64 from cosine_betas and
    stored as float32 buffers, so .to(device) moves them with the module.
    Action chunks x_0 are (B, 16, 2), normalized to [-1, 1].

        q_sample:            draw x_t ~ q(x_t | x_0)
        predict_x0_from_eps: x_0_hat from x_t and the predicted noise
        q_posterior:         mean/variance of q(x_{t-1} | x_t, x_0)
        p_mean_variance:     mean/variance of p_theta(x_{t-1} | x_t)
        p_sample:            one reverse step x_t -> x_{t-1}
        sample:              full reverse chain x_T -> x_0
        loss:                noise-prediction MSE for a batch of chunks

    Args:
        model (nn.Module): eps_theta network; model(x_t, t) -> predicted
            noise, same shape as x_t. t is a (B,) long tensor of step indices
        timesteps (int): number of diffusion steps T. Default 100
    """
    def __init__(self, model: nn.Module, timesteps: int = 100):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        betas = cosine_betas(timesteps)

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        # alpha_bar_{t-1}, with alpha_bar_0 = 1
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])

        def buf(name, tensor):
            self.register_buffer(name, tensor.float())

        buf("betas", betas)

        # forward: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        buf("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        buf("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))

        # x_0_hat = sqrt(1/alpha_bar_t) * x_t - sqrt(1/alpha_bar_t - 1) * eps_hat
        buf("sqrt_recip_alpha_bar", torch.sqrt(1.0 / alpha_bar))
        buf("sqrt_recip_alpha_bar_minus_one", torch.sqrt(1.0 / alpha_bar - 1.0))

        # posterior q(x_{t-1} | x_t, x_0)
        buf("posterior_mean_coef1", torch.sqrt(alpha_bar_prev) * betas / (1.0 - alpha_bar))
        buf("posterior_mean_coef2", torch.sqrt(alphas) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
        buf("posterior_variance", betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))


    def _extract(self, consts, t, ndim):
        """Pick consts[t] for each example and reshape it to broadcast.

        Args:
            consts (torch.Tensor): (timesteps,) one schedule constant per step,
                e.g. self.sqrt_alpha_bar
            t (torch.Tensor): (B,) long step indices, one per example
            ndim (int): rank of the tensor the result multiplies,
                e.g. 3 for (B, 16, 2)

        Returns:
            torch.Tensor: (B, 1, ..., 1), ndim dims in total

        Example, in q_sample with a batch of 4 action chunks:
            consts = self.sqrt_alpha_bar               (100,)
            t      = tensor([3, 50, 99, 0])            (4,)
            x_0                                        (4, 16, 2)
                                                        │  │   └─ cursor x, y
                                                        │  └──── 16 actions, steps t..t+15
                                                        └──────── batch of 4 chunks

            consts[t]                -> (4,)           one value per example
            .view(-1, 1, 1)          -> (4, 1, 1)      ndim = 3, so two 1s
            (4, 1, 1) * (4, 16, 2)   -> (4, 16, 2)     each chunk scaled by its own value
        """
        return consts[t].view(-1, *([1] * (ndim - 1)))

    def q_sample(self, x_0, t, eps):
        """Draws x_t ~ q(x_t | x_0)
        
        x_t =  sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * eps

        Args:
            x_0 (torch.Tensor): (B, 16, 2) clean action chunks in [-1, 1]
                        t (torch.Tensor): (B,) long step indices in [0, T)
                        eps (torch.Tensor): (B, 16, 2) standard normal noise
            
                    Returns:
                        torch.Tensor: (B, 16, 2) noised chunks x_t
        """

        return (self._extract(self.sqrt_alpha_bar, t, x_0.ndim) * x_0
                + self._extract(self.sqrt_one_minus_alpha_bar, t, x_0.ndim) * eps)

    def loss(self, x_0):
        """Noise-prediction loss for one batch of clean chunks
        
        Samples t~ Uniform(0...T-1) and eps ~ N(0, I) per example.
        Noises x_0 with q_sample, and returns the MSE between eps and the model's
        guess.
        
        Args:
            x_0 (torch.Tensor): (B, 16, 2) clean action chunks in [-1, 1]

        Returns:
            torch.Tensor: scalar loss
        """
        b = x_0.shape[0]
        t =  torch.randint(0, self.timesteps, (b,), device=x_0.device)
        eps = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, eps)
        eps_hat = self.model(x_t, t)
        return F.mse_loss(eps_hat, eps)

    #sampler 
    def predict_x0_from_eps(self, x_t, t, eps_hat):
        """Solves the forward equation for x_0, using predicted noise.

        x_0_hat = sqrt(1/alpha_bar_t) * x_t - sqrt(1/alpha_bar_t - 1) * eps_hat

        Args:
            x_t (torch.Tensor): (B, 16, 2) noised chunks
            t (torch.Tensor): (B,) long step indices
            eps_hat (torch.Tensor): (B, 16, 2) predicted noise

        Returns:
            torch.Tensor: (B, 16, 2) estimate of the clean chunks
        """
        return (self._extract(self.sqrt_recip_alpha_bar, t, x_t.ndim) * x_t
                - self._extract(self.sqrt_recip_alpha_bar_minus_one, t, x_t.ndim) * eps_hat)
    
    # no learning
    # uses schedules buffers and doesn't call model
    def q_posterior(self, x_0, x_t, t):
        """Mean and variance of q(x_{t-1} | x_t, x_0).

        mean = coef1_t * x_0 + coef2_t * x_t
        variance = beta_tilde_t

        Exact when x_0 is the true clean chunk. In sampling there is no true
        x_0, so x_0_hat from predict_x0_from_eps goes in instead.

        Args:
            x_0 (torch.Tensor): (B, 16, 2) clean chunks (x_0_hat in sampling)
            x_t (torch.Tensor): (B, 16, 2) noised chunks
            t (torch.Tensor): (B,) long step indices

        Returns:
            tuple[torch.Tensor, torch.Tensor]: mean (B, 16, 2), variance (B, 1, 1)
        """
        mean = (self._extract(self.posterior_mean_coef1, t, x_t.ndim) * x_0
            + self._extract(self.posterior_mean_coef2, t, x_t.ndim) * x_t)
        variance = self._extract(self.posterior_variance, t, x_t.ndim)
        return mean, variance

    def p_mean_variance(self, x_t, t, clip_x0=True):
        """Mean and variance of p_theta(x_{t-1} | x_t), the learned reverse step.

        True reverse step q(x_{t-1} | x_t) unknown, q(x_{t-1} | x_t, x_0)
        has a closed form. Use model's estimate of x_0 for q_posterior in
        place of the real one:

            x_t -> model -> eps_hat -> predict_x0_from_eps -> x_0_hat -> q_posterior

        Only the mean depends on the model; the variance is the fixed posterior
        variance beta_tilde_t. See diffusion_core.md, Reverse step.

        Args:
            x_t (torch.Tensor): (B, 16, 2) current state of the reverse chain
            t (torch.Tensor): (B,) long step indices
            clip_x0 (bool): clamp x_0_hat to [-1, 1], where the data lives. At large t
                the factor on eps_hat is huge (about 2029 at the last step with
                T = 100), so small errors in eps_hat throw x_0_hat far outside
                that range. Default True

        Returns:
            tuple[torch.Tensor, torch.Tensor]: mean (B, 16, 2), variance (B, 1, 1)
        """
        eps_hat = self.model(x_t, t)
        x_0_hat = self.predict_x0_from_eps(x_t, t, eps_hat)
        if clip_x0:
            x_0_hat = x_0_hat.clamp(-1.0, 1.0)

        return self.q_posterior(x_0_hat, x_t, t)

    @torch.no_grad()
    def p_sample(self, x_t, t):
        """One reverse step, x_t -> x_{t-1}
        
        x_{t-1} = mean + sqrt(variance) * z, z ~ N(0, I).
        No noise added at t=0, last step returns the mean.

        x_t is a noisy action chunk: a guess at the next 16 actions at noise level t.

            x_t   (B, 16, 2)
                   │   │   └── one action = (x, y) target for the pusher cursor, in [-1, 1]
                   │   └────── 16 actions in a row, frames k..k+15 of the plan
                   └────────── B chunks, each with its own step t[b]

        Here t is the diffusion step (how noisy), not the episode frame from
        dataset.py. The 16 rows are the time axis inside the chunk.

        Args:
            x_t (torch.Tensor): (B, 16, 2) noisy action chunks, current state of the reverse chain
            t (torch.Tensor): (B, ) long step indices

        Returns: 
            torch.Tensor: (B, 16, 2) x_{t-1}
            
        """
        mean, variance = self.p_mean_variance(x_t, t, clip_x0=True)
        z = torch.randn_like(x_t)
        # nonzero turns the noise off for chunks already at t = 0, so the last step returns the mean.
        # t > 0               (B,)        bool, True where noise should be added
        # .float()            (B,)        1.0 or 0.0
        # .view(-1, 1, 1)     (B, 1, 1)   one value per chunk, broadcasts over 16 actions and x, y
        # *([1] * (ndim-1)) writes the 1s for any ndim, so for (B, 16, 2) it's .view(-1, 1, 1)
        nonzero = (t>0).float().view(-1, *([1] * (x_t.ndim - 1)))
        return mean + nonzero * torch.sqrt(variance) * z

    @torch.no_grad()
    def sample(self, shape):
        """Full reverse chain from pure noise x_T down to x_0.

            x_T ~ N(0, I) -> p_sample(t = T-1) -> ... -> p_sample(t = 0) -> x_0

        Args:
            shape (tuple): output shape, e.g. (B, 16, 2)

        Returns:
            torch.Tensor: (B, 16, 2) action chunks, roughly in [-1, 1]
        """
        device = self.betas.device
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            # same step for every chunk in the batch
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t)
        return x