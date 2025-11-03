import torch
import torch.nn as nn
from torch.optim import Adam

def _add_instance_noise(x, sigma: float):
    if sigma <= 0: return x
    noise = torch.randn_like(x) * sigma
    return (x + noise).clamp(-1, 1)

def train_gan(models, train_loader, device="cpu", epochs=10, z_dim=128, start_sigma=0.1):
    """
    v2 Training:
      - BCEWithLogitsLoss (D outputs logits)
      - Non-saturating generator loss
      - One-sided label smoothing for real (0.9)
      - Instance noise decays with epochs
    """
    G = models["generator"].to(device)
    D = models["discriminator"].to(device)

    bce = nn.BCEWithLogitsLoss()
    opt_G = Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    for ep in range(1, epochs + 1):
        sigma = start_sigma * (1 - ep / (epochs + 1))
        G.train(); D.train()
        for real, _ in train_loader:
            real = real.to(device).view(real.size(0), -1)

            # ----- Train D -----
            opt_D.zero_grad()
            real_t = _add_instance_noise(real, sigma)
            logits_real = D(real_t)
            lbl_real = torch.full((real.size(0), 1), 0.9, device=device)
            loss_real = bce(logits_real, lbl_real)

            z = torch.randn(real.size(0), z_dim, device=device)
            fake = G(z).detach()
            fake_t = _add_instance_noise(fake, sigma)
            logits_fake = D(fake_t)
            lbl_fake = torch.zeros((real.size(0), 1), device=device)
            loss_fake = bce(logits_fake, lbl_fake)

            loss_D = loss_real + loss_fake
            loss_D.backward()
            opt_D.step()

            # ----- Train G (non-saturating) -----
            opt_G.zero_grad()
            z = torch.randn(real.size(0), z_dim, device=device)
            fake = G(z)
            logits_fake_for_g = D(_add_instance_noise(fake, sigma))
            loss_G = bce(logits_fake_for_g, torch.ones_like(logits_fake_for_g, device=device))
            loss_G.backward()
            opt_G.step()

        print(f"[GAN v2] Epoch {ep:02d}/{epochs} | D={loss_D.item():.3f} | G={loss_G.item():.3f} | sigma={sigma:.3f}")

    return {"generator": G, "discriminator": D}
