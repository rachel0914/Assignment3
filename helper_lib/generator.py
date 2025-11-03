import math
import torch

@torch.no_grad()
def generate_samples(models, device="cpu", num_samples=16, z_dim=128, show=False, save_path=None):
    """
    Returns a [N,1,28,28] tensor in [-1,1]. Optional quick visualization/saving.
    """
    G = models["generator"].to(device).eval()
    z = torch.randn(num_samples, z_dim, device=device)
    imgs = G(z).view(num_samples, 1, 28, 28)

    if show or save_path:
        try:
            import matplotlib.pyplot as plt
            cols = min(8, num_samples); rows = math.ceil(num_samples / cols)
            fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
            axes = axes.flatten() if isinstance(axes, (list, tuple)) else [axes]
            for i, ax in enumerate(axes):
                ax.axis("off")
                if i < num_samples:
                    ax.imshow(((imgs[i].cpu().squeeze()+1)/2).clamp(0,1), cmap="gray")
            plt.tight_layout()
            if save_path: plt.savefig(save_path, dpi=150)
            if show: plt.show()
            plt.close(fig)
        except Exception:
            pass

    return imgs
