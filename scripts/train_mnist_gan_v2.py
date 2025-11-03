import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from helper_lib.utils import set_seed, get_device
from helper_lib.data_loader import get_mnist_loaders
from helper_lib.model import get_model
from helper_lib.trainer import train_gan
from helper_lib.generator import generate_samples

def main():
    set_seed(42)
    device = get_device()
    train_loader, _ = get_mnist_loaders(batch_size=128)
    models = get_model("GAN")
    models = train_gan(models, train_loader, device=device, epochs=10, z_dim=128)
    generate_samples(models, device=device, num_samples=16, z_dim=128, show=True, save_path="samples_v2.png")

if __name__ == "__main__":
    main()
