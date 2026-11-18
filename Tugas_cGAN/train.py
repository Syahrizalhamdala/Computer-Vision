import argparse
import os

# Force CPU-only execution if desired by hiding GPUs (safe on Mac without NVIDIA CUDA GPU).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from cGAN import train


def parse_args():
    parser = argparse.ArgumentParser(description="Train Conditional GAN (cGAN) on MNIST")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of training epochs/steps (default: 1000)")
    parser.add_argument("--log-every", type=int, default=100, help="Logging and sample-save interval (default: 100)")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory for generated images and graphs")
    parser.add_argument("--models-dir", type=str, default="models", help="Directory for saved models")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        f"Starting cGAN training: epochs={args.epochs}, log_every={args.log_every}, "
        f"results_dir={args.results_dir}, models_dir={args.models_dir}"
    )
    train(
        epochs_to_run=args.epochs,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        log_every=args.log_every,
    )
    print("Training selesai. Hasil disimpan di folder results/ dan models/.")
