# Adapted from: https://github.com/shinyflight/Simple-GAN-TensorFlow-2.0/blob/master/cGAN.py
# Original line (TF 2.0 RC1, GPU): #!pip install -q tensorflow-gpu==2.0.0-rc1
#
# Minimal compatibility/documentation changes for local execution:
# - Commented out pip install magic line for script execution.
# - Added matplotlib Agg backend to allow saving figures without display (CPU/headless friendly).
# - Wrapped training/plotting in functions and `if __name__ == "__main__"` so this file can be imported.
# - Added configurable epochs/output directory and saving of generated samples/loss graph.
# - Preserved original Generator/Discriminator architecture, conditioning approach, and loss logic.
# - Replaced tf.nn.leaky_relu and BN(training=tr tensor) with LeakyReLU/BN layers and removed unused `tr` input for TF 2.19/Keras 3 compatibility; training/inference mode passed explicitly via `training=`.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

batch_size = 200
epochs = 20000
z_dim = 100

# Noise for visualization
z_vis = tf.random.normal([10, z_dim])
y_vis = tf.constant(np.eye(10), dtype="float32")


def load_data():
    # Load data
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train / 255.0
    y_train = tf.one_hot(y_train, depth=10, dtype="float32")
    data_iter = iter(
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(4 * batch_size)
        .batch(batch_size)
        .repeat()
    )
    return (x_train, y_train), (x_test, y_test), data_iter


# Models
def Generator():
    # Original included a `tr` (training) bool input to control BatchNormalization via tensor.
    # Minimal TF2.19/Keras3 compatibility: remove unused `tr` input and use standard
    # model `training` argument instead, preserving architecture and conditioning on label y.
    z = tf.keras.layers.Input(shape=(z_dim,), dtype="float32")
    y = tf.keras.layers.Input(shape=(10,), dtype="float32")

    x = tf.keras.layers.concatenate([z, y])
    x = tf.keras.layers.Dense(3 * 3 * 512)(x)
    x = tf.keras.layers.Reshape((3, 3, 512))(x)

    x = tf.keras.layers.Conv2DTranspose(256, 3, 2, "valid")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2)(x)

    x = tf.keras.layers.Conv2DTranspose(128, 4, 2, "same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2)(x)

    x = tf.keras.layers.Conv2DTranspose(1, 4, 2, "same", activation="sigmoid")(x)
    out = tf.keras.layers.Reshape((28, 28))(x)

    return tf.keras.Model(inputs=[z, y], outputs=out)


def Discriminator():
    # Original included `tr` bool input for BN; removed for TF2.19/Keras3 compatibility.
    # Conditioning preserved: label Y is tiled spatially and concatenated with image X.
    # Minimal compatibility change: replace tf.reshape/tf.tile (raw TF ops on KerasTensors)
    # with Reshape+UpSampling2D layers, producing the same (batch,28,28,10) label map.
    X = tf.keras.layers.Input(shape=(28, 28), dtype="float32")
    Y = tf.keras.layers.Input(shape=(10,), dtype="float32")

    y = tf.keras.layers.Reshape((1, 1, 10))(Y)
    y = tf.keras.layers.UpSampling2D(size=(28, 28), interpolation="nearest")(y)
    x = tf.keras.layers.Reshape((28, 28, 1))(X)
    x = tf.keras.layers.concatenate([x, y])

    x = tf.keras.layers.Conv2D(128, 4, 2, "same")(x)

    x = tf.keras.layers.Conv2D(256, 4, 2, "same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2)(x)

    x = tf.keras.layers.Conv2D(512, 4, 2, "same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.2)(x)

    out = tf.keras.layers.Dense(1)(x)

    return tf.keras.Model(inputs=[X, Y], outputs=out)


# Loss functions
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def G_loss(D, x_fake, y):
    return cross_entropy(tf.ones_like(D([x_fake, y], training=True)), D([x_fake, y], training=True))


def D_loss(D, x_real, x_fake, y):
    return cross_entropy(
        tf.ones_like(D([x_real, y], training=True)), D([x_real, y], training=True)
    ) + cross_entropy(
        tf.zeros_like(D([x_fake, y], training=True)), D([x_fake, y], training=True)
    )


def save_generated_grid(G, z_vis, y_vis, path, title=None):
    images = G([z_vis, y_vis], training=False).numpy()
    plt.figure(figsize=(8, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        # Original used "* 255.0"; output is sigmoid in [0,1], so display in [0,1] for correct visualization.
        plt.imshow(images[i, :, :], cmap="gray")
        plt.axis("off")
    if title:
        plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def train(epochs_to_run=epochs, results_dir="results", models_dir="models", log_every=100):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    (x_train, _), _, data_iter = load_data()
    G = Generator()
    D = Discriminator()

    # Optimizers
    G_opt = tf.keras.optimizers.Adam(2e-4)
    D_opt = tf.keras.optimizers.Adam(2e-4)

    g_losses = []
    d_losses = []
    steps = []

    # Train
    for epoch in range(epochs_to_run):
        z_mb = tf.random.normal([batch_size, z_dim])
        x_real, y = next(data_iter)
        # Record operations
        with tf.GradientTape() as G_tape, tf.GradientTape() as D_tape:
            x_fake = G([z_mb, y], training=True)
            G_loss_curr = G_loss(D, x_fake, y)
            D_loss_curr = D_loss(D, x_real, x_fake, y)
        # Gradients
        G_grad = G_tape.gradient(G_loss_curr, G.trainable_variables)
        D_grad = D_tape.gradient(D_loss_curr, D.trainable_variables)
        # Apply gradients
        G_opt.apply_gradients(zip(G_grad, G.trainable_variables))
        D_opt.apply_gradients(zip(D_grad, D.trainable_variables))

        if (epoch + 1) % log_every == 0 or epoch == 0:
            g_val = float(G_loss_curr.numpy())
            d_val = float(D_loss_curr.numpy())
            g_losses.append(g_val)
            d_losses.append(d_val)
            steps.append(epoch + 1)
            # Print results
            print(
                "epoch: {}; G_loss: {:.6f}; D_loss: {:.6f}".format(
                    epoch + 1, g_val, d_val
                )
            )
            save_generated_grid(
                G,
                z_vis,
                y_vis,
                os.path.join(results_dir, f"generated_epoch_{epoch+1:05d}.png"),
                title=f"Epoch {epoch+1}",
            )

    # Final required outputs
    save_generated_grid(
        G, z_vis, y_vis, os.path.join(results_dir, "generated_images.png"), title="Generated Images"
    )

    # Generate digits 0-9 explicitly by label
    labels_0_9 = tf.one_hot(tf.range(10), depth=10, dtype="float32")
    save_generated_grid(
        G,
        z_vis,
        labels_0_9,
        os.path.join(results_dir, "generated_digits_0_9.png"),
        title="Generated Digits 0-9 (conditioned)",
    )

    # Save a sample of original MNIST images
    plt.figure(figsize=(8, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.axis("off")
    plt.suptitle("Original MNIST Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "original_mnist.png"))
    plt.close()

    # Loss graph
    if steps:
        plt.figure(figsize=(8, 5))
        plt.plot(steps, g_losses, label="Generator Loss")
        plt.plot(steps, d_losses, label="Discriminator Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Generator and Discriminator Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "loss_graph.png"))
        plt.close()

    # Save models
    G.save(os.path.join(models_dir, "generator.keras"))
    D.save(os.path.join(models_dir, "discriminator.keras"))

    return {
        "generator": G,
        "discriminator": D,
        "steps": steps,
        "g_losses": g_losses,
        "d_losses": d_losses,
    }


if __name__ == "__main__":
    train()
