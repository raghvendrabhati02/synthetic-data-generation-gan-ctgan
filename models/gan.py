import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Generator(nn.Module):
    def __init__(self, latent_dim: int, data_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, data_dim),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, data_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, 256), nn.LeakyReLU(0.2),
            nn.Dropout(0.2), nn.Linear(256, 128), nn.LeakyReLU(0.2),
            nn.Dropout(0.2), nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class TabularGAN:
    latent_dim: int = 32
    epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 1e-4

    def fit(self, df: pd.DataFrame, epochs: int | None = None):
        values = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
        if values.shape[1] == 0:
            raise ValueError("The custom GAN requires at least one numeric column")

        self.columns = list(df.select_dtypes(include=[np.number]).columns)
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        scaled = (values - self.mean) / self.std

        data = TensorDataset(torch.from_numpy(scaled.astype(np.float32)))
        loader = DataLoader(data, batch_size=min(self.batch_size, len(data)), shuffle=True)
        self.generator = Generator(self.latent_dim, scaled.shape[1])
        self.discriminator = Discriminator(scaled.shape[1])

        g_optimizer = torch.optim.Adam(self.generator.parameters(), lr=self.learning_rate, betas=(0.5, 0.9))
        d_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=self.learning_rate, betas=(0.5, 0.9))
        criterion = nn.BCEWithLogitsLoss()

        actual_epochs = epochs or self.epochs
        self.generator.train()
        self.discriminator.train()
        for _ in range(actual_epochs):
            for (real,) in loader:
                current = real.size(0)
                real_labels = torch.ones(current, 1)
                fake_labels = torch.zeros(current, 1)

                d_optimizer.zero_grad()
                real_output = self.discriminator(real)
                z = torch.randn(current, self.latent_dim)
                fake = self.generator(z).detach()
                fake_output = self.discriminator(fake)
                d_loss = criterion(real_output, real_labels) + criterion(fake_output, fake_labels)
                d_loss.backward()
                d_optimizer.step()

                g_optimizer.zero_grad()
                z = torch.randn(current, self.latent_dim)
                fake = self.generator(z)
                g_loss = criterion(self.discriminator(fake), real_labels)
                g_loss.backward()
                g_optimizer.step()
        self.generator.eval()
        self.discriminator.eval()
        return self

    def sample(self, n_samples: int) -> pd.DataFrame:
        if not hasattr(self, "generator"):
            raise RuntimeError("The GAN has not been trained")
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim)
            scaled = self.generator(z).numpy()
        values = scaled * self.std + self.mean
        return pd.DataFrame(values, columns=self.columns)


def train_custom_gan(df: pd.DataFrame, epochs: int = 200, force_retrain: bool = False):
    model_path = "saved_models/custom_gan.pkl"
    if os.path.exists(model_path) and not force_retrain:
        with open(model_path, "rb") as f:
            return pickle.load(f)
    model = TabularGAN(epochs=epochs).fit(df)
    os.makedirs("saved_models", exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    return model


def generate_custom_gan(model, n_samples: int = 1000):
    return model.sample(n_samples)
