"""
Модуль для создания временных эмбеддингов в архитектуре DDPM.

Содержит модель для преобразования временных меток в векторные представления,
используемые для информирования модели о текущем шаге диффузионного процесса.
"""

__all__ = ('TimestampEmbeddingModel',)

import torch
import torch.nn as nn


class TimestampEmbeddingModel(nn.Module):
    """
    Модель для преобразования скалярных временных меток в векторные эмбеддинги.

    Принимает на вход тензор временных шагов t и преобразует его в
    эмбеддинги размерности `embedding_dim` через два линейных слоя
    с активацией SiLU между ними.

    Параметры:
    ----------
    num_timesteps : int
        Общее количество шагов в диффузионном процессе (используется только
        для информации, не влияет на архитектуру).
    embedding_dim : int
        Размерность выходного эмбеддинга.

    Атрибуты:
    ---------
    layers : nn.Sequential
        Последовательность слоев для преобразования временных меток.
    """

    def __init__(self, num_timesteps: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps
        self.layers = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, embedding_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Преобразует временные метки в эмбеддинги.

        Параметры:
        ----------
        t : torch.Tensor
            Тензор временных меток формы (batch_size,) или (batch_size, 1).
            Значения должны быть в диапазоне [0, num_timesteps).

        Возвращает:
        -----------
        torch.Tensor
            Эмбеддинги временных меток формы (batch_size, embedding_dim).
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        return self.layers(t.to(dtype=torch.float32))
