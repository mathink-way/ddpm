"""
Модуль архитектуры UNet для диффузионных моделей.

Содержит реализацию остаточной UNet-архитектуры с временными эмбеддингами,
используемой для предсказания шума в диффузионных моделях.
"""

__all__ = ('UnetModel',)


import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Остаточный блок с инъекцией временных эмбеддингов.

    Реализует блок с двумя сверточными слоями, групповой нормализацией
    и добавлением проецированных временных эмбеддингов.

    Параметры:
    ----------
    in_channels : int
        Количество входных каналов.
    out_channels : int
        Количество выходных каналов.
    time_embedding_dim : int
        Размерность временных эмбеддингов.
    is_res : bool, optional
        Использовать ли остаточное соединение (по умолчанию True).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embedding_dim: int,
        is_res: bool = True,
    ) -> None:
        super().__init__()
        self.is_res = is_res
        self.same_channels = in_channels == out_channels

        # Основные сверточные слои
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.relu = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_channels)

        # Остаточное соединение (если нужно)
        if self.is_res and not self.same_channels:
            self.res_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.res_conv = nn.Identity()

        # Проекция временных эмбеддингов
        self.time_emb_proj = nn.Linear(time_embedding_dim, out_channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход остаточного блока.

        Параметры:
        ----------
        x : torch.Tensor
            Входной тензор данных.
        t_emb : torch.Tensor
            Тензор временных эмбеддингов.

        Возвращает:
        -----------
        torch.Tensor
            Выходной тензор после обработки блоком.
        """
        if self.is_res:
            residual = self.res_conv(x)
        else:
            residual = 0

        h = self.conv1(x)
        h = self.gn1(h)

        # Инъекция временных эмбеддингов
        t_emb_projected = self.time_emb_proj(t_emb)
        h = h + t_emb_projected[:, :, None, None]
        h = self.relu(h)

        h = self.conv2(h)
        h = self.gn2(h)

        if self.is_res:
            h = h + residual

        return self.relu(h)


class UnetModel(nn.Module):
    """
    U-Net архитектура для диффузионных моделей.

    Симметричная архитектура с энкодером, бутылочным горлышком и декодером.
    Поддерживает инъекцию временных эмбеддингов на каждом уровне.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embedding_dim: int,
        base_channels: int = 32,
    ) -> None:
        """
        Инициализирует U-Net архитектуру.

        Параметры:
        ----------
        in_channels : int
            Количество каналов входного изображения.
        out_channels : int
            Количество каналов выходного изображения.
        time_embedding_dim : int
            Размерность временных эмбеддингов.
        base_channels : int, optional
            Базовое количество каналов (по умолчанию 32).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_embedding_dim = time_embedding_dim
        self.base_channels = base_channels

        # Начальный слой
        self.initial_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Энкодер (downsampling)
        self.down1 = nn.Sequential(
            ResidualBlock(base_channels, base_channels, time_embedding_dim),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),  # Downsample
        )
        self.down2 = nn.Sequential(
            ResidualBlock(base_channels * 2, base_channels * 2, time_embedding_dim),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1),  # Downsample
        )

        # Бутылочное горлышко
        self.bottleneck = ResidualBlock(base_channels * 4, base_channels * 4, time_embedding_dim)

        # Декодер (upsampling)
        self.up1_upsample = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up1_resblock = ResidualBlock(base_channels * 2 + base_channels * 2, base_channels * 2, time_embedding_dim)

        self.up2_upsample = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1)
        self.up2_resblock = ResidualBlock(base_channels + base_channels, base_channels, time_embedding_dim)

        # Финальный слой
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход U-Net архитектуры.

        Параметры:
        ----------
        x : torch.Tensor
            Входной тензор данных.
        t_emb : torch.Tensor
            Тензор временных эмбеддингов.

        Возвращает:
        -----------
        torch.Tensor
            Выходной тензор (предсказанный шум или изображение).
        """
        # Начальное преобразование
        x = self.initial_conv(x)

        # Энкодер (сохраняем промежуточные значения для skip-connections)
        h1 = self.down1[0](x, t_emb)
        x = self.down1[1](h1)

        h2 = self.down2[0](x, t_emb)
        x = self.down2[1](h2)

        # Бутылочное горлышко
        x = self.bottleneck(x, t_emb)

        # Декодер с skip-connections
        x = self.up1_upsample(x)
        x = torch.cat([x, h2], dim=1)  # Skip-connection из второго уровня
        x = self.up1_resblock(x, t_emb)

        x = self.up2_upsample(x)
        x = torch.cat([x, h1], dim=1)  # Skip-connection из первого уровня
        x = self.up2_resblock(x, t_emb)

        # Финальное преобразование
        output = self.final_conv(x)

        return output
