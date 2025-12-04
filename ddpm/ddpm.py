"""
Модуль реализации DDPM (Denoising Diffusion Probabilistic Models).

Содержит основные компоненты диффузионной модели:
- Функции расписания параметра beta (шума)
- Класс параметров диффузии
- Основную модель DDPM для обучения и генерации
"""

__all__ = ('cosine_beta', 'linspace_beta', 'DiffusionParams', 'DDPM')

import math

import torch
import torch.nn as nn


def linspace_beta(beta_min: float, beta_max: float, total_steps: int, device: torch.device) -> torch.Tensor:
    """
    Линейное расписание для параметра beta.

    Создает равномерно возрастающие значения beta от beta_min до beta_max.

    Параметры:
    ----------
    beta_min : float
        Минимальное значение beta (начальная шумность).
    beta_max : float
        Максимальное значение beta (конечная шумность).
    total_steps : int
        Общее количество шагов диффузии.
    device : torch.device
        Устройство для размещения тензора.

    Возвращает:
    -----------
    torch.Tensor
        Тензор значений beta формы (total_steps,).
    """
    return torch.linspace(beta_min, beta_max, steps=total_steps, device=device)


def cosine_beta(beta_min: float, beta_max: float, total_steps: int, device: torch.device) -> torch.Tensor:
    """
    Косинусное расписание для параметра beta.

    Использует косинусную аподизацию для плавного изменения шумности.

    Параметры:
    ----------
    beta_min : float
        Минимальное значение beta.
    beta_max : float
        Максимальное значение beta.
    total_steps : int
        Общее количество шагов диффузии.
    device : torch.device
        Устройство для размещения тензора.

    Возвращает:
    -----------
    torch.Tensor
        Тензор значений beta формы (total_steps,).

    Примечания:
    -----------
    Формула: beta_t = beta_min + 0.5*(beta_max-beta_min)*(1 - cos(pi * t / (T-1)))
    """
    if total_steps <= 0:
        raise ValueError('total_steps must be > 0')
    if total_steps == 1:
        return torch.tensor([beta_max], device=device)
    t = torch.arange(0, total_steps, device=device)
    cos_term = 1.0 - torch.cos(math.pi * t / (total_steps - 1))
    return beta_min + 0.5 * (beta_max - beta_min) * cos_term


class DiffusionParams:
    """
    Класс для расчета и хранения параметров диффузионного процесса.

    Вычисляет все необходимые коэффициенты для прямого и обратного процессов
    диффузии согласно формулам из оригинальной статьи DDPM.
    """

    def __init__(self, num_timesteps: int, betas: torch.Tensor, device: torch.device):
        """
        Инициализирует параметры диффузии.

        Параметры:
        ----------
        num_timesteps : int
            Количество шагов в диффузионном процессе.
        betas : torch.Tensor
            Значения параметра beta для каждого шага.
        device : torch.device
            Устройство для вычислений.

        Инициализирует:
        ---------------
        alphas : torch.Tensor
            α_t = 1 - β_t.
        alphas_prod : torch.Tensor
            Накопленное произведение α: ̄α_t = ∏_{i=1}^{t} α_i.
        sqrt_alphas_prod : torch.Tensor
            √̄α_t.
        sqrt_one_minus_alphas_prod : torch.Tensor
            √(1 - ̄α_t).
        posterior_variance : torch.Tensor
            Дисперсия апостериорного распределения q(x_{t-1}|x_t, x_0).
        и другие вспомогательные параметры.
        """
        self.num_timesteps = num_timesteps
        self.device = device
        self.betas = betas

        self.alphas = 1.0 - self.betas
        self.alphas_prod = torch.cumprod(self.alphas, dim=0)
        self.alphas_prod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_prod[:-1]])
        self.sqrt_alphas_prod = torch.sqrt(self.alphas_prod)
        self.sqrt_one_minus_alphas_prod = torch.sqrt(1.0 - self.alphas_prod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # Параметры для апостериорного распределения (формула 7 из статьи)
        self.posterior_variance = self.betas * (1.0 - self.alphas_prod_prev) / (1.0 - self.alphas_prod)
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance.clamp(min=1e-20))

        # Коэффициенты для среднего апостериорного распределения
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_prod_prev) / (1.0 - self.alphas_prod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_prod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_prod)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        """
        Извлекает значения из тензора по индексам для батча.

        Параметры:
        ----------
        a : torch.Tensor
            Тензор значений формы [num_timesteps].
        t : torch.Tensor
            Тензор индексов формы [batch_size].
        x_shape : tuple
            Форма входного тензора x.

        Возвращает:
        -----------
        torch.Tensor
            Тензор извлеченных значений с формой, подходящей для broadcast.
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """
        Прямой диффузионный процесс (формула 4 из статьи).

        Параметры:
        ----------
        x_start : torch.Tensor
            Исходные данные x_0.
        t : torch.Tensor
            Шаги диффузии.
        noise : torch.Tensor
            Случайный гауссов шум.

        Возвращает:
        -----------
        torch.Tensor
            Зашумленные данные x_t.
        """
        sqrt_alphas_prod_t = self._extract(self.sqrt_alphas_prod, t, x_start.shape)
        sqrt_one_minus_alphas_prod_t = self._extract(self.sqrt_one_minus_alphas_prod, t, x_start.shape)

        return sqrt_alphas_prod_t * x_start + sqrt_one_minus_alphas_prod_t * noise

    def p_mean_variance(self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> tuple:
        """
        Вычисляет параметры обратного распределения p_θ(x_{t-1}|x_t).

        Параметры:
        ----------
        model_output : torch.Tensor
            Предсказанный шум моделью.
        x_t : torch.Tensor
            Данные в момент t.
        t : torch.Tensor
            Текущий шаг.

        Возвращает:
        -----------
        tuple
            (mean, variance, log_variance, pred_xstart):
            - mean: среднее апостериорного распределения
            - variance: дисперсия
            - log_variance: логарифм дисперсии
            - pred_xstart: предсказание исходных данных
        """
        sqrt_alphas_prod_t = self._extract(self.sqrt_alphas_prod, t, x_t.shape)
        sqrt_one_minus_alphas_prod_t = self._extract(self.sqrt_one_minus_alphas_prod, t, x_t.shape)

        # Предсказание x_0 (формула 15)
        pred_xstart = (x_t - sqrt_one_minus_alphas_prod_t * model_output) / sqrt_alphas_prod_t
        pred_xstart = torch.clamp(pred_xstart, -1.0, 1.0)

        # Вычисление среднего (формула 11)
        posterior_mean_coef1_t = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        posterior_mean_coef2_t = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = posterior_mean_coef1_t * pred_xstart + posterior_mean_coef2_t * x_t

        # Дисперсия
        posterior_variance_t = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped_t = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return mean, posterior_variance_t, posterior_log_variance_clipped_t, pred_xstart

    @torch.no_grad()
    def p_sample(self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Один шаг обратного процесса (сэмплирование x_{t-1} из x_t).

        Параметры:
        ----------
        model_output : torch.Tensor
            Предсказанный шум моделью.
        x_t : torch.Tensor
            Данные в момент t.
        t : torch.Tensor
            Текущий шаг.

        Возвращает:
        -----------
        torch.Tensor
            Данные в момент t-1.
        """
        mean, _, log_variance, _ = self.p_mean_variance(model_output, x_t, t)

        if t.min() > 0:
            noise = torch.randn_like(x_t)
        else:
            noise = torch.zeros_like(x_t)

        x_prev = mean + torch.exp(0.5 * log_variance) * noise
        return x_prev


class DDPM(nn.Module):
    """
    Основная модель Denoising Diffusion Probabilistic Models.

    Реализует алгоритмы обучения и генерации из оригинальной статьи DDPM.
    """

    def __init__(self, model: nn.Module, timestamp_model: nn.Module, diffusion_params: DiffusionParams) -> None:
        """
        Инициализирует модель DDPM.

        Параметры:
        ----------
        model : nn.Module
            Модель UNet для предсказания шума.
        timestamp_model : nn.Module
            Модель для создания временных эмбеддингов.
        diffusion_params : DiffusionParams
            Предвычисленные параметры диффузии.
        """
        super().__init__()
        self.model = model
        self.timestamp_model = timestamp_model
        self.diffusion_params = diffusion_params

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Прямой проход для обучения (соответствует Algorithm 1).

        Параметры:
        ----------
        x : torch.Tensor
            Исходные данные (батч изображений).

        Возвращает:
        -----------
        tuple
            (predicted_noise, noise):
            - predicted_noise: предсказанный моделью шум
            - noise: исходный шум, использованный при зашумлении
        """
        t = torch.randint(0, self.diffusion_params.num_timesteps, (x.shape[0],), device=x.device)
        noise = torch.randn_like(x)
        x_t = self.diffusion_params.q_sample(x_start=x, t=t, noise=noise)
        t_emb = self.timestamp_model(t)
        predicted_noise = self.model(x_t, t_emb)

        return predicted_noise, noise

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: int, num_channels: int, device: torch.device) -> torch.Tensor:
        """
        Генерация изображений через обратный процесс (соответствует Algorithm 2).

        Параметры:
        ----------
        num_samples : int
            Количество изображений для генерации.
        image_size : int
            Размер генерируемых изображений.
        num_channels : int
            Количество каналов в изображениях.
        device : torch.device
            Устройство для вычислений.

        Возвращает:
        -----------
        torch.Tensor
            Сгенерированные изображения в диапазоне [0, 1].
        """
        x = torch.randn(num_samples, num_channels, image_size, image_size, device=device)

        for i in reversed(range(self.diffusion_params.num_timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            t_emb = self.timestamp_model(t)
            predicted_noise = self.model(x, t_emb)
            x = self.diffusion_params.p_sample(predicted_noise, x, t)

        x = (x + 1) / 2
        return x.clamp(0, 1)
