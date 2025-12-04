# Denoising Diffusion Probabilistic Models (DDPM)

[![arXiv](https://img.shields.io/badge/arXiv-2006.11239-b31b1b.svg)](https://arxiv.org/abs/2006.11239)

Реализация Denoising Diffusion Probabilistic Models (DDPM) на PyTorch, основанная на оригинальной работе Jonathan Ho et al.. Этот проект позволяет генерировать изображения с помощью диффузионных моделей и включает инструменты для их обучения и оценки.

## 📦 Окружение и зависимости

Проект управляется с помощью `uv` - быстрого менеджера пакетов и проектов для Python.

### Установка uv

Если у вас еще не установлен `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Или через pip:

```bash
pip install uv
```

### Настройка окружения и установка зависимостей

1. **Клонируйте репозиторий и перейдите в его директорию:**

    ```bash
    git clone https://github.com/mathink-way/ddpm.git
    cd ddpm
    ```

2. **Создайте виртуальное окружение и установите зависимости:**

    ```bash
    # Создание виртуального окружения и установка всех зависимостей
    uv sync
    ```

Эта команда установит все зависимости, указанные в `pyproject.toml`, включая:

- **Основные зависимости**: `torch`, `torchvision`, `numpy`, `matplotlib`
- **Зависимости для разработки**: `pytest`, `ruff`, `mypy` и другие
- **Зависимости для работы с ноутбуками**: `jupyter`, `ipykernel`

## Запуск ноутбуков

После установки зависимостей вы можете запустить Jupyter Notebook:

```bash
uv run jupyter notebook
```

Или JupyterLab:

```bash
uv run jupyter lab
```

Весь процесс обучения реализован, написан в [`diffusion.ipynb`](diffusion.ipynb).

## Результаты

Примеры изображений, сгенерированных моделью на датасете MNIST после 250 эпох обучения:

![Результаты](samples.gif)

## Ссылки

1. **Оригинальная статья**: Ho, Jonathan, Ajay Jain, and Pieter Abbeel. "Denoising Diffusion Probabilistic Models." *arXiv preprint arXiv:2006.11239* (2020).
