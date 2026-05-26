import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import numpy as np


class Config:
    # Данные
    num_classes = 4  # Фон + 3 патологии
    input_channels = 3
    # ИСПРАВЛЕНО: Сохраняем пропорции оригинала (896x684) при обучении
    image_size = (512, 672)  # (высота, ширина) - сохраняем соотношение сторон
    original_size = (684, 896)  # Реальный размер (высота, ширина)

    # ИСПРАВЛЕНО: Правильные цвета патологий (RGB)
    pathology_colors = {
        'lipodystrophy': {'rgb': (51, 221, 255), 'class_id': 1},  # Голубоватый
        'infiltration': {'rgb': (250, 50, 83), 'class_id': 2},  # Розовато-красный
        'fibrosis': {'rgb': (102, 255, 102), 'class_id': 3}  # Светло-зеленый
    }

    # Имена классов
    class_names = {
        0: 'Фон',
        1: 'Липодистрофия',
        2: 'Инфильтрация',
        3: 'Фиброз'
    }

    # 🔥 ИСПРАВЛЕНО: Оптимизированные гиперпараметры для маленького датасета
    # Полу-контролируемое обучение
    supervised_batch_size = 2  # Уменьшаем для стабильности
    unsupervised_batch_size = 2

    # Обучение
    batch_size = 2  # Уменьшаем batch size для стабильности
    epochs = 200  # Увеличиваем количество эпох для маленького датасета
    lr = 1e-4  # Уменьшаем learning rate для стабильности
    warm_up_epochs = 20  # Увеличиваем warmup

    # ДОБАВЛЕН weight_decay
    weight_decay = 1e-4  # L2 регуляризация для AdamW

    # 🔥 ДОБАВЛЕНО: Новые параметры для улучшения обучения
    gradient_accumulation_steps = 2  # Для эмуляции большего batch size
    use_mixed_precision = True  # Использовать mixed precision training
    label_smoothing = 0.1  # Label smoothing для регуляризации

    # Loss weights
    supervised_loss_weight = 1.0
    unsupervised_loss_weight = 0.7  # Увеличиваем
    boundary_loss_weight = 0.2  # Добавляем boundary loss

    # Пути
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_root, 'data')
    checkpoint_path = os.path.join(project_root, 'checkpoints')
    results_path = os.path.join(project_root, 'results')
    separate_masks_path = os.path.join(project_root, 'separate_masks')

    # Новые пути для partial масок
    train_sup_partial_path = os.path.join(data_path, 'train_sup_partial')

    # Создание директорий
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(results_path, exist_ok=True)
    os.makedirs(separate_masks_path, exist_ok=True)
    os.makedirs(train_sup_partial_path, exist_ok=True)

    # Устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Модель
    model_name = 'unet'

    # 🔥 ИСПРАВЛЕНО: Оптимизированные аугментации для обучения с FIXED размером
    train_supervised_transforms = A.Compose([
        A.Resize(height=512, width=672),  # 🔥 ВСЕГДА применяем
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=0.3),
            A.MedianBlur(blur_limit=3, p=0.3),
            A.GaussianBlur(blur_limit=3, p=0.3),
        ], p=0.5),
        A.OneOf([
            A.Affine(translate_percent=0.1, scale=(0.9, 1.1), rotate=20, p=0.5),
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3),
        ], p=0.7),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.07, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], is_check_shapes=False)  # 🔥 Отключаем проверку размеров

    # 🔥 ИСПРАВЛЕНО: Улучшенные аугментации для неразмеченных данных
    train_unsupervised_transforms = A.Compose([
        A.Resize(height=512, width=672),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=0.4),
            A.GaussianBlur(blur_limit=5, p=0.4),
        ], p=0.6),
        A.Affine(translate_percent=0.15, scale=(0.85, 1.15), rotate=35, p=0.6),
        A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.12, p=0.4),
        A.RandomGamma(gamma_limit=(70, 130), p=0.4),
        A.CoarseDropout(p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], is_check_shapes=False)

    # 🔥 ИСПРАВЛЕНО: Аугментации для partial данных (без липодистрофии)
    train_partial_transforms = A.Compose([
        A.Resize(height=512, width=672),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.Affine(translate_percent=0.08, scale=(0.92, 1.08), rotate=18, p=0.5),
            A.ElasticTransform(alpha=100, sigma=100 * 0.05, p=0.3),
        ], p=0.6),
        A.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.06, p=0.4),
        A.GaussianBlur(blur_limit=3, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], is_check_shapes=False)

    # 🔥 ИСПРАВЛЕНО: Трансформации для валидации (512x672) с гарантированной ориентацией
    val_transforms = A.Compose([
        A.Resize(height=512, width=672),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], is_check_shapes=False)

    # Трансформации для тестирования на реальном размере
    test_transforms_original_size = A.Compose([
        # НЕ РЕСАЙЗИМ! Сохраняем оригинальный размер
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], is_check_shapes=False)

    # 🔥 ИСПРАВЛЕНО: Увеличиваем early stopping patience для маленького датасета
    early_stopping_patience = 40  # Было 25

    # Настройки сохранения
    save_interval = 5

    # 🔥 ДОБАВЛЕНО: Параметры для post-processing
    postprocessing_params = {
        'fibrosis': {
            'min_area': 50,
            'smooth_kernel': 5,
            'dilation_iterations': 1
        },
        'infiltration': {
            'min_area': 100,
            'smooth_kernel': 3,
            'dilation_iterations': 0
        },
        'lipodystrophy': {
            'min_area': 10,  # Маленькие области для точек
            'smooth_kernel': 1,  # Минимальное сглаживание
            'dilation_iterations': 0
        }
    }

    # Постобработка
    min_area_threshold = 50
    smoothing_kernel_size = 3

    # Настройки для работы с partial масками
    use_partial_masks = True
    partial_mask_classes = [0, 2, 3]  # Фон, инфильтрация, фиброз (без липодистрофии)

    # ДОБАВЛЕНО: Оптимизированные параметры после анализа
    optimized_class_weights = None
    optimized_loss_weights = None
    data_analysis_results = None

    # 🔥 ДОБАВЛЕНО: Настройки для смешанной точности
    mixed_precision_settings = {
        'enabled': True,
        'opt_level': 'O1',  # O1 - conservative mixed precision
        'loss_scale': 'dynamic'
    }

    # 🔥 ДОБАВЛЕНО: Адаптивные веса классов
    adaptive_class_weights = True  # Автоматически подстраивать веса классов

    # 🔥 ДОБАВЛЕНО: Настройки scheduler для маленького датасета
    scheduler_config = {
        'type': 'OneCycleLR',
        'max_lr': 1e-4,  # Уменьшили для стабильности
        'pct_start': 0.3,  # Увеличили долю warmup
        'div_factor': 10.0,  # Более плавный рост
        'final_div_factor': 1000.0,
        'patience': 10,
        'factor': 0.5
    }

    def __init__(self):
        # Проверяем доступность mixed precision
        if self.use_mixed_precision and not torch.cuda.is_available():
            print("⚠️  Mixed precision требует GPU, отключаем...")
            self.use_mixed_precision = False

    def analyze_dataset_and_optimize(self, dataset=None):
        """Упрощенный анализ данных без сложных расчетов"""
        print("\n" + "🔍" * 50)
        print("АНАЛИЗ ДАННЫХ")
        print("🔍" * 50)

        if dataset is None:
            return

        print(f"📊 Анализ {len(dataset)} изображений...")

        # Простая статистика
        sample_count = min(10, len(dataset))
        class_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        for i in range(sample_count):
            sample = dataset[i]
            mask = sample['mask'].numpy()
            unique, counts = np.unique(mask, return_counts=True)
            for class_id, count in zip(unique, counts):
                if class_id in class_counts:
                    class_counts[class_id] += count

        total_pixels = sum(class_counts.values())

        print("   Распределение классов:")
        for class_id in range(4):
            class_name = self.class_names[class_id]
            pixel_count = class_counts[class_id]
            percentage = pixel_count / total_pixels * 100 if total_pixels > 0 else 0
            print(f"   {class_name:<15}: {pixel_count:,} пикселей ({percentage:.1f}%)")

        # Простые рекомендации
        if class_counts[3] / total_pixels < 0.1:
            print("   ⚠️  Фиброз составляет менее 10% данных")
            print("   💡 Рекомендация: Увеличьте вес фиброза в loss функции")

        print("✅ Анализ завершен!")

    def get_class_weights(self):
        """Возвращает веса классов на основе анализа данных из лога"""
        if self.optimized_class_weights:
            return self.optimized_class_weights

        # 🔥 ВЕСА НА ОСНОВЕ АНАЛИЗА ДАННЫХ ИЗ ЛОГА:
        frequencies = {
            0: 0.341,  # Фон: 34.1%
            1: 0.154,  # Липодистрофия: 15.4%
            2: 0.455,  # Инфильтрация: 45.5%
            3: 0.051  # Фиброз: 5.1%
        }

        # Формула: вес = 1 / sqrt(частота + epsilon)
        raw_weights = {}
        for class_id, freq in frequencies.items():
            raw_weights[class_id] = 1.0 / np.sqrt(freq + 1e-6)

        # Нормализуем веса
        weight_sum = sum(raw_weights.values())
        num_classes = len(raw_weights)
        avg_weight = weight_sum / num_classes

        normalized_weights = {}
        for class_id, weight in raw_weights.items():
            normalized_weights[class_id] = weight / avg_weight

        # 🔥 ФИНАЛЬНЫЕ ВЕСА С РУЧНОЙ КОРРЕКТИРОВКОЙ:
        optimized_weights = {
            0: 0.5,  # Фон
            1: 0.7,  # Липодистрофия
            2: 0.4,  # Инфильтрация
            3: 1.5  # Фиброз
        }

        return optimized_weights


config = Config()

if __name__ == "__main__":
    print("Конфигурация проекта:")
    print(f"Устройство: {config.device}")
    print(f"Размер для обучения: {config.image_size}")
    print(f"Реальный размер: {config.original_size}")
    print(f"Количество классов: {config.num_classes}")
    print(f"Имена классов: {config.class_names}")
    print(f"Supervised batch size: {config.supervised_batch_size}")
    print(f"Unsupervised batch size: {config.unsupervised_batch_size}")
    print(f"Early stopping patience: {config.early_stopping_patience}")
    print(f"Learning rate: {config.lr}")
    print(f"Epochs: {config.epochs}")
    print(f"Mixed precision: {config.use_mixed_precision}")
    print(f"Weight decay: {config.weight_decay}")