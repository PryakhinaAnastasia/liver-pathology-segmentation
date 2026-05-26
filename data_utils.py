import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import Counter


def safe_collate_fn(batch):
    """Безопасная функция для сборки батча с проверкой размеров"""
    elem = batch[0]
    elem_type = type(elem)

    if isinstance(elem, torch.Tensor):
        # Проверяем размеры всех тензоров
        shapes = [item.shape for item in batch]
        if len(set(shapes)) != 1:
            # Если размеры разные, ищем самый частый
            shape_counter = Counter([str(s) for s in shapes])
            most_common_shape_str = shape_counter.most_common(1)[0][0]
            most_common_shape = eval(most_common_shape_str)

            # Ресайзим все к самому частому размеру
            fixed_batch = []
            for item in batch:
                if item.shape != most_common_shape:
                    # Ресайз через интерполяцию
                    if len(item.shape) == 3:  # Изображение [C, H, W]
                        item_resized = torch.nn.functional.interpolate(
                            item.unsqueeze(0),
                            size=most_common_shape[1:],
                            mode='bilinear',
                            align_corners=False
                        ).squeeze(0)
                    elif len(item.shape) == 2:  # Маска [H, W]
                        item_resized = torch.nn.functional.interpolate(
                            item.unsqueeze(0).unsqueeze(0).float(),
                            size=most_common_shape,
                            mode='nearest'
                        ).squeeze(0).squeeze(0).long()
                    else:
                        item_resized = item
                    fixed_batch.append(item_resized)
                else:
                    fixed_batch.append(item)

            return torch.stack(fixed_batch, 0)

        return torch.stack(batch, 0)

    elif isinstance(elem, (str, int, float, bool)):
        return batch

    elif elem is None:
        return batch

    elif isinstance(elem, dict):
        # Рекурсивно обрабатываем словари
        return {key: safe_collate_fn([d[key] for d in batch]) for key in elem}

    elif isinstance(elem, (list, tuple)):
        # Рекурсивно обрабатываем списки и кортежи
        transposed = zip(*batch)
        return [safe_collate_fn(samples) for samples in transposed]

    else:
        return batch


class LiverSegmentationDataset(Dataset):
    def __init__(self, root_dir, transform=None, split='train',
                 has_masks=True, is_partial=False, original_size=False, config=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.has_masks = has_masks
        self.is_partial = is_partial
        self.original_size = original_size
        self.config = config

        self.images_folder = os.path.join(root_dir, 'image')
        if not os.path.exists(self.images_folder):
            raise FileNotFoundError(f"Image folder not found: {self.images_folder}")

        self.image_names = sorted([f for f in os.listdir(self.images_folder)
                                   if f.endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))])

        if has_masks:
            self.masks_folder = os.path.join(root_dir, 'mask')
            if not os.path.exists(self.masks_folder):
                print(f"⚠️  Mask folder not found: {self.masks_folder}, creating empty masks")
                self.has_masks = False
            else:
                self.mask_names = sorted([f for f in os.listdir(self.masks_folder)
                                          if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
                print(f"   Примеры масок: {self.mask_names[:3]}...")

        print(f"📁 Загружен датасет: {split}")
        print(f"   Изображений: {len(self.image_names)}")
        if has_masks:
            print(f"   Масок: {len(self.mask_names) if has_masks else 0}")
        if is_partial:
            print(f"   Режим: partial (без липодистрофии)")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]
        image_path = os.path.join(self.images_folder, image_name)

        # Загрузка изображения
        try:
            with Image.open(image_path) as img:
                # 🔥 ВАЖНО: Преобразуем в RGB и получаем как numpy array
                image = np.array(img.convert('RGB'))
                # Сохраняем оригинальные размеры для информации
                original_h, original_w = image.shape[:2]
        except Exception as e:
            print(f"❌ Error loading image {image_path}: {e}")
            # Создаем пустое изображение
            if self.original_size:
                image = np.zeros((684, 896, 3), dtype=np.uint8)  # (H, W, C)
                original_h, original_w = 684, 896
            else:
                image = np.zeros((512, 672, 3), dtype=np.uint8)  # (H, W, C)
                original_h, original_w = 512, 672

        if self.has_masks:
            mask_name = self.get_mask_name(image_name)
            mask_path = os.path.join(self.masks_folder, mask_name)

            if os.path.exists(mask_path):
                try:
                    # Загружаем маску
                    with Image.open(mask_path) as img:
                        mask_rgb = np.array(img.convert('RGB'))
                    mask = self.rgb_to_mask_original(mask_rgb, self.is_partial)
                except Exception as e:
                    print(f"❌ Error loading mask {mask_path}: {e}")
                    mask = np.zeros((original_h, original_w), dtype=np.uint8)
            else:
                mask = np.zeros((original_h, original_w), dtype=np.uint8)
        else:
            mask = np.zeros((original_h, original_w), dtype=np.uint8)

        # 🔥 ВАЖНО: Если ориентация портретная (высота > ширины), а нужно ландшафтное
        # Для обучения: 512x672 (HxW) - ландшафтное
        # Проверяем ориентацию
        h, w = image.shape[:2]

        # Определяем нужный размер
        if self.original_size:
            target_h, target_w = 684, 896  # Ландшафтное
        else:
            target_h, target_w = 512, 672  # Ландшафтное

        # 🔥 Исправляем ориентацию если нужно
        # Если исходное изображение портретное (h > w), а нужно ландшафтное
        if (h > w) and (target_w > target_h):
            # Поворачиваем на 90 градусов
            image = np.rot90(image, k=-1)  # 90 градусов по часовой
            if self.has_masks and mask.size > 0:
                mask = np.rot90(mask, k=-1)
            h, w = w, h  # Меняем местами высоту и ширину
        # И наоборот
        elif (w > h) and (target_h > target_w):
            # Поворачиваем на 90 градусов
            image = np.rot90(image, k=1)  # 90 градусов против часовой
            if self.has_masks and mask.size > 0:
                mask = np.rot90(mask, k=1)
            h, w = w, h

        # Применяем трансформации Albumentations
        if self.transform:
            if self.has_masks:
                try:
                    augmented = self.transform(image=image, mask=mask)
                    image = augmented['image']
                    mask = augmented['mask']
                except Exception as e:
                    print(f"❌ Error in transform for {image_name}: {e}")
                    # Резервный вариант с ручным ресайзом
                    image_resized = cv2.resize(image, (target_w, target_h))
                    mask_resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

                    image = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
                    mask = torch.from_numpy(mask_resized).long()
            else:
                try:
                    augmented = self.transform(image=image)
                    image = augmented['image']
                except Exception as e:
                    print(f"❌ Error in transform for {image_name}: {e}")
                    image_resized = cv2.resize(image, (target_w, target_h))
                    image = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
        else:
            # Если нет трансформаций, конвертируем в тензор с правильным размером
            image_resized = cv2.resize(image, (target_w, target_h))
            image = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
            if self.has_masks and mask.size > 0:
                mask_resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                mask = torch.from_numpy(mask_resized).long()

        # 🔥 ГАРАНТИРУЕМ правильный тип и размер
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float() / 255.0
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = image.permute(2, 0, 1)

        if self.has_masks:
            if not isinstance(mask, torch.Tensor):
                mask = torch.from_numpy(mask).long()
            elif mask.dtype != torch.long:
                mask = mask.long()

            # 🔥 Принудительно ресайзим если размеры не совпадают
            if image.shape[1:] != mask.shape:
                mask = torch.nn.functional.interpolate(
                    mask.unsqueeze(0).unsqueeze(0).float(),
                    size=image.shape[1:],
                    mode='nearest'
                ).squeeze(0).squeeze(0).long()
        else:
            mask = torch.zeros(1, dtype=torch.long)

        # 🔥 Финальная проверка размеров
        if not self.original_size:
            expected_shape = (3, 512, 672)
            if image.shape != expected_shape:
                # Принудительный ресайз
                image = torch.nn.functional.interpolate(
                    image.unsqueeze(0),
                    size=expected_shape[1:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

        return {
            'image': image,
            'mask': mask,
            'name': image_name,
            'has_mask': self.has_masks,
            'is_partial': self.is_partial
        }

    def get_mask_name(self, image_name):
        """Находит соответствующее имя маски"""
        base_name = os.path.splitext(image_name)[0]

        # Ищем маску с похожим именем
        for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.PNG', '.JPG', '.JPEG']:
            mask_name = base_name + ext
            if mask_name in self.mask_names:
                return mask_name

        # Если не нашли, пробуем другие варианты
        for mask_name in self.mask_names:
            if base_name in mask_name or mask_name in base_name:
                return mask_name

        # Если ничего не нашли, возвращаем первое возможное имя
        return base_name + '.png'

    def rgb_to_mask_original(self, rgb_mask, is_partial=False):
        """КОНВЕРТАЦИЯ ДЛЯ ВАШИХ РЕАЛЬНЫХ ЦВЕТОВ"""
        try:
            mask = np.zeros(rgb_mask.shape[:2], dtype=np.uint8)

            # 🔥 ВАШИ РЕАЛЬНЫЕ ЦВЕТА:
            # [51, 221, 255] - Голубоватый (липодистрофия)
            # [102, 255, 102] - Светло-зеленый (фиброз)
            # [250, 50, 83] - Розовато-красный (инфильтрация)

            # ЦВЕТ 1: [51, 221, 255] - Голубоватый -> Липодистрофия (класс 1)
            color1_lower = np.array([40, 210, 240])
            color1_upper = np.array([60, 230, 255])
            color1_mask = np.all((rgb_mask >= color1_lower) & (rgb_mask <= color1_upper), axis=-1)
            mask[color1_mask] = 1

            # ЦВЕТ 2: [250, 50, 83] - Розовато-красный -> Инфильтрация (класс 2)
            color2_lower = np.array([240, 40, 70])
            color2_upper = np.array([255, 60, 90])
            color2_mask = np.all((rgb_mask >= color2_lower) & (rgb_mask <= color2_upper), axis=-1)
            mask[color2_mask] = 2

            # ЦВЕТ 3: [102, 255, 102] - Светло-зеленый -> Фиброз (класс 3)
            color3_lower = np.array([90, 240, 90])
            color3_upper = np.array([110, 255, 110])
            color3_mask = np.all((rgb_mask >= color3_lower) & (rgb_mask <= color3_upper), axis=-1)
            mask[color3_mask] = 3

            # Если partial маска, удаляем липодистрофию
            if is_partial:
                mask[mask == 1] = 0

            return mask

        except Exception as e:
            print(f"❌ Error converting mask: {e}")
            return np.zeros(rgb_mask.shape[:2], dtype=np.uint8)

    # Для совместимости
    def rgb_to_mask(self, rgb_mask, is_partial=False):
        return self.rgb_to_mask_original(rgb_mask, is_partial)


def get_data_loaders(config):
    """Создает DataLoader'ы для полу-контролируемого обучения с partial масками"""
    print("\n" + "=" * 60)
    print("СОЗДАНИЕ DATALOADER'ОВ")
    print("=" * 60)

    # Размеченные данные (полные маски)
    train_sup_dataset = LiverSegmentationDataset(
        os.path.join(config.data_path, 'train_sup'),
        transform=config.train_supervised_transforms,
        has_masks=True,
        is_partial=False,
        config=config
    )

    # Дополнительные partial маски (без липодистрофии)
    train_partial_dataset = None
    if config.use_partial_masks and os.path.exists(config.train_sup_partial_path):
        train_partial_dataset = LiverSegmentationDataset(
            config.train_sup_partial_path,
            transform=config.train_partial_transforms,
            has_masks=True,
            is_partial=True,
            config=config
        )
        print(f"✅ Загружены partial маски: {len(train_partial_dataset)} изображений")

    # Неразмеченные данные
    train_unsup_dataset = LiverSegmentationDataset(
        os.path.join(config.data_path, 'train_unsup'),
        transform=config.train_unsupervised_transforms,
        has_masks=False,
        is_partial=False,
        config=config
    )

    # Валидационные данные
    val_dataset = LiverSegmentationDataset(
        os.path.join(config.data_path, 'val'),
        transform=config.val_transforms,
        has_masks=True,
        is_partial=False,
        config=config
    )

    # Тестовые данные
    test_dataset_original = LiverSegmentationDataset(
        os.path.join(config.data_path, 'test'),
        transform=config.test_transforms_original_size,
        has_masks=False,
        is_partial=False,
        original_size=True,
        config=config
    )

    print(f"\n📊 Статистика данных:")
    print(f"   Размеченные (полные): {len(train_sup_dataset)}")
    if train_partial_dataset:
        print(f"   Размеченные (partial): {len(train_partial_dataset)}")
    print(f"   Неразмеченные: {len(train_unsup_dataset)}")
    print(f"   Валидационные: {len(val_dataset)}")
    print(f"   Тестовые (реальный размер): {len(test_dataset_original)}")

    # Объединяем размеченные данные
    if train_partial_dataset:
        class CombinedLabeledDataset(Dataset):
            def __init__(self, full_dataset, partial_dataset):
                self.full_dataset = full_dataset
                self.partial_dataset = partial_dataset
                self.full_len = len(full_dataset)
                self.partial_len = len(partial_dataset)
                self.total_len = self.full_len + self.partial_len

            def __len__(self):
                return self.total_len

            def __getitem__(self, idx):
                if idx < self.full_len:
                    return self.full_dataset[idx]
                else:
                    return self.partial_dataset[idx - self.full_len]

        train_sup_combined = CombinedLabeledDataset(train_sup_dataset, train_partial_dataset)
        print(f"\n   Всего размеченных (full+partial): {len(train_sup_combined)}")
    else:
        train_sup_combined = train_sup_dataset

    # DataLoader'ы с безопасным collate_fn
    train_sup_loader = DataLoader(
        train_sup_combined,
        batch_size=config.supervised_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=safe_collate_fn  # 🔥 Используем безопасный collate
    )

    train_unsup_loader = DataLoader(
        train_unsup_dataset,
        batch_size=config.unsupervised_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=safe_collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=safe_collate_fn
    )

    test_loader_original = DataLoader(
        test_dataset_original,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=safe_collate_fn
    )

    print("\n" + "=" * 60)
    print("DATALOADER'Ы СОЗДАНЫ УСПЕШНО")
    print("=" * 60)

    return {
        'sup': train_sup_loader,
        'unsup': train_unsup_loader,
        'val': val_loader,
        'test_original': test_loader_original
    }


# Для совместимости
def get_enhanced_data_loaders(config):
    return get_data_loaders(config)