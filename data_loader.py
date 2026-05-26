import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
from glob import glob
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config


class MedicalDataset(Dataset):
    def __init__(self, images_dir, masks_dir=None, is_train=True):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.is_train = is_train

        print(f"Loading data from: {images_dir}")

        # Получаем список изображений (поддерживаем разные форматы)
        self.image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            self.image_paths.extend(glob(os.path.join(images_dir, ext)))

        self.image_paths = sorted(self.image_paths)
        print(f"Found {len(self.image_paths)} image")

        # Если есть маски, получаем список масок
        self.mask_paths = []
        if masks_dir and os.path.exists(masks_dir):
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                self.mask_paths.extend(glob(os.path.join(masks_dir, ext)))

            self.mask_paths = sorted(self.mask_paths)
            print(f"Found {len(self.mask_paths)} mask")

            # Проверяем соответствие имен файлов
            if len(self.image_paths) != len(self.mask_paths):
                print(
                    f"Warning: Different number of image ({len(self.image_paths)}) and mask ({len(self.mask_paths)})")

            # Проверяем соответствие имен
            image_names = [os.path.splitext(os.path.basename(p))[0] for p in self.image_paths]
            mask_names = [os.path.splitext(os.path.basename(p))[0] for p in self.mask_paths]

            if image_names != mask_names:
                print("Warning: Image and mask filenames don't match!")
                print(f"Images: {image_names[:3]}...")
                print(f"Masks: {mask_names[:3]}...")

        # Аугментации для обучения
        self.train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.GaussianBlur(p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        # Только нормализация для валидации/теста
        self.val_transform = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (684, 896))  # Приводим к единому размеру

            transform = self.train_transform if self.is_train else self.val_transform

            if self.mask_paths and idx < len(self.mask_paths):
                mask_path = self.mask_paths[idx]
                mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
                if mask is None:
                    raise ValueError(f"Could not read mask: {mask_path}")

                mask = cv2.resize(mask, (684, 896))  # Приводим к единому размеру
                mask = self.rgb_to_mask(mask)

                augmented = transform(image=image, mask=mask)
                image, mask = augmented['image'], augmented['mask']
                return image, mask.long(), True, image_path  # is_labeled = True
            else:
                augmented = transform(image=image)
                image = augmented['image']
                # Возвращаем пустую маску для неразмеченных данных
                return image, torch.zeros((896, 684), dtype=torch.long), False, image_path  # is_labeled = False

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Возвращаем пустые тензоры в случае ошибки
            empty_image = torch.zeros((3, 896, 684), dtype=torch.float32)
            empty_mask = torch.zeros((896, 684), dtype=torch.long)
            return empty_image, empty_mask, False, image_path

    def rgb_to_mask(self, rgb_mask):
        try:
            mask = np.zeros(rgb_mask.shape[:2], dtype=np.uint8)

            # Синий (липодистрофия) -> класс 1
            # OpenCV читает как BGR, поэтому синий это [255, 0, 0] в BGR
            blue_mask = np.all(rgb_mask == [255, 0, 0], axis=-1)
            mask[blue_mask] = 1

            # Красный (инфильтрация) -> класс 2
            red_mask = np.all(rgb_mask == [0, 0, 255], axis=-1)
            mask[red_mask] = 2

            # Зеленый (фиброз) -> класс 3
            green_mask = np.all(rgb_mask == [0, 255, 0], axis=-1)
            mask[green_mask] = 3

            return mask
        except Exception as e:
            print(f"Error converting mask: {e}")
            return np.zeros(rgb_mask.shape[:2], dtype=np.uint8)


def get_data_loaders():
    cfg = Config()

    print("Loading datasets...")

    # Создаем datasets
    train_sup_dataset = MedicalDataset(
        os.path.join(cfg.data_dir, "train_sup", "image"),
        os.path.join(cfg.data_dir, "train_sup", "mask"),
        is_train=True
    )

    train_unsup_dataset = MedicalDataset(
        os.path.join(cfg.data_dir, "train_unsup", "image"),
        None,  # Нет масок
        is_train=True
    )

    val_dataset = MedicalDataset(
        os.path.join(cfg.data_dir, "val", "image"),
        os.path.join(cfg.data_dir, "val", "mask"),
        is_train=False
    )

    # Комбинируем размеченные и неразмеченные данные
    class CombinedDataset(Dataset):
        def __init__(self, sup_dataset, unsup_dataset):
            self.sup_dataset = sup_dataset
            self.unsup_dataset = unsup_dataset
            self.sup_len = len(sup_dataset)
            self.unsup_len = len(unsup_dataset)
            self.total_len = self.sup_len + self.unsup_len

            print(f"Combined dataset: {self.sup_len} labeled + {self.unsup_len} unlabeled = {self.total_len} total")

        def __len__(self):
            return self.total_len

        def __getitem__(self, idx):
            if idx < self.sup_len:
                return self.sup_dataset[idx]
            else:
                return self.unsup_dataset[idx - self.sup_len]

    if len(train_sup_dataset) == 0 and len(train_unsup_dataset) == 0:
        raise ValueError("No training data found! Check your data directories.")

    train_dataset = CombinedDataset(train_sup_dataset, train_unsup_dataset)

    # Используем num_workers=0 для избежания проблем с многопоточностью
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    print(f"Train loader: {len(train_loader)} batches")
    print(f"Val loader: {len(val_loader)} batches")

    return train_loader, val_loader


def get_test_dataset():
    cfg = Config()
    test_dataset = MedicalDataset(
        os.path.join(cfg.data_dir, "test", "image"),
        os.path.join(cfg.data_dir, "test", "mask"),
        is_train=False
    )
    return test_dataset