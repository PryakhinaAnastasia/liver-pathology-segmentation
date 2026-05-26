# train_baseline.py
import torch
import torch.nn.functional as F
import os
import numpy as np
from torch import optim
from tqdm import tqdm
import time
import json
import argparse
import matplotlib.pyplot as plt

from config import config
from models import SimpleUNet, initialize_weights
from data_utils import get_enhanced_data_loaders
from losses import SimpleCombinedLoss
from visualize import Visualizer


def fix_batch_tensors(batch):
    """Исправляет размеры тензоров в батче"""
    if 'image' in batch:
        images = batch['image']
        if images.dtype != torch.float32:
            batch['image'] = images.float()
    if 'mask' in batch:
        masks = batch['mask']
        if masks.dtype != torch.long:
            batch['mask'] = masks.long()
    return batch


class BaselineTrainer:
    """Тренер для базовой U-Net (без улучшений) для сравнительного эксперимента"""

    def __init__(self, config):
        self.config = config
        self.device = config.device

        # Базовая U-Net (SimpleUNet из models.py)
        self.model = SimpleUNet(config.input_channels, config.num_classes).to(self.device)
        initialize_weights(self.model)

        # Простая комбинированная функция потерь
        self.loss_fn = SimpleCombinedLoss(num_classes=config.num_classes).to(self.device)

        # Стандартный оптимизатор Adam
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )

        # Scheduler ReduceLROnPlateau
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )

        # Визуализатор для baseline (отдельная папка)
        baseline_results_path = os.path.join(config.results_path, 'baseline')
        os.makedirs(baseline_results_path, exist_ok=True)
        self.visualizer = Visualizer(baseline_results_path)

        self.best_val_iou = 0.0
        self.best_pathology_ious = {1: 0.0, 2: 0.0, 3: 0.0}
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_iou': [],
            'pathology_iou': {1: [], 2: [], 3: []}
        }

        self.log_file = os.path.join(baseline_results_path, 'training_log.txt')
        self.checkpoint_dir = baseline_results_path
        self.start_epoch = 0

        # Пытаемся загрузить последний чекпоинт
        self._load_checkpoint_if_exists()

    def _load_checkpoint_if_exists(self):
        """Загружает последний чекпоинт если он есть"""
        last_path = os.path.join(self.checkpoint_dir, 'model_last.pth')
        if os.path.exists(last_path):
            print(f"\n🔄 Загрузка чекпоинта: {last_path}")
            checkpoint = torch.load(last_path, map_location=self.device, weights_only=False)

            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_val_iou = checkpoint.get('best_val_iou', 0.0)
            self.history = checkpoint.get('history', self.history)

            # Восстанавливаем scheduler
            if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler'])

            print(f"   ✅ Загружена эпоха {checkpoint['epoch']}")
            print(f"   📊 Лучший Val IoU: {self.best_val_iou:.4f}")
            print(f"   🚀 Продолжаем с эпохи {self.start_epoch + 1}\n")
        else:
            print(f"\n🆕 Новое обучение (чекпоинт не найден)\n")

    def log_message(self, message):
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(message + "\n")
        print(message)

    def train_epoch(self, sup_loader):
        """Одна эпоха обучения на размеченных данных"""
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(sup_loader, desc=f'Baseline Training', leave=False)

        for batch in pbar:
            batch = fix_batch_tensors(batch)

            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device).long()

            # Проверка размеров (должны быть 512x672)
            if images.shape[2:] != (512, 672):
                images = torch.nn.functional.interpolate(
                    images, size=(512, 672), mode='bilinear', align_corners=False
                )
            if masks.shape[1:] != (512, 672):
                masks = torch.nn.functional.interpolate(
                    masks.unsqueeze(1).float(), size=(512, 672), mode='nearest'
                ).squeeze(1).long()

            outputs = self.model(images)
            loss, _ = self.loss_fn(outputs, masks)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})

        return total_loss / max(len(sup_loader), 1)

    def validate(self, val_loader):
        """Валидация с вычислением IoU для каждого изображения"""
        self.model.eval()
        total_loss = 0.0

        per_image_ious = {1: [], 2: [], 3: []}

        with torch.no_grad():
            for batch in val_loader:
                batch = fix_batch_tensors(batch)

                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device).long()

                if images.shape[2:] != (512, 672):
                    images = torch.nn.functional.interpolate(
                        images, size=(512, 672), mode='bilinear', align_corners=False
                    )
                if masks.shape[1:] != (512, 672):
                    masks = torch.nn.functional.interpolate(
                        masks.unsqueeze(1).float(), size=(512, 672), mode='nearest'
                    ).squeeze(1).long()

                outputs = self.model(images)
                loss, _ = self.loss_fn(outputs, masks)

                predictions = torch.argmax(F.softmax(outputs, dim=1), dim=1)

                for i in range(predictions.shape[0]):
                    pred_np = predictions[i].cpu().numpy()
                    mask_np = masks[i].cpu().numpy()

                    for class_id in [1, 2, 3]:
                        pred_mask = (pred_np == class_id)
                        target_mask = (mask_np == class_id)

                        intersection = np.logical_and(pred_mask, target_mask).sum()
                        union = np.logical_or(pred_mask, target_mask).sum()

                        if union == 0:
                            iou = 1.0 if (pred_mask.sum() == 0 and target_mask.sum() == 0) else 0.0
                        else:
                            iou = intersection / union

                        per_image_ious[class_id].append(iou)

                total_loss += loss.item()

        avg_loss = total_loss / max(len(val_loader), 1)

        mean_ious = {}
        for class_id in [1, 2, 3]:
            if per_image_ious[class_id]:
                mean_ious[class_id] = np.mean(per_image_ious[class_id])
            else:
                mean_ious[class_id] = 0.0

        mean_iou_all = np.mean([mean_ious[c] for c in [1, 2, 3]])

        return avg_loss, mean_iou_all, mean_ious, per_image_ious

    def save_checkpoint(self, epoch, val_loss, val_iou, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'val_iou': val_iou,
            'best_val_iou': self.best_val_iou,
            'history': self.history
        }

        last_path = os.path.join(self.checkpoint_dir, 'model_last.pth')
        torch.save(checkpoint, last_path)

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'model_best.pth')
            torch.save(checkpoint, best_path)

    def plot_simple_history(self, history, save_path):
        """Простая визуализация для baseline"""
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        if history['val_iou']:
            plt.plot(history['val_iou'], label='Val Mean IoU', linewidth=2)
        for pid, name in [(1, 'Lipodystrophy'), (2, 'Infiltration'), (3, 'Fibrosis')]:
            if history['pathology_iou'][pid]:
                plt.plot(history['pathology_iou'][pid], label=name, linestyle='--')
        plt.xlabel('Epoch')
        plt.ylabel('IoU')
        plt.legend()
        plt.grid(True)

        plt.suptitle(f'Baseline U-Net Training (best Val IoU: {self.best_val_iou:.4f})')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def train(self):
        self.log_message("=" * 70)
        self.log_message("ОБУЧЕНИЕ БАЗОВОЙ U-Net (без улучшений)")
        self.log_message("=" * 70)
        self.log_message(f"Модель: SimpleUNet (без внимания, без пирамидального пулинга)")
        self.log_message(f"Loss: CrossEntropy + Dice (без адаптивных весов)")
        self.log_message(f"Оптимизатор: Adam, LR={self.config.lr}")
        if self.start_epoch > 0:
            self.log_message(f"🔄 ПРОДОЛЖЕНИЕ ОБУЧЕНИЯ С ЭПОХИ {self.start_epoch + 1}")
        self.log_message("=" * 70)

        dataloaders = get_enhanced_data_loaders(self.config)
        sup_loader = dataloaders['sup']
        val_loader = dataloaders['val']

        early_stopping_counter = 0
        best_epoch = self.start_epoch - 1 if self.start_epoch > 0 else 0

        for epoch in range(self.start_epoch, self.config.epochs):
            start_time = time.time()

            train_loss = self.train_epoch(sup_loader)
            val_loss, val_iou, pathology_ious, _ = self.validate(val_loader)

            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            for pid, iou in pathology_ious.items():
                self.history['pathology_iou'][pid].append(iou)

            self.log_message(f"\nEpoch [{epoch + 1}/{self.config.epochs}]")
            self.log_message(f"  Train Loss: {train_loss:.4f}")
            self.log_message(f"  Val Loss: {val_loss:.4f}")
            self.log_message(f"  Val Mean IoU: {val_iou:.4f}")
            self.log_message(
                f"  Патологии IoU: Липо={pathology_ious[1]:.4f}, Инф={pathology_ious[2]:.4f}, Фиб={pathology_ious[3]:.4f}")
            self.log_message(f"  LR: {current_lr:.2e}, Время: {time.time() - start_time:.1f}с")

            is_best = val_iou > self.best_val_iou
            if is_best:
                self.best_val_iou = val_iou
                self.best_pathology_ious = pathology_ious.copy()
                best_epoch = epoch
                early_stopping_counter = 0
                self.save_checkpoint(epoch, val_loss, val_iou, is_best=True)
            else:
                early_stopping_counter += 1
                self.save_checkpoint(epoch, val_loss, val_iou, is_best=False)

            if early_stopping_counter >= self.config.early_stopping_patience:
                self.log_message(f"\n🛑 Ранняя остановка на эпохе {epoch + 1}")
                break

            # Простая визуализация (без ошибок)
            if (epoch + 1) % 10 == 0 or epoch == self.start_epoch:
                plot_path = os.path.join(self.checkpoint_dir, 'training_history.png')
                self.plot_simple_history(self.history, plot_path)
                self.log_message(f"  📊 График сохранён: {plot_path}")

        self.log_message(f"\n{'=' * 70}")
        self.log_message(f"📊 ЛУЧШИЕ РЕЗУЛЬТАТЫ БАЗОВОЙ U-Net:")
        self.log_message(f"   Val Mean IoU: {self.best_val_iou:.4f} (эпоха {best_epoch + 1})")
        self.log_message(f"   Липодистрофия IoU: {self.best_pathology_ious[1]:.4f}")
        self.log_message(f"   Инфильтрация IoU: {self.best_pathology_ious[2]:.4f}")
        self.log_message(f"   Фиброз IoU: {self.best_pathology_ious[3]:.4f}")
        self.log_message(f"{'=' * 70}")

        return self.best_val_iou


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=None, help='Количество эпох')
    args = parser.parse_args()

    if args.epochs:
        config.epochs = args.epochs

    trainer = BaselineTrainer(config)
    trainer.train()