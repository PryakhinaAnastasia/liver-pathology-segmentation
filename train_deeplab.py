# train_deeplab.py
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from tqdm import tqdm
import time
import json
import argparse
import matplotlib.pyplot as plt

from config import config
from data_utils import get_enhanced_data_loaders


# ------------------------------------------------------------
# 1. Простая DeepLabV3+ без проблемных слоёв
# ------------------------------------------------------------

class SimpleASPP(nn.Module):
    """ASPP без AdaptiveAvgPool2d - только dilated convs"""

    def __init__(self, in_channels, out_channels, atrous_rates=[6, 12, 18]):
        super().__init__()
        modules = []
        # 1x1 conv
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        # Dilated convs
        for rate in atrous_rates:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        res = [conv(x) for conv in self.convs]
        res = torch.cat(res, dim=1)
        return self.project(res)


class SimpleDeepLabV3Plus(nn.Module):
    """Упрощённая DeepLabV3+ без проблем с пространственными размерами"""

    def __init__(self, in_channels=3, num_classes=4, backbone_out_channels=256):
        super().__init__()

        # Простой энкодер (можно заменить на ResNet, но для скорости используем простые свёртки)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256, backbone_out_channels, 3, padding=1),
            nn.BatchNorm2d(backbone_out_channels),
            nn.ReLU(inplace=True),
        )

        # ASPP модуль
        self.aspp = SimpleASPP(backbone_out_channels, backbone_out_channels // 2)

        # Декодер
        self.decoder = nn.Sequential(
            nn.Conv2d(backbone_out_channels // 2, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(32, num_classes, 1)
        )

    def forward(self, x):
        # Сохраняем размер входа для финального апсемпла
        input_size = x.shape[-2:]

        # Энкодер
        x = self.encoder(x)

        # ASPP
        x = self.aspp(x)

        # Декодер
        x = self.decoder(x)

        # Приводим к размеру входа
        x = nn.functional.interpolate(x, size=input_size, mode='bilinear', align_corners=True)

        return x


def get_deeplab_model(num_classes=4):
    """Возвращает простую DeepLabV3+ без проблемных слоёв"""
    model = SimpleDeepLabV3Plus(in_channels=3, num_classes=num_classes)
    return model


# ------------------------------------------------------------
# 2. Вспомогательные функции
# ------------------------------------------------------------
criterion = nn.CrossEntropyLoss()


def fix_mask(mask):
    if mask.dim() == 4:
        mask = mask.squeeze(1)
    if mask.shape[1] == 672 and mask.shape[2] == 512:
        mask = mask.permute(0, 2, 1)
    return mask.long()


def compute_iou(pred, target, num_classes=4):
    ious = {}
    for c in range(1, num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        inter = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        iou = inter / union if union > 0 else 0.0
        ious[c] = iou
    return ious


def plot_training_history(history, save_path, best_iou):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(history['val_iou'], label='Val Mean IoU', linewidth=2)
    if history.get('val_class_iou'):
        fib_iou = [x.get(3, 0) for x in history['val_class_iou']]
        plt.plot(fib_iou, label='Fibrosis IoU', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    plt.grid(True)
    plt.suptitle(f'DeepLabV3+ (simple) best Mean IoU: {best_iou:.4f}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ------------------------------------------------------------
# 3. Trainer
# ------------------------------------------------------------
class DeepLabTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        self.model = get_deeplab_model(num_classes=config.num_classes)
        self.model = self.model.to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=10)

        self.save_dir = os.path.join(config.results_path, 'deeplab')
        os.makedirs(self.save_dir, exist_ok=True)

        self.best_val_iou = 0.0
        self.best_pathology_ious = {1: 0.0, 2: 0.0, 3: 0.0}
        self.history = {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_class_iou': []}
        self.start_epoch = 0
        self.log_file = os.path.join(self.save_dir, 'training_log.txt')

        self.loaders = get_enhanced_data_loaders(config)
        self.train_loader = self.loaders['sup']
        self.val_loader = self.loaders['val']

        print(f"Train: {len(self.train_loader.dataset)} изображений, {len(self.train_loader)} батчей")
        print(f"Val: {len(self.val_loader.dataset)} изображений, {len(self.val_loader)} батчей")
        self._load_checkpoint_if_exists()

    def _load_checkpoint_if_exists(self):
        last_path = os.path.join(self.save_dir, 'model_last.pth')
        if os.path.exists(last_path):
            print(f"\n🔄 Загрузка чекпоинта: {last_path}")
            checkpoint = torch.load(last_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_val_iou = checkpoint.get('best_val_iou', 0.0)
            self.history = checkpoint.get('history', self.history)
            print(f"   ✅ Загружена эпоха {checkpoint['epoch']}, best IoU={self.best_val_iou:.4f}")

    def log_message(self, message):
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(message + "\n")
        print(message)

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            masks = fix_mask(masks)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        return total_loss / len(self.train_loader)

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        all_ious = {1: [], 2: [], 3: []}
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation', leave=False):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                masks = fix_mask(masks)
                outputs = self.model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                for i in range(preds.shape[0]):
                    ious = compute_iou(preds[i].cpu(), masks[i].cpu(), self.config.num_classes)
                    for c in [1, 2, 3]:
                        all_ious[c].append(ious[c])
        val_loss /= len(self.val_loader)
        mean_iou = np.mean([np.mean(all_ious[c]) for c in [1, 2, 3]])
        class_iou = {c: np.mean(all_ious[c]) for c in [1, 2, 3]}
        return val_loss, mean_iou, class_iou

    def save_checkpoint(self, epoch, val_loss, val_iou, is_best=False):
        checkpoint = {
            'epoch': epoch, 'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'scheduler': self.scheduler.state_dict(),
            'val_loss': val_loss, 'val_iou': val_iou,
            'best_val_iou': self.best_val_iou, 'history': self.history
        }
        torch.save(checkpoint, os.path.join(self.save_dir, 'model_last.pth'))
        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, 'model_best.pth'))

    def train(self):
        self.log_message("=" * 70)
        self.log_message("ОБУЧЕНИЕ SimpleDeepLabV3+ (без проблемных слоёв)")
        self.log_message("=" * 70)
        self.log_message(f"Оптимизатор: Adam, LR={self.config.lr}")
        self.log_message("=" * 70)

        early_stopping_counter = 0
        best_epoch = 0

        for epoch in range(self.start_epoch, self.config.epochs):
            start_time = time.time()
            train_loss = self.train_epoch()
            val_loss, val_iou, class_iou = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            self.history['val_class_iou'].append(class_iou)

            self.log_message(f"\nEpoch [{epoch + 1}/{self.config.epochs}]")
            self.log_message(f"  Train Loss: {train_loss:.4f}")
            self.log_message(f"  Val Loss: {val_loss:.4f}")
            self.log_message(f"  Val Mean IoU: {val_iou:.4f}")
            self.log_message(
                f"  Патологии IoU: Липо={class_iou[1]:.4f}, Инф={class_iou[2]:.4f}, Фиб={class_iou[3]:.4f}")
            self.log_message(f"  LR: {current_lr:.2e}, Время: {time.time() - start_time:.1f}с")

            is_best = val_iou > self.best_val_iou
            if is_best:
                self.best_val_iou = val_iou
                self.best_pathology_ious = class_iou.copy()
                best_epoch = epoch
                early_stopping_counter = 0
                self.save_checkpoint(epoch, val_loss, val_iou, is_best=True)
                self.log_message(f"  ✅ Новая лучшая модель! Mean IoU={self.best_val_iou:.4f}")
            else:
                early_stopping_counter += 1
                self.save_checkpoint(epoch, val_loss, val_iou, is_best=False)

            if early_stopping_counter >= self.config.early_stopping_patience:
                self.log_message(f"\n🛑 РАННЯЯ ОСТАНОВКА на эпохе {epoch + 1}")
                break

            if (epoch + 1) % 10 == 0:
                plot_training_history(self.history, os.path.join(self.save_dir, 'training_history.png'),
                                      self.best_val_iou)

        plot_training_history(self.history, os.path.join(self.save_dir, 'training_history.png'), self.best_val_iou)

        with open(os.path.join(self.save_dir, 'training_history.json'), 'w') as f:
            json.dump(self.history, f, indent=2)

        self.log_message(f"\n{'=' * 70}")
        self.log_message(f"📊 ЛУЧШИЕ РЕЗУЛЬТАТЫ SimpleDeepLabV3+:")
        self.log_message(f"   Val Mean IoU: {self.best_val_iou:.4f} (эпоха {best_epoch + 1})")
        self.log_message(f"   Липодистрофия IoU: {self.best_pathology_ious[1]:.4f}")
        self.log_message(f"   Инфильтрация IoU: {self.best_pathology_ious[2]:.4f}")
        self.log_message(f"   Фиброз IoU: {self.best_pathology_ious[3]:.4f}")
        self.log_message(f"{'=' * 70}")

        return self.best_val_iou


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()
    if args.epochs:
        config.epochs = args.epochs
    trainer = DeepLabTrainer(config)
    trainer.train()