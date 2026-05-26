import torch
import torch.nn.functional as F
import os
import numpy as np
from torch import optim
from tqdm import tqdm
import time
import json
import argparse
from collections import Counter

from config import config
from models import get_model, initialize_weights
from data_utils import get_enhanced_data_loaders, safe_collate_fn
from losses import get_loss
from visualize import Visualizer


def fix_batch_tensors(batch):
    """Исправляет размеры тензоров в батче и типы данных"""
    # 🔥 УПРОЩЕННАЯ ВЕРСИЯ: Предполагаем, что размеры уже правильные

    # Обработка изображений
    if 'image' in batch:
        images = batch['image']

        # 🔥 Просто проверяем типы
        if images.dtype != torch.float32:
            batch['image'] = images.float()

    # 🔥 ВАЖНО: Обработка масок
    if 'mask' in batch:
        masks = batch['mask']

        # Гарантируем тип Long
        if masks.dtype != torch.long:
            batch['mask'] = masks.long()

    return batch


class ImprovedMorphologyTrainer:
    """Улучшенный тренер с адаптивными стратегиями обучения"""

    def __init__(self, config, use_data_analysis=True):
        self.config = config
        self.device = config.device
        self.use_data_analysis = use_data_analysis
        self.current_epoch = 0

        # ДОБАВЛЕНО: Анализ данных перед обучением
        if self.use_data_analysis:
            self._perform_data_analysis()

        # Модель
        self.model = get_model(config.model_name, config.input_channels,
                               config.num_classes).to(self.device)
        initialize_weights(self.model)

        # Loss функции
        self.supervised_loss_fn = get_loss('adaptive', num_classes=config.num_classes).to(self.device)
        self.unsupervised_loss_fn = get_loss('consistency')
        self.partial_loss_fn = get_loss('partial', num_classes=config.num_classes)

        # Оптимизатор
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.lr,
            epochs=config.epochs,
            steps_per_epoch=50,
            pct_start=0.2,
            anneal_strategy='cos',
            cycle_momentum=True,
            div_factor=25.0,
            final_div_factor=10000.0
        )

        # Визуализация
        self.visualizer = Visualizer(config.results_path)

        # История
        self.best_val_iou = 0.0
        self.best_pathology_ious = {1: 0.0, 2: 0.0, 3: 0.0}
        self.history = {
            'train_sup_loss': [], 'train_unsup_loss': [], 'train_total_loss': [],
            'val_loss': [], 'val_iou': [], 'learning_rate': [],
            'pathology_iou': {1: [], 2: [], 3: []},
            'loss_components': {'ce': [], 'dice': [], 'focal': [], 'boundary': []}
        }

        # Создаем файл для логирования
        self.log_file = os.path.join(config.results_path, 'improved_training_log.txt')
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write("УЛУЧШЕННОЕ ОБУЧЕНИЕ МОРФОЛОГИЧЕСКОЙ СЕГМЕНТАЦИИ\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Оптимизатор: AdamW с OneCycleLR\n")
            f.write(f"Начальный LR: {config.lr}\n")
            f.write(f"Warmup эпох: {int(config.epochs * 0.2)}\n")
            f.write("\n")

    def _perform_data_analysis(self):
        """Выполняет анализ данных и оптимизацию параметров"""
        print("\n" + "🔍" * 60)
        print("ВЫПОЛНЕНИЕ АНАЛИЗА ДАННЫХ ПЕРЕД ОБУЧЕНИЕМ")
        print("🔍" * 60)

        try:
            from data_utils import LiverSegmentationDataset

            train_dataset = LiverSegmentationDataset(
                os.path.join(self.config.data_path, 'train_sup'),
                transform=None,
                has_masks=True,
                is_partial=False,
                original_size=True,
                config=self.config
            )

            self.config.analyze_dataset_and_optimize(train_dataset)

        except Exception as e:
            print(f"⚠️ Ошибка при анализе данных: {e}")
            print("🔄 Продолжаем со стандартными параметрами")

    def log_message(self, message):
        """Записывает сообщение в лог файл"""
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(message + "\n")
        print(message)

    def apply_consistency_weight(self, epoch):
        """🔥 ИЗМЕНЕНО: Плавный ramp-up веса unsupervised loss - первые 10 эпох только supervised"""
        if epoch < 10:  # 🔥 ИЗМЕНЕНО: было 5, теперь 10
            return 0.0  # Первые 10 эпох только supervised

        elif epoch < 30:  # 🔥 ИЗМЕНЕНО: 20 эпох плавного наращивания
            # Линейный рост от 0 до полного веса
            progress = (epoch - 10) / 20.0  # от 0 до 1
            return self.config.unsupervised_loss_weight * progress

        else:
            return self.config.unsupervised_loss_weight  # полный вес

    def train_epoch(self, sup_loader, unsup_loader, epoch):
        """Одна эпоха обучения с улучшенными стратегиями"""
        self.model.train()
        total_sup_loss = 0.0
        total_unsup_loss = 0.0
        total_loss = 0.0
        loss_components = {'ce': 0.0, 'dice': 0.0, 'focal': 0.0, 'boundary': 0.0}

        consistency_weight = self.apply_consistency_weight(epoch)
        self.current_epoch = epoch

        sup_iter = iter(sup_loader)
        unsup_iter = iter(unsup_loader)
        num_batches = max(len(sup_loader), len(unsup_loader))

        pbar = tqdm(range(num_batches), desc=f'Epoch {epoch + 1}/{self.config.epochs}', leave=False)

        for batch_idx in pbar:
            # Получаем батчи
            try:
                sup_batch = next(sup_iter)
            except StopIteration:
                sup_iter = iter(sup_loader)
                sup_batch = next(sup_iter)

            try:
                unsup_batch = next(unsup_iter)
            except StopIteration:
                unsup_iter = iter(unsup_loader)
                unsup_batch = next(unsup_iter)

            # 🔥 ИСПРАВЛЕНИЕ: Фиксим размеры и типы данных в батчах
            sup_batch = fix_batch_tensors(sup_batch)
            unsup_batch = fix_batch_tensors(unsup_batch)

            # 🔥 ПРОВЕРКА РАЗМЕРОВ
            images_sup = sup_batch['image']
            masks_sup = sup_batch['mask']

            # Гарантируем правильные размеры
            if images_sup.shape[2:] != (512, 672):  # (H, W)
                images_sup = torch.nn.functional.interpolate(
                    images_sup,
                    size=(512, 672),
                    mode='bilinear',
                    align_corners=False
                )

            if masks_sup.shape[1:] != (512, 672):
                masks_sup = torch.nn.functional.interpolate(
                    masks_sup.unsqueeze(1).float(),
                    size=(512, 672),
                    mode='nearest'
                ).squeeze(1).long()

            # Переносим на устройство
            images_sup = images_sup.to(self.device)
            masks_sup = masks_sup.to(self.device).long()

            # SUPERVISED LOSS
            outputs_sup = self.model(images_sup)

            # Обновляем веса loss функции
            if hasattr(self.supervised_loss_fn, 'update_weights'):
                # Собираем все метрики из предыдущей эпохи
                metrics = {'pathology_iou': {}}
                for pathology_id in [1, 2, 3]:
                    if self.history['pathology_iou'][pathology_id]:
                        metrics['pathology_iou'][pathology_id] = self.history['pathology_iou'][pathology_id][-1]
                    else:
                        metrics['pathology_iou'][pathology_id] = 0.0

                if self.history['val_iou']:
                    metrics['val_iou'] = self.history['val_iou'][-1]

                self.supervised_loss_fn.update_weights(epoch, metrics)

            # Получаем is_partial из батча
            is_partial = sup_batch.get('is_partial', False)

            # Для partial масок используем специальный loss
            if isinstance(is_partial, (list, tuple)) and any(is_partial):
                sup_loss = 0
                for i in range(len(images_sup)):
                    if is_partial[i]:
                        loss = self.partial_loss_fn(
                            outputs_sup[i:i + 1],
                            masks_sup[i:i + 1],
                            True
                        )
                    else:
                        loss, components = self.supervised_loss_fn(
                            outputs_sup[i:i + 1],
                            masks_sup[i:i + 1]
                        )
                        for k, v in components.items():
                            if k in loss_components:
                                loss_components[k] += v
                    sup_loss += loss
                sup_loss = sup_loss / len(images_sup)
            else:
                sup_loss, components = self.supervised_loss_fn(outputs_sup, masks_sup)
                for k, v in components.items():
                    if k in loss_components:
                        loss_components[k] += v

            # UNSUPERVISED LOSS
            unsup_loss = 0.0
            if consistency_weight > 0:
                images_unsup = unsup_batch['image'].to(self.device)

                # 🔥 Проверяем размеры неразмеченных данных
                if images_unsup.shape[2:] != (512, 672):
                    images_unsup = torch.nn.functional.interpolate(
                        images_unsup,
                        size=(512, 672),
                        mode='bilinear',
                        align_corners=False
                    )

                with torch.no_grad():
                    weak_outputs = self.model(images_unsup)

                # Strong augmentation
                images_strong = self.strong_augmentation(images_unsup)
                strong_outputs = self.model(images_strong)

                unsup_loss = self.unsupervised_loss_fn(weak_outputs, strong_outputs)

            # Общий loss
            total_batch_loss = sup_loss + consistency_weight * unsup_loss

            # Backward pass
            self.optimizer.zero_grad()
            total_batch_loss.backward()

            # Adaptive gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0,
                norm_type=2
            )

            self.optimizer.step()

            # Обновляем scheduler
            if hasattr(self, 'scheduler'):
                self.scheduler.step()

            # Обновление истории
            total_sup_loss += sup_loss.item()
            total_unsup_loss += unsup_loss.item() if consistency_weight > 0 else 0.0
            total_loss += total_batch_loss.item()

            # Прогресс бар
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'Sup': f'{sup_loss.item():.4f}',
                'Unsup': f'{unsup_loss.item():.4f}' if consistency_weight > 0 else '0.0000',
                'CW': f'{consistency_weight:.3f}',
                'LR': f'{current_lr:.2e}'
            })

        # Усредняем компоненты loss
        num_samples = len(sup_loader)
        avg_loss_components = {k: v / max(num_samples, 1) for k, v in loss_components.items()}

        return (
            total_sup_loss / max(num_batches, 1),
            total_unsup_loss / max(num_batches, 1),
            total_loss / max(num_batches, 1),
            avg_loss_components
        )

    def strong_augmentation(self, images):
        """Сильная аугментация для неразмеченных данных"""
        if torch.rand(1) > 0.5:
            images = torch.flip(images, dims=[3])  # Horizontal flip

        # Color jitter
        if torch.rand(1) > 0.5:
            brightness = torch.rand(1) * 0.3 + 0.85
            images = images * brightness
            images = torch.clamp(images, 0, 1)

        return images

    def validate(self, val_loader):
        """Улучшенная валидация с детальными метриками"""
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        pathology_ious = {1: 0.0, 2: 0.0, 3: 0.0}
        pathology_counts = {1: 0, 2: 0, 3: 0}

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                # Фиксим размеры и типы батча
                batch = fix_batch_tensors(batch)

                images = batch['image']
                masks = batch['mask']

                # 🔥 Гарантируем правильные размеры
                if images.shape[2:] != (512, 672):
                    images = torch.nn.functional.interpolate(
                        images,
                        size=(512, 672),
                        mode='bilinear',
                        align_corners=False
                    )

                if masks.shape[1:] != (512, 672):
                    masks = torch.nn.functional.interpolate(
                        masks.unsqueeze(1).float(),
                        size=(512, 672),
                        mode='nearest'
                    ).squeeze(1).long()

                images = images.to(self.device)
                masks = masks.to(self.device).long()

                outputs = self.model(images)
                loss, _ = self.supervised_loss_fn(outputs, masks)

                probabilities = F.softmax(outputs, dim=1)
                predictions = torch.argmax(probabilities, dim=1)

                # Вычисляем метрики
                batch_iou, batch_pathology_ious = self.calculate_detailed_iou(predictions, masks)

                total_loss += loss.item()
                total_iou += batch_iou

                for pathology_id in pathology_ious:
                    pathology_ious[pathology_id] += batch_pathology_ious[pathology_id]
                    if batch_pathology_ious[pathology_id] > 0:
                        pathology_counts[pathology_id] += 1

        # Усредняем
        num_batches = len(val_loader)
        avg_loss = total_loss / max(num_batches, 1)
        avg_iou = total_iou / max(num_batches, 1)

        # Усредняем IoU по патологиям, где они есть
        avg_pathology_ious = {}
        for pathology_id in pathology_ious:
            if pathology_counts[pathology_id] > 0:
                avg_pathology_ious[pathology_id] = pathology_ious[pathology_id] / pathology_counts[pathology_id]
            else:
                avg_pathology_ious[pathology_id] = 0.0

        return avg_loss, avg_iou, avg_pathology_ious

    def calculate_detailed_iou(self, predictions, targets):
        """Вычисляет IoU для каждой патологии отдельно"""
        predictions_np = predictions.cpu().numpy()
        targets_np = targets.cpu().numpy()

        ious = []
        pathology_ious = {1: 0.0, 2: 0.0, 3: 0.0}

        for class_id in range(1, self.config.num_classes):
            pred_mask = predictions_np == class_id
            target_mask = targets_np == class_id

            intersection = np.logical_and(pred_mask, target_mask).sum()
            union = np.logical_or(pred_mask, target_mask).sum()

            if union == 0:
                if np.sum(pred_mask) == 0 and np.sum(target_mask) == 0:
                    iou = 1.0
                else:
                    iou = 0.0
            else:
                iou = intersection / union

            ious.append(iou)
            pathology_ious[class_id] = iou

        mean_iou = np.mean(ious) if ious else 0.0

        return mean_iou, pathology_ious

    def save_checkpoint(self, epoch, val_loss, val_iou, pathology_ious, loss_components, is_best=False):
        """Сохранение чекпоинта"""
        checkpoint = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if hasattr(self, 'scheduler') else None,
            'val_loss': val_loss,
            'val_iou': val_iou,
            'pathology_ious': pathology_ious,
            'loss_components': loss_components,
            'history': self.history,
            'config': vars(self.config)
        }

        # Сохраняем всегда последнюю модель
        last_path = os.path.join(self.config.checkpoint_path, 'model_last.pth')
        torch.save(checkpoint, last_path)

        # Сохраняем лучшую модель
        if is_best:
            best_path = os.path.join(self.config.checkpoint_path, 'model_best.pth')
            torch.save(checkpoint, best_path)

            # Обновляем лучшие IoU
            self.best_pathology_ious = pathology_ious.copy()

            self.log_message(f"\n🏆 НОВАЯ ЛУЧШАЯ МОДЕЛЬ (эпоха {epoch + 1}):")
            self.log_message(f"   Loss: {val_loss:.4f}")
            self.log_message(f"   Mean IoU: {val_iou:.4f}")
            self.log_message(f"   По патологиям:")
            for pathology_id, iou in pathology_ious.items():
                pathology_name = self.config.class_names[pathology_id]
                best_iou = self.best_pathology_ious[pathology_id]
                self.log_message(f"     {pathology_name}: {iou:.4f} (лучшее: {best_iou:.4f})")

    def train(self):
        """Основной цикл обучения"""
        self.log_message("🚀 НАЧАЛО УЛУЧШЕННОГО ОБУЧЕНИЯ")
        self.log_message("=" * 70)
        self.log_message(f"📱 Модель: {type(self.model).__name__}")
        self.log_message(f"📊 Классы: {self.config.num_classes}")
        self.log_message(f"📏 Размер обучения: {self.config.image_size}")
        self.log_message(f"🔄 Scheduler: OneCycleLR с warmup")
        self.log_message("=" * 70)

        # Получаем данные
        dataloaders = get_enhanced_data_loaders(self.config)
        sup_loader = dataloaders['sup']
        unsup_loader = dataloaders['unsup']
        val_loader = dataloaders['val']

        early_stopping_counter = 0
        best_epoch = 0

        for epoch in range(self.config.epochs):
            start_time = time.time()

            self.log_message(f'\n📈 Epoch [{epoch + 1}/{self.config.epochs}]')
            self.log_message('-' * 70)

            # Обучение
            train_sup_loss, train_unsup_loss, train_total_loss, loss_components = \
                self.train_epoch(sup_loader, unsup_loader, epoch)

            # Валидация
            val_loss, val_iou, pathology_ious = self.validate(val_loader)

            current_lr = self.optimizer.param_groups[0]['lr']

            # Сохранение истории
            self.history['train_sup_loss'].append(train_sup_loss)
            self.history['train_unsup_loss'].append(train_unsup_loss)
            self.history['train_total_loss'].append(train_total_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            self.history['learning_rate'].append(current_lr)

            for k, v in loss_components.items():
                if k in self.history['loss_components']:
                    self.history['loss_components'][k].append(v)

            for pathology_id, iou in pathology_ious.items():
                self.history['pathology_iou'][pathology_id].append(iou)

            # Вывод информации
            epoch_time = time.time() - start_time

            self.log_message(f'✅ Train Sup Loss: {train_sup_loss:.4f}')
            if train_unsup_loss > 0:
                self.log_message(f'✅ Train Unsup Loss: {train_unsup_loss:.4f}')
            self.log_message(f'✅ Train Total Loss: {train_total_loss:.4f}')
            self.log_message(f'✅ Val Loss: {val_loss:.4f}')
            self.log_message(f'✅ Val IoU: {val_iou:.4f}')
            self.log_message(f'✅ IoU по патологиям:')
            for pathology_id, iou in pathology_ious.items():
                pathology_name = self.config.class_names[pathology_id]
                self.log_message(f'     {pathology_name}: {iou:.4f}')
            self.log_message(f'✅ Learning Rate: {current_lr:.2e}')
            self.log_message(f'✅ Время эпохи: {epoch_time:.2f}с')

            # Компоненты loss
            self.log_message(f'✅ Компоненты Loss:')
            for k, v in loss_components.items():
                if v > 0:
                    self.log_message(f'     {k}: {v:.4f}')

            # Проверка лучшей модели
            is_best = val_iou > self.best_val_iou
            if is_best:
                self.best_val_iou = val_iou
                best_epoch = epoch
                early_stopping_counter = 0
                self.save_checkpoint(epoch, val_loss, val_iou, pathology_ious,
                                     loss_components, is_best=True)
            else:
                early_stopping_counter += 1
                self.save_checkpoint(epoch, val_loss, val_iou, pathology_ious,
                                     loss_components, is_best=False)

            # Ранняя остановка
            if early_stopping_counter >= self.config.early_stopping_patience:
                self.log_message(f"\n🛑 РАННЯЯ ОСТАНОВКА на эпохе {epoch + 1}")
                self.log_message(f"   Лучшая эпоха: {best_epoch + 1}")
                self.log_message(f"   Лучший IoU: {self.best_val_iou:.4f}")
                break

            # Визуализация
            if (epoch + 1) % 10 == 0 or epoch == 0:
                self.visualizer.plot_training_history(self.history)

            # Сохраняем историю в JSON
            history_path = os.path.join(self.config.results_path, 'improved_training_history.json')
            with open(history_path, 'w', encoding='utf-8') as f:
                json_history = {}
                for k, v in self.history.items():
                    if isinstance(v, dict):
                        json_history[k] = {sk: sv.tolist() if torch.is_tensor(sv) else sv
                                           for sk, sv in v.items()}
                    elif torch.is_tensor(v):
                        json_history[k] = v.tolist()
                    else:
                        json_history[k] = v
                json.dump(json_history, f, indent=2, ensure_ascii=False)

        self.log_message("\n🎊 ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        self.log_message("=" * 70)
        self.log_message(f"📊 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
        self.log_message(f"   Лучший Val IoU: {self.best_val_iou:.4f} (эпоха {best_epoch + 1})")
        self.log_message(f"   IoU по патологиям:")
        for pathology_id, best_iou in self.best_pathology_ious.items():
            pathology_name = self.config.class_names[pathology_id]
            self.log_message(f"     {pathology_name}: {best_iou:.4f}")

        # Финальная визуализация
        self.visualizer.plot_training_history(self.history)

        return self.best_val_iou


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-analysis', action='store_true', help='Отключить анализ данных')
    args = parser.parse_args()

    trainer = ImprovedMorphologyTrainer(config, use_data_analysis=not args.no_analysis)
    trainer.train()