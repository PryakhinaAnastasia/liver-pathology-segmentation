import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, ignore_index=255, weight=None):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.weight = weight

    def forward(self, inputs, targets):
        if inputs.shape[2:] != targets.shape[1:]:
            inputs = F.interpolate(inputs, size=targets.shape[1:], mode='bilinear', align_corners=False)

        inputs_softmax = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()

        # Вычисляем Dice для каждого класса
        intersection = torch.sum(inputs_softmax * targets_one_hot, dim=(2, 3))
        union = torch.sum(inputs_softmax, dim=(2, 3)) + torch.sum(targets_one_hot, dim=(2, 3))

        dice_coefficient = (2. * intersection + self.smooth) / (union + self.smooth)

        # Взвешиваем классы (исключаем фон)
        dice_per_class = dice_coefficient[:, 1:]  # Пропускаем фон (класс 0)

        if self.weight is not None:
            # Проверяем размер весов
            if self.weight.shape[0] == dice_per_class.shape[1]:
                dice_per_class = dice_per_class * self.weight.view(1, -1)

        dice_loss = 1 - dice_per_class.mean()

        return dice_loss


class FocalLoss(nn.Module):
    """Focal Loss для несбалансированных классов"""

    def __init__(self, alpha=None, gamma=2.0, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)

        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            # alpha должен быть тензором размером [num_classes]
            alpha_weight = self.alpha.to(inputs.device)
            # Создаем маску для правильного применения весов
            alpha_mask = alpha_weight[targets]
            focal_loss = alpha_mask * focal_loss

        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """Комбинированный loss с весами для классов"""

    def __init__(self, ce_weight=1.0, dice_weight=1.0, focal_weight=0.5,
                 num_classes=4, class_weights=None):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.num_classes = num_classes

        # 🔥 ДОБАВЛЕНО: Поддержка оптимизированных весов из анализа данных
        if class_weights is None:
            # По умолчанию: больше вес для фиброза и инфильтрации
            class_weights = torch.tensor([0.1, 0.7, 0.8, 1.0], dtype=torch.float32)
        elif isinstance(class_weights, dict):
            # Если передали словарь, конвертируем в тензор
            class_weights = torch.tensor(
                [class_weights.get(i, 1.0) for i in range(num_classes)],
                dtype=torch.float32
            )
        elif isinstance(class_weights, torch.Tensor):
            # Если уже тензор, используем как есть
            class_weights = class_weights.detach().clone().to(torch.float32)
        else:
            # Для списка или numpy массива
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        # Сохраняем веса
        self.class_weights = class_weights

        # CE loss с весами для всех классов (включая фон)
        self.ce_loss = nn.CrossEntropyLoss(
            weight=self.class_weights,
            ignore_index=255
        )

        # Dice loss с весами только для патологий (без фона)
        dice_weights = self.class_weights[1:] if self.class_weights.shape[0] > 1 else None
        self.dice_loss = DiceLoss(weight=dice_weights)

        # Focal loss с весами для всех классов
        self.focal_loss = FocalLoss(alpha=self.class_weights, gamma=2.0)

        # 🔥 ДОБАВЛЕНО: Сохраняем используемые веса для информации
        self.used_class_weights = class_weights

    def forward(self, inputs, targets):
        # Проверяем значения targets
        if torch.any(targets >= inputs.shape[1]):
            print(f"⚠️  Внимание: targets содержат значения >= {inputs.shape[1]}")
            print(f"   Уникальные значения: {torch.unique(targets)}")
            targets = torch.clamp(targets, 0, inputs.shape[1] - 1)

        # Убедимся, что targets имеет тип Long
        if targets.dtype != torch.long:
            targets = targets.long()

        ce_loss = self.ce_loss(inputs, targets)
        dice_loss = self.dice_loss(inputs, targets)
        focal_loss = self.focal_loss(inputs, targets)

        total_loss = (self.ce_weight * ce_loss +
                      self.dice_weight * dice_loss +
                      self.focal_weight * focal_loss)

        return total_loss, {'ce': ce_loss.item(), 'dice': dice_loss.item(), 'focal': focal_loss.item()}

    def update_class_weights(self, new_weights):
        """Обновляет веса классов"""
        if isinstance(new_weights, list) or isinstance(new_weights, np.ndarray):
            new_weights = torch.tensor(new_weights, dtype=torch.float32)
        elif isinstance(new_weights, torch.Tensor):
            new_weights = new_weights.detach().clone().to(torch.float32)

        self.class_weights = new_weights
        self.ce_loss.weight = self.class_weights.to(self.ce_loss.weight.device)
        self.focal_loss.alpha = self.class_weights.to(
            self.focal_loss.alpha.device if self.focal_loss.alpha is not None else 'cpu')

        # Обновляем Dice weights (только для патологий)
        dice_weights = self.class_weights[1:] if self.class_weights.shape[0] > 1 else None
        self.dice_loss.weight = dice_weights.to(self.dice_loss.weight.device) if dice_weights is not None else None


class PartialMaskLoss(nn.Module):
    """Loss для partial масок (без липодистрофии)"""

    def __init__(self, num_classes=4):
        super().__init__()
        self.num_classes = num_classes
        # Используем веса, но игнорируем липодистрофию в partial масках
        class_weights = torch.tensor([0.1, 0.0, 0.8, 0.4], dtype=torch.float32)  # Вес липодистрофии = 0
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)

    def forward(self, inputs, targets, is_partial_mask):
        """
        inputs: [N, C, H, W]
        targets: [N, H, W]
        is_partial_mask: bool или тензор [N]
        """
        # Убедимся, что targets имеет тип Long
        if targets.dtype != torch.long:
            targets = targets.long()

        # Просто используем CE loss с нулевым весом для липодистрофии
        loss = self.ce_loss(inputs, targets)
        return loss


class ConsistencyLoss(nn.Module):
    def __init__(self, consistency_type='mse'):
        super(ConsistencyLoss, self).__init__()
        self.consistency_type = consistency_type

    def forward(self, predictions_weak, predictions_strong):
        if self.consistency_type == 'mse':
            probs_weak = F.softmax(predictions_weak, dim=1)
            probs_strong = F.softmax(predictions_strong, dim=1)
            loss = F.mse_loss(probs_weak, probs_strong)
        else:
            raise ValueError(f"Unknown consistency type: {self.consistency_type}")
        return loss


class MorphologySpecificLoss(nn.Module):
    """Специальный loss для морфологических изображений"""

    def __init__(self, num_classes=4):
        super().__init__()
        self.num_classes = num_classes

        # Разные loss для разных патологий
        self.combined_loss = CombinedLoss(
            ce_weight=0.7,
            dice_weight=0.8,
            focal_weight=0.5,
            num_classes=num_classes,
            class_weights=[0.1, 0.3, 0.8, 0.4]  # Максимальный вес для инфильтрации
        )

    def forward(self, inputs, targets, images=None):
        total_loss, loss_components = self.combined_loss(inputs, targets)

        # Дополнительный penalty за путаницу между фиброза и инфильтрации
        probs = F.softmax(inputs, dim=1)

        # Penalize одновременную активацию фиброза и инфильтрации в одной точке
        fibrosis_infiltration_overlap = (probs[:, 2, :, :] * probs[:, 3, :, :]).mean()
        overlap_penalty = fibrosis_infiltration_overlap * 0.1

        return total_loss + overlap_penalty, loss_components


# Упрощенная версия для отладки
class SimpleCombinedLoss(nn.Module):
    """Упрощенный комбинированный loss для отладки"""

    def __init__(self, num_classes=4):
        super().__init__()
        self.num_classes = num_classes
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()

    def forward(self, inputs, targets):
        # Убедимся, что targets имеет тип Long
        if targets.dtype != torch.long:
            targets = targets.long()

        ce_loss = self.ce_loss(inputs, targets)
        dice_loss = self.dice_loss(inputs, targets)

        total_loss = ce_loss + dice_loss

        return total_loss, {'ce': ce_loss.item(), 'dice': dice_loss.item(), 'focal': 0.0}


class AdaptiveLoss(nn.Module):
    """Адаптивный loss, который подстраивает веса классов во время обучения на основе метрик"""

    def __init__(self, num_classes=4, base_weights=None, adaptation_rate=0.1, min_weight=0.1, max_weight=3.0):
        super().__init__()
        self.num_classes = num_classes
        self.adaptation_rate = adaptation_rate
        self.min_weight = min_weight
        self.max_weight = max_weight

        # Базовые веса (на основе анализа данных из лога)
        if base_weights is None:
            self.base_weights = torch.tensor([0.5, 0.7, 0.4, 1.5], dtype=torch.float32)
        elif isinstance(base_weights, torch.Tensor):
            self.base_weights = base_weights.detach().clone().to(torch.float32)
        else:
            self.base_weights = torch.tensor(base_weights, dtype=torch.float32)

        # Текущие веса (начинаем с базовых)
        self.current_weights = self.base_weights.clone()

        # История весов для отслеживания
        self.weight_history = [self.current_weights.clone().tolist()]
        self.iou_history = {i: [] for i in range(num_classes)}
        self.current_epoch = 0

        # Инициализируем CombinedLoss с начальными весами
        self.combined_loss = CombinedLoss(
            ce_weight=1.0,
            dice_weight=1.0,
            focal_weight=0.5,
            num_classes=num_classes,
            class_weights=self.current_weights
        )

        # Информация о последних метриках
        self.last_ious = None

    def forward(self, inputs, targets):
        """Вычисляет loss с текущими весами"""
        return self.combined_loss(inputs, targets)

    def update_weights(self, epoch, metrics):
        """Обновляет веса классов на основе метрик последней эпохи"""
        self.current_epoch = epoch

        # Сохраняем IoU для истории
        if 'pathology_iou' in metrics:
            for class_id, iou in metrics['pathology_iou'].items():
                self.iou_history[class_id].append(iou)

        # Если это первые эпохи, не адаптируем веса
        if epoch < 5:
            return

        # Получаем последние IoU (средние за несколько последних эпох)
        recent_ious = self._get_recent_ious(window_size=3)
        if recent_ious is None:
            return

        # Вычисляем новые веса на основе IoU
        new_weights = self._calculate_new_weights(recent_ious)

        # Плавное обновление весов
        for i in range(self.num_classes):
            delta = new_weights[i] - self.current_weights[i]
            self.current_weights[i] += self.adaptation_rate * delta
            self.current_weights[i] = max(self.min_weight, min(self.max_weight, self.current_weights[i]))

        # Обновляем веса в CombinedLoss
        self.combined_loss.update_class_weights(self.current_weights)

        # Сохраняем историю
        self.weight_history.append(self.current_weights.clone().tolist())

        # Логируем изменение весов
        if epoch % 10 == 0:
            print(f"\n🔧 AdaptiveLoss (эпоха {epoch}):")
            print("   Старые веса:", [f"{w:.3f}" for w in self.base_weights.tolist()])
            print("   Текущие веса:", [f"{w:.3f}" for w in self.current_weights.tolist()])
            print("   Последние IoU:", {k: f"{v:.3f}" for k, v in recent_ious.items() if k > 0})

    def _get_recent_ious(self, window_size=3):
        """Получает средние IoU за последние window_size эпох"""
        if len(self.iou_history[1]) < window_size:
            return None

        recent_ious = {}
        for class_id in range(1, self.num_classes):  # Пропускаем фон
            if len(self.iou_history[class_id]) >= window_size:
                recent_values = self.iou_history[class_id][-window_size:]
                recent_ious[class_id] = np.mean(recent_values)

        return recent_ious if recent_ious else None

    def _calculate_new_weights(self, recent_ious):
        """Вычисляет новые веса на основе IoU"""
        new_weights = self.base_weights.clone().tolist()

        # Целевой IoU, к которому стремимся
        target_ious = {
            1: 0.5,  # Липодистрофия (средняя сложность)
            2: 0.6,  # Инфильтрация (самая частая)
            3: 0.4  # Фиброз (самый сложный)
        }

        # Адаптируем веса
        for class_id, current_iou in recent_ious.items():
            if class_id < len(new_weights):
                target_iou = target_ious.get(class_id, 0.5)

                # Если IoU ниже целевого, увеличиваем вес
                if current_iou < target_iou:
                    deficit = target_iou - current_iou
                    # Коэффициент усиления: чем больше дефицит, тем больше усиливаем
                    boost = 1.0 + (deficit / target_iou) * 2.0
                    new_weights[class_id] *= boost

                # Если IoU выше целевого, можно немного уменьшить вес
                elif current_iou > target_iou * 1.2:  # На 20% выше цели
                    excess = current_iou - target_iou
                    reduction = 1.0 - (excess / current_iou) * 0.5
                    new_weights[class_id] *= reduction

        return torch.tensor(new_weights, dtype=torch.float32)

    def get_weight_history(self):
        """Возвращает историю изменения весов"""
        return self.weight_history

    def get_current_weights(self):
        """Возвращает текущие веса"""
        return self.current_weights.clone().tolist()

    def reset_to_base_weights(self):
        """Сбрасывает веса к базовым значениям"""
        self.current_weights = self.base_weights.clone()
        self.combined_loss.update_class_weights(self.current_weights)
        print("🔄 Веса сброшены к базовым значениям")


def get_loss(loss_name, **kwargs):
    loss_name = loss_name.lower()

    if loss_name == 'dice':
        return DiceLoss(**kwargs)
    elif loss_name == 'ce':
        return nn.CrossEntropyLoss(**kwargs)
    elif loss_name == 'focal':
        return FocalLoss(**kwargs)
    elif loss_name == 'combined':
        return CombinedLoss(**kwargs)
    elif loss_name == 'morphology':
        return MorphologySpecificLoss(**kwargs)
    elif loss_name == 'consistency':
        return ConsistencyLoss(**kwargs)
    elif loss_name == 'partial':
        return PartialMaskLoss(**kwargs)
    elif loss_name == 'simple':
        return SimpleCombinedLoss(**kwargs)
    elif loss_name == 'adaptive':
        return AdaptiveLoss(**kwargs)
    else:
        print(f"⚠️  Loss '{loss_name}' не найден, используем SimpleCombinedLoss")
        return SimpleCombinedLoss(**kwargs)