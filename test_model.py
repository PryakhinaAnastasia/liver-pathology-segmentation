# test_model.py
import torch
import torch.nn.functional as F
import os
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import confusion_matrix

from models import UNet, SimpleUNet
from data_utils import LiverSegmentationDataset
from visualize import Visualizer
from config import config


def fix_mask(mask):
    if mask.dim() == 4:
        mask = mask.squeeze(1)
    if mask.shape[1] == 672 and mask.shape[2] == 512:
        mask = mask.permute(0, 2, 1)
    return mask.long()


def load_original_model(device):
    model_path = os.path.join(config.checkpoint_path, 'model_best.pth')
    if not os.path.exists(model_path):
        print(f"❌ Оригинальная модель не найдена: {model_path}")
        return None

    model = UNet(config.input_channels, config.num_classes)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print(f"✅ Оригинальная модель загружена")
    return model


def load_baseline_model(device):
    model_path = os.path.join(config.results_path, 'baseline', 'model_best.pth')
    if not os.path.exists(model_path):
        print(f"❌ Baseline модель не найдена: {model_path}")
        return None

    model = SimpleUNet(config.input_channels, config.num_classes)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print(f"✅ Baseline модель загружена")
    return model


def load_deeplab_model(device):
    """Загружает DeepLabV3+ модель (ТУ ЖЕ архитектуру, что обучали)"""
    model_path = os.path.join(config.results_path, 'deeplab', 'model_best.pth')
    if not os.path.exists(model_path):
        print(f"❌ DeepLabV3+ модель не найдена: {model_path}")
        return None

    # Используем ТУ ЖЕ архитектуру, что и при обучении
    try:
        from train_deeplab import SimpleDeepLabV3Plus

        model = SimpleDeepLabV3Plus(in_channels=3, num_classes=config.num_classes)

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()
        print(f"✅ DeepLabV3+ (SimpleDeepLabV3Plus) загружена")
        return model

    except ImportError as e:
        print(f"❌ Ошибка импорта SimpleDeepLabV3Plus: {e}")
        print("   Убедитесь, что файл train_deeplab.py содержит этот класс")
        return None


def test_model_on_test_set(model, model_name, device, visualizer, save_name):
    print(f"\n{'=' * 70}")
    print(f"Тестирование {model_name} на ТЕСТОВОЙ выборке")
    print(f"{'=' * 70}")

    dataset = LiverSegmentationDataset(
        os.path.join(config.data_path, 'test'),
        transform=config.val_transforms,
        has_masks=True,
        is_partial=False,
        original_size=False,
        config=config
    )

    print(f"📊 Тестовых изображений: {len(dataset)}")

    all_images = []
    all_predictions = []
    all_masks = []
    all_names = []

    with torch.no_grad():
        for batch in tqdm(dataset, desc=f"Testing {model_name}"):
            image = batch['image'].unsqueeze(0).to(device)
            mask = batch['mask'].unsqueeze(0).to(device)
            mask = fix_mask(mask)
            name = batch['name']

            output = model(image)
            pred = torch.argmax(output, dim=1)

            all_images.append(image.cpu())
            all_predictions.append(pred.cpu())
            all_masks.append(mask.cpu())
            all_names.append(name)

    all_images = torch.cat(all_images)
    all_predictions = torch.cat(all_predictions)
    all_masks = torch.cat(all_masks)

    # Визуализация
    print(f"\n🎨 Сохранение визуализации для {model_name}...")
    visualizer.visualize_predictions_with_comparison(
        all_images,
        all_masks,
        all_predictions,
        save_name=save_name,
        image_names=all_names,
        show_all_predictions=True
    )
    print(f"   ✅ Визуализация: results/{save_name}.png")

    # Метрики
    pred_np = all_predictions.numpy().flatten()
    mask_np = all_masks.numpy().flatten()

    cm = confusion_matrix(mask_np, pred_np, labels=range(config.num_classes))

    results = {}
    for class_id in range(config.num_classes):
        tp = cm[class_id, class_id]
        fn = cm[class_id, :].sum() - tp
        fp = cm[:, class_id].sum() - tp
        tn = cm.sum() - (tp + fp + fn)

        union = tp + fp + fn
        iou = tp / union if union > 0 else 0.0

        results[class_id] = {
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
            'IoU': iou,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0
        }

    mean_iou = np.mean([results[c]['IoU'] for c in range(1, config.num_classes)])

    print(f"\n{'=' * 80}")
    print(f"РЕЗУЛЬТАТЫ {model_name} НА ТЕСТОВОЙ ВЫБОРКЕ")
    print(f"{'=' * 80}")
    print(f"{'Класс':<20} {'TP':<8} {'FP':<8} {'FN':<8} {'TN':<8} {'IoU':<8} {'Чувств.':<10} {'Специф.':<10}")
    print(f"{'-' * 80}")

    for class_id in range(config.num_classes):
        class_name = config.class_names[class_id]
        r = results[class_id]
        print(
            f"{class_name:<20} {r['TP']:<8} {r['FP']:<8} {r['FN']:<8} {r['TN']:<8} {r['IoU']:<8.4f} {r['sensitivity']:<10.4f} {r['specificity']:<10.4f}")

    print(f"{'-' * 80}")
    print(f"{'Mean IoU (без фона)':<20} {'':<32} {mean_iou:<8.4f}")
    print(f"{'=' * 80}")

    return results, mean_iou


def main():
    print("=" * 70)
    print("ТЕСТИРОВАНИЕ МОДЕЛЕЙ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 70)

    device = config.device
    visualizer = Visualizer(config.results_path)

    all_results = {}

    # 1. Original
    model = load_original_model(device)
    if model:
        results, mean_iou = test_model_on_test_set(model, "Original UNet", device, visualizer, 'original_test_results')
        all_results['original'] = results
        all_results['original_mean_iou'] = mean_iou

    # 2. Baseline
    model = load_baseline_model(device)
    if model:
        results, mean_iou = test_model_on_test_set(model, "Baseline SimpleUNet", device, visualizer,
                                                   'baseline_test_results')
        all_results['baseline'] = results
        all_results['baseline_mean_iou'] = mean_iou

    # 3. DeepLabV3+ (правильная загрузка)
    model = load_deeplab_model(device)
    if model:
        results, mean_iou = test_model_on_test_set(model, "DeepLabV3+", device, visualizer, 'deeplab_test_results')
        all_results['deeplab'] = results
        all_results['deeplab_mean_iou'] = mean_iou

    # Сохраняем JSON
    json_path = os.path.join(config.results_path, 'test_results_all_models.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Сводная таблица
    print("\n" + "=" * 80)
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ НА ТЕСТОВОЙ ВЫБОРКЕ (IoU)")
    print("=" * 80)
    print(f"{'Модель':<25} {'Липодистрофия':<18} {'Инфильтрация':<18} {'Фиброз':<12} {'Mean IoU':<10}")
    print("-" * 80)

    if 'original' in all_results:
        lipo = all_results['original'][1]['IoU']
        inf = all_results['original'][2]['IoU']
        fib = all_results['original'][3]['IoU']
        print(
            f"{'Original UNet':<25} {lipo:<18.4f} {inf:<18.4f} {fib:<12.4f} {all_results['original_mean_iou']:<10.4f}")

    if 'baseline' in all_results:
        lipo = all_results['baseline'][1]['IoU']
        inf = all_results['baseline'][2]['IoU']
        fib = all_results['baseline'][3]['IoU']
        print(
            f"{'Baseline SimpleUNet':<25} {lipo:<18.4f} {inf:<18.4f} {fib:<12.4f} {all_results['baseline_mean_iou']:<10.4f}")

    if 'deeplab' in all_results:
        lipo = all_results['deeplab'][1]['IoU']
        inf = all_results['deeplab'][2]['IoU']
        fib = all_results['deeplab'][3]['IoU']
        print(f"{'DeepLabV3+':<25} {lipo:<18.4f} {inf:<18.4f} {fib:<12.4f} {all_results['deeplab_mean_iou']:<10.4f}")

    print("=" * 80)
    print("\n✅ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")


if __name__ == '__main__':
    main()