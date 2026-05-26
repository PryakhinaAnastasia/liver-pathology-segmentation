import torch
import os
import numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F

from models import get_model
from data_utils import get_enhanced_data_loaders
from config import config
from visualize import Visualizer


class Evaluator:
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.visualizer = Visualizer(config.results_path)

    def load_best_model(self):
        model_path = os.path.join(self.config.checkpoint_path, 'model_best.pth')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Модель не найдена: {model_path}")

        model = get_model(self.config.model_name, self.config.input_channels, self.config.num_classes)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['state_dict'])
        model.to(self.device)
        model.eval()

        print(f"✅ Модель загружена: {model_path}")
        return model

    def evaluate_on_dataset(self, model, dataloader, dataset_name="val"):
        model.eval()

        all_images = []
        all_masks = []
        all_predictions = []

        with torch.no_grad():
            for batch in dataloader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)

                outputs = model(images)
                probabilities = F.softmax(outputs, dim=1)
                _, predictions = torch.max(probabilities, dim=1)

                all_images.append(images.cpu())
                all_masks.append(masks.cpu())
                all_predictions.append(predictions.cpu())

        all_images = torch.cat(all_images)
        all_masks = torch.cat(all_masks)
        all_predictions = torch.cat(all_predictions)

        metrics = self.calculate_metrics(all_predictions, all_masks)

        print(f"\n=== Результаты на {dataset_name} ===")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        for i, iou in enumerate(metrics['class_iou']):
            class_name = config.class_names.get(i+1, f'Class {i+1}')
            print(f"IoU {class_name}: {iou:.4f}")

        return {
            'images': all_images,
            'masks': all_masks,
            'predictions': all_predictions,
            'metrics': metrics
        }

    def calculate_metrics(self, predictions, targets):
        predictions_np = predictions.numpy().flatten()
        targets_np = targets.numpy().flatten()

        accuracy = np.mean(predictions_np == targets_np)

        ious = []
        for class_id in range(1, self.config.num_classes):
            pred_mask = predictions_np == class_id
            target_mask = targets_np == class_id

            intersection = np.logical_and(pred_mask, target_mask).sum()
            union = np.logical_or(pred_mask, target_mask).sum()

            if union == 0:
                ious.append(0.0)
            else:
                ious.append(intersection / union)

        mean_iou = np.mean(ious) if ious else 0.0

        return {
            'accuracy': accuracy,
            'mean_iou': mean_iou,
            'class_iou': ious
        }

    def evaluate(self):
        model = self.load_best_model()
        data_loaders = get_enhanced_data_loaders(self.config)

        val_results = self.evaluate_on_dataset(model, data_loaders['val'], "val")

        self.visualizer.visualize_predictions(
            val_results['images'][:5],
            val_results['masks'][:5],
            val_results['predictions'][:5],
            "validation_results"
        )

        return val_results['metrics']


if __name__ == '__main__':
    evaluator = Evaluator(config)
    metrics = evaluator.evaluate()