import matplotlib.pyplot as plt
import torch
import os
import numpy as np
import cv2
from matplotlib.colors import ListedColormap
from PIL import Image
import matplotlib.patches as mpatches


class EnhancedVisualizer:
    """🔥 УЛУЧШЕННЫЙ визуализатор для морфологических изображений с гладкими масками"""

    def __init__(self, results_path):
        self.results_path = results_path
        os.makedirs(results_path, exist_ok=True)

        # ВАШИ ИЗНАЧАЛЬНЫЕ ЦВЕТА (как в config.py)
        self.pathology_colors_rgb = {
            0: (0, 0, 0),  # Фон - черный
            1: (51, 221, 255),  # Липодистрофия - ваш голубоватый
            2: (250, 50, 83),  # Инфильтрация - ваш розовато-красный
            3: (102, 255, 102)  # Фиброз - ваш светло-зеленый
        }

        # Имена классов
        self.class_names = {
            0: "Фон",
            1: "Липодистрофия",
            2: "Инфильтрация",
            3: "Фиброз"
        }

        # Создаем цветовую карту с ВАШИМИ цветами
        colors = ['black',
                  '#33ddff',  # Голубоватый
                  '#fa3253',  # Розовато-красный
                  '#66ff66']  # Светло-зеленый
        self.cmap = ListedColormap(colors)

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
            print(f"❌ Ошибка конвертации маски: {e}")
            return np.zeros(rgb_mask.shape[:2], dtype=np.uint8)

    def preserve_original_orientation(self, image_np, original_image_path=None):
        """Сохраняет оригинальную ориентацию изображения"""
        if original_image_path and os.path.exists(original_image_path):
            try:
                with Image.open(original_image_path) as img:
                    # Проверяем EXIF ориентацию
                    exif = img._getexif()
                    if exif:
                        orientation = exif.get(274, 1)  # 274 = EXIF ориентация

                        # Если изображение нужно повернуть
                        if orientation in [3, 6, 8]:
                            if orientation == 3:
                                # Поворот на 180 градусов
                                image_np = np.rot90(image_np, k=2)
                            elif orientation == 6:
                                # Поворот на 270 градусов
                                image_np = np.rot90(image_np, k=3)
                            elif orientation == 8:
                                # Поворот на 90 градусов
                                image_np = np.rot90(image_np, k=1)

                    # Также проверяем соотношение сторон
                    orig_width, orig_height = img.size
                    img_h, img_w = image_np.shape[:2]

                    # Если ориентация не совпадает (ширина/высота поменялись местами)
                    if (orig_width > orig_height) != (img_w > img_h):
                        # Поворачиваем на 90 градусов
                        image_np = np.rot90(image_np)

            except Exception as e:
                print(f"⚠️  Не удалось сохранить ориентацию: {e}")

        return image_np

    def visualize_predictions_with_comparison(self, images, true_masks, predictions, save_name='predictions_comparison',
                                              save_dir=None, postprocess=True, image_names=None,
                                              show_all_predictions=True):
        """🔥 УЛУЧШЕННАЯ ВИЗУАЛИЗАЦИЯ: Все патологии + реальные маски + чистые контуры"""

        num_samples = min(len(images) if images is not None else 0, 10)
        has_true_masks = true_masks is not None and len(true_masks) > 0

        # 🔥 ИСПРАВЛЕНИЕ 2: Определяем количество колонок
        if has_true_masks:
            fig, axes = plt.subplots(num_samples, 6, figsize=(30, 5 * num_samples))
        else:
            fig, axes = plt.subplots(num_samples, 4, figsize=(20, 5 * num_samples))

        if num_samples == 1:
            axes = axes.reshape(1, -1)

        for i in range(num_samples):
            col_idx = 0

            # 1. Original image
            img = images[i].permute(1, 2, 0).numpy()
            img = self.denormalize(img)

            if image_names and i < len(image_names):
                orig_path = self.find_original_image(image_names[i])
                img = self.preserve_original_orientation(img, orig_path)

            axes[i, col_idx].imshow(img)
            axes[i, col_idx].set_title(f'Исходное {i + 1}')
            axes[i, col_idx].axis('off')
            col_idx += 1

            # 2. True mask (если есть)
            if has_true_masks:
                true_mask = true_masks[i].numpy() if torch.is_tensor(true_masks[i]) else true_masks[i]

                if image_names and i < len(image_names):
                    orig_path = self.find_original_image(image_names[i])
                    true_mask = self.preserve_original_orientation(true_mask, orig_path)

                # 🔥 Показываем ВСЕ классы в реальной маске
                im_true = axes[i, col_idx].imshow(true_mask, cmap=self.cmap, vmin=0, vmax=3)
                axes[i, col_idx].set_title(f'Реальная маска {i + 1}')
                axes[i, col_idx].axis('off')
                col_idx += 1

            # 3. Prediction
            pred = predictions[i].numpy() if torch.is_tensor(predictions[i]) else predictions[i]
            if postprocess:
                # 🔥 ИСПРАВЛЕНИЕ 3: Усиленная постобработка с удалением мелких областей
                pred = self.enhanced_smooth_postprocess_with_min_area(pred)

            if image_names and i < len(image_names):
                orig_path = self.find_original_image(image_names[i])
                pred = self.preserve_original_orientation(pred, orig_path)

            # 🔥 ИСПРАВЛЕНИЕ 2: Проверяем, есть ли вообще предсказания
            unique_classes = np.unique(pred)
            if len(unique_classes) > 1 or (len(unique_classes) == 1 and unique_classes[0] != 0):
                # Есть предсказания, показываем их
                im_pred = axes[i, col_idx].imshow(pred, cmap=self.cmap, vmin=0, vmax=3)
                axes[i, col_idx].set_title(f'Предсказание {i + 1}')
            else:
                # Нет предсказаний, показываем пустую маску
                axes[i, col_idx].imshow(pred, cmap=self.cmap, vmin=0, vmax=3)
                axes[i, col_idx].set_title(f'Предсказание {i + 1} (нет патологий)')

            axes[i, col_idx].axis('off')
            col_idx += 1

            # 4. Overlay prediction с улучшенной прозрачностью
            # 🔥 Проверяем, есть ли что накладывать
            if np.any(pred > 0):
                overlay_pred = self.create_enhanced_overlay(img, pred, alpha=0.3)  # 🔥 БОЛЕЕ ПРОЗРАЧНО
                axes[i, col_idx].imshow(overlay_pred)
                axes[i, col_idx].set_title(f'Наложение (30%) {i + 1}')
            else:
                axes[i, col_idx].imshow(img)
                axes[i, col_idx].set_title(f'Наложение (нет патологий) {i + 1}')
            axes[i, col_idx].axis('off')
            col_idx += 1

            # 5. Thick contours overlay (жирные контуры всех патологий)
            # 🔥 Проверяем, есть ли контуры для отрисовки
            if np.any(pred > 0):
                contours_overlay = self.create_thick_contours_overlay_all_classes(img, pred)
                axes[i, col_idx].imshow(contours_overlay)
                axes[i, col_idx].set_title(f'Контуры всех классов {i + 1}')
            else:
                axes[i, col_idx].imshow(img)
                axes[i, col_idx].set_title(f'Контуры (нет патологий) {i + 1}')
            axes[i, col_idx].axis('off')
            col_idx += 1

            # 6. Comparison (ошибки) если есть истинная маска
            if has_true_masks:
                if np.any(true_mask > 0) or np.any(pred > 0):
                    error_mask = self.create_error_mask(true_mask, pred)
                    axes[i, col_idx].imshow(error_mask)
                    axes[i, col_idx].set_title(f'Ошибки {i + 1}')
                else:
                    axes[i, col_idx].imshow(img)
                    axes[i, col_idx].set_title(f'Ошибки (оба пустые) {i + 1}')
                axes[i, col_idx].axis('off')

        # Colorbar и легенда
        if num_samples > 0:
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = plt.colorbar(im_pred, cax=cbar_ax)
            cbar.set_ticks([0.5, 1.5, 2.5, 3.5])
            cbar.set_ticklabels(['Фон', 'Липодистрофия', 'Инфильтрация', 'Фиброз'])

            if has_true_masks:
                legend_elements = [
                    mpatches.Patch(color='red', label='False Negative (пропущено)'),
                    mpatches.Patch(color='blue', label='False Positive (ложное)'),
                    mpatches.Patch(color='green', label='True Positive (правильно)')
                ]
                fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.95, 0.95))

        plt.suptitle(f'Сравнение предсказаний модели с реальными масками\n{num_samples} изображений',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'{save_name}.png')
        else:
            save_path = os.path.join(self.results_path, f'{save_name}.png')

        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"🖼️  УЛУЧШЕННАЯ визуализация сохранена ({num_samples} изображений): {save_path}")
        if has_true_masks:
            print(f"   ✅ Включены реальные маски для сравнения")
        print(f"   ✅ Показаны ВСЕ патологии (липодистрофия, инфильтрация, фиброз)")
        print(f"   ✅ Наложения с прозрачностью 30%")
        print(f"   ✅ Контуры жирные и яркие для всех классов")
        print(f"   ✅ Удалены мелкие области (<100 пикселей)")

    def enhanced_smooth_postprocess_with_min_area(self, mask):
        """🔥 СИЛЬНО УЛУЧШЕННАЯ ПОСТОБРАБОТКА: Удаление мелких областей + гладкие контуры"""
        result = mask.copy().astype(np.uint8)

        # 🔥 ИСПРАВЛЕНИЕ 3: Более высокие пороги минимальной площади
        min_area_thresholds = {
            1: 150,  # Липодистрофия: минимум 150 пикселей (было 25)
            2: 300,  # Инфильтрация: минимум 300 пикселей (было 150)
            3: 200  # Фиброз: минимум 200 пикселей (было 120)
        }

        for class_id in [1, 2, 3]:
            class_mask = (result == class_id).astype(np.uint8)

            if np.sum(class_mask) > 0:
                # 🔥 ШАГ 1: УДАЛЕНИЕ МЕЛКИХ ОБЛАСТЕЙ (ОСНОВНОЕ ИСПРАВЛЕНИЕ)
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    class_mask, connectivity=8
                )

                min_area = min_area_thresholds.get(class_id, 100)

                # Создаем чистую маску только с большими областями
                cleaned_mask = np.zeros_like(class_mask)
                for label in range(1, num_labels):
                    if stats[label, cv2.CC_STAT_AREA] >= min_area:
                        cleaned_mask[labels == label] = 255

                # Если после очистки ничего не осталось, пропускаем этот класс
                if np.sum(cleaned_mask) == 0:
                    # Удаляем все пиксели этого класса из результата
                    result[result == class_id] = 0
                    continue

                class_mask = cleaned_mask

                # 🔥 ШАГ 2: МОРФОЛОГИЧЕСКИЕ ОПЕРАЦИИ ДЛЯ ГЛАДКИХ КОНТУРОВ
                kernel = np.ones((3, 3), np.uint8)

                if class_id == 1:  # Липодистрофия
                    class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                    class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)
                    class_mask = cv2.medianBlur(class_mask, 5)

                elif class_id == 2:  # Инфильтрация
                    class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                    class_mask = cv2.dilate(class_mask, kernel, iterations=1)
                    class_mask = cv2.GaussianBlur(class_mask, (5, 5), 1.0)
                    _, class_mask = cv2.threshold(class_mask, 127, 255, cv2.THRESH_BINARY)

                elif class_id == 3:  # Фиброз
                    class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel, iterations=2)
                    class_mask = cv2.dilate(class_mask, kernel, iterations=1)
                    class_mask = cv2.erode(class_mask, kernel, iterations=1)
                    class_mask = cv2.medianBlur(class_mask, 5)

            # 🔥 ШАГ 3: ДОПОЛНИТЕЛЬНАЯ ОЧИСТКА (на всякий случай)
            # Еще раз удаляем мелкие области после морфологических операций
            if np.sum(class_mask) > 0:
                num_labels2, labels2, stats2, _ = cv2.connectedComponentsWithStats(
                    class_mask, connectivity=8
                )
                final_mask = np.zeros_like(class_mask)
                for label in range(1, num_labels2):
                    if stats2[label, cv2.CC_STAT_AREA] >= (min_area // 2):  # Половина порога
                        final_mask[labels2 == label] = 255
                class_mask = final_mask

            # 🔥 ШАГ 4: ЗАМЕНА В ИСХОДНОЙ МАСКЕ
            # Сначала удаляем старые пиксели этого класса
            result[result == class_id] = 0
            # Затем добавляем очищенные
            result[class_mask > 0] = class_id

        return result

    def create_enhanced_overlay(self, image, mask, alpha=0.3):
        """🔥 УЛУЧШЕННОЕ НАЛОЖЕНИЕ: Более прозрачное с яркими контурами"""
        overlay = image.copy()

        # Конвертируем ваши цвета в диапазон 0-1
        colors_normalized = {}
        for class_id, color in self.pathology_colors_rgb.items():
            if class_id > 0:  # Только патологии
                colors_normalized[class_id] = np.array(color) / 255.0

        # 🔥 1. Сначала накладываем полупрозрачные области
        for class_id in [1, 2, 3]:
            class_mask = mask == class_id
            if np.sum(class_mask) > 0:
                color = colors_normalized[class_id]

                # Более прозрачное наложение
                for c in range(3):
                    overlay[:, :, c] = np.where(
                        class_mask,
                        overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                        overlay[:, :, c]
                    )

        # 🔥 2. Добавляем яркие контуры поверх
        for class_id in [1, 2, 3]:
            class_mask = mask == class_id
            if np.sum(class_mask) > 0:
                # Находим контуры
                contours, _ = cv2.findContours(
                    class_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # Рисуем жирные контуры (толщина 2 пикселя)
                color = self.pathology_colors_rgb[class_id]
                color_bgr = (color[2], color[1], color[0])  # RGB -> BGR для OpenCV

                # Конвертируем overlay в BGR для рисования контуров
                overlay_bgr = cv2.cvtColor((overlay * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

                for contour in contours:
                    # Упрощаем контур для более гладкого отображения
                    epsilon = 0.002 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)

                    # Рисуем жирный контур (толщина 3 пикселя)
                    cv2.drawContours(overlay_bgr, [approx], -1, color_bgr, 3)

                # Конвертируем обратно в RGB
                overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB) / 255.0

        return overlay

    def create_thick_contours_overlay_all_classes(self, image, mask, contour_thickness=3):
        """🔥 НАЛОЖЕНИЕ ЖИРНЫХ КОНТУРОВ ДЛЯ ВСЕХ КЛАССОВ"""
        overlay = image.copy()

        # Конвертируем overlay в BGR для OpenCV
        overlay_bgr = cv2.cvtColor((overlay * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # 🔥 ИСПРАВЛЕНИЕ 2: Рисуем контуры для ВСЕХ классов
        for class_id in [1, 2, 3]:
            class_mask = (mask == class_id).astype(np.uint8)
            if np.sum(class_mask) > 0:
                # Находим контуры
                contours, _ = cv2.findContours(
                    class_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # Цвет контура для этого класса
                color = self.pathology_colors_rgb[class_id]
                color_bgr = (color[2], color[1], color[0])  # RGB -> BGR

                for contour in contours:
                    # Упрощаем контур для гладкости
                    epsilon = 0.001 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)

                    # 🔥 Рисуем ОЧЕНЬ жирный контур
                    cv2.drawContours(overlay_bgr, [approx], -1, color_bgr, contour_thickness)

                    # 🔥 Добавляем внутренний более тонкий контур для объема
                    cv2.drawContours(overlay_bgr, [approx], -1, (255, 255, 255), 1)

        # Конвертируем обратно в RGB
        overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB) / 255.0

        return overlay

    def create_error_mask(self, true_mask, pred_mask):
        """Создает маску ошибок"""
        error_mask = np.zeros((*true_mask.shape, 3), dtype=np.float32)

        # False Negatives (красный) - есть в истине, нет в предсказании
        fn_mask = (true_mask > 0) & (pred_mask == 0)
        error_mask[fn_mask] = [1, 0, 0]  # Красный

        # False Positives (синий) - нет в истине, есть в предсказании
        fp_mask = (true_mask == 0) & (pred_mask > 0)
        error_mask[fp_mask] = [0, 0, 1]  # Синий

        # Правильные предсказания (зеленый)
        correct_mask = (true_mask > 0) & (pred_mask > 0) & (true_mask == pred_mask)
        error_mask[correct_mask] = [0, 1, 0]  # Зеленый

        return error_mask

    def find_original_image(self, image_name):
        """Находит путь к оригинальному изображению для проверки ориентации"""
        # Пробуем найти в разных местах
        possible_paths = [
            os.path.join(self.results_path, '..', 'data', 'test', 'image', image_name),
            os.path.join(self.results_path, '..', 'data', 'train_sup', 'image', image_name),
            os.path.join(self.results_path, '..', 'data', 'val', 'image', image_name),
            os.path.join(self.results_path, '..', 'data', 'train_unsup', 'image', image_name),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        # Пробуем с разными расширениями
        base_name = os.path.splitext(image_name)[0]
        for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.PNG', '.JPG']:
            for folder in ['test/image', 'train_sup/image', 'val/image', 'train_unsup/image']:
                path = os.path.join(self.results_path, '..', 'data', folder, base_name + ext)
                if os.path.exists(path):
                    return path

        return None

    def denormalize(self, image):
        """Денормализация изображения"""
        if torch.is_tensor(image):
            image = image.cpu().numpy()

        image = image.copy()
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        for i in range(3):
            image[:, :, i] = image[:, :, i] * std[i] + mean[i]

        return np.clip(image, 0, 1)

    def visualize_predictions(self, images, masks, predictions, save_name='predictions',
                              save_dir=None, postprocess=True, image_names=None, show_all=True):
        """Совместимость со старым кодом"""
        if masks is not None and len(masks) > 0:
            self.visualize_predictions_with_comparison(
                images, masks, predictions, save_name, save_dir, postprocess, image_names
            )
        else:
            # Если нет реальных масок, используем упрощенную версию
            self.visualize_predictions_with_comparison(
                images, None, predictions, save_name, save_dir, postprocess, image_names
            )

    def plot_training_history(self, history, save_name='training_history_detailed'):
        """Детальная визуализация истории обучения"""
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        fig.suptitle('Детальная история обучения', fontsize=16, fontweight='bold')

        # 1. Основные losses
        axes[0, 0].plot(history['train_sup_loss'], label='Supervised Loss',
                        color='blue', linewidth=2, alpha=0.8)
        axes[0, 0].plot(history['train_total_loss'], label='Total Loss',
                        color='black', linewidth=2, linestyle='--')
        axes[0, 0].set_xlabel('Эпоха')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Обучение: Основные Losses')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Unsupervised loss
        if history['train_unsup_loss'] and max(history['train_unsup_loss']) > 0:
            axes[0, 1].plot(history['train_unsup_loss'], label='Unsupervised Loss',
                            color='orange', linewidth=2)
            axes[0, 1].set_xlabel('Эпоха')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].set_title('Unsupervised Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # 3. Validation metrics
        axes[0, 2].plot(history['val_loss'], label='Validation Loss',
                        color='red', linewidth=2)
        axes[0, 2].set_xlabel('Эпоха')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].set_title('Валидация: Loss')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

        # 4. IoU общий
        axes[1, 0].plot(history['val_iou'], label='Mean IoU',
                        color='green', linewidth=2)
        axes[1, 0].set_xlabel('Эпоха')
        axes[1, 0].set_ylabel('IoU')
        axes[1, 0].set_title('Валидация: Mean IoU')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 5. IoU по патологиям
        if 'pathology_iou' in history:
            pathology_colors = {1: 'blue', 2: 'red', 3: 'green'}

            for pathology_id in [1, 2, 3]:
                if history['pathology_iou'][pathology_id]:
                    pathology_name = self.class_names[pathology_id]
                    color = pathology_colors[pathology_id]
                    axes[1, 1].plot(history['pathology_iou'][pathology_id],
                                    label=pathology_name, color=color, linewidth=2)
            axes[1, 1].set_xlabel('Эпоха')
            axes[1, 1].set_ylabel('IoU')
            axes[1, 1].set_title('IoU по патологиям')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        # 6. Learning rate
        axes[1, 2].plot(history['learning_rate'], color='purple', linewidth=2)
        axes[1, 2].set_xlabel('Эпоха')
        axes[1, 2].set_ylabel('Learning Rate')
        axes[1, 2].set_title('Learning Rate Schedule')
        axes[1, 2].set_yscale('log')
        axes[1, 2].grid(True, alpha=0.3)

        # 7. Loss comparison
        axes[2, 0].plot(history['train_sup_loss'], label='Train Loss', color='blue')
        axes[2, 0].plot(history['val_loss'], label='Val Loss', color='red')
        axes[2, 0].set_xlabel('Эпоха')
        axes[2, 0].set_ylabel('Loss')
        axes[2, 0].set_title('Сравнение Train/Val Loss')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)

        # 8. Components of loss
        if 'loss_components' in history:
            axes[2, 1].plot(history['loss_components'].get('ce', []), label='CE Loss', color='blue')
            axes[2, 1].plot(history['loss_components'].get('dice', []), label='Dice Loss', color='green')
            axes[2, 1].plot(history['loss_components'].get('focal', []), label='Focal Loss', color='orange')
            axes[2, 1].set_xlabel('Эпоха')
            axes[2, 1].set_ylabel('Loss')
            axes[2, 1].set_title('Компоненты Loss')
            axes[2, 1].legend()
            axes[2, 1].grid(True, alpha=0.3)

        # 9. Info
        axes[2, 2].axis('off')
        axes[2, 2].text(0.5, 0.5, 'Морфологическая сегментация\nПатологии печени\n\n'
                                  'Цвета патологий:\n'
                                  '• Липодистрофия - голубой\n'
                                  '• Инфильтрация - красный\n'
                                  '• Фиброз - зеленый',
                        horizontalalignment='center', verticalalignment='center',
                        fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, f'{save_name}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"📊 Детальная история сохранена: {save_name}.png")


# Для обратной совместимости
Visualizer = EnhancedVisualizer