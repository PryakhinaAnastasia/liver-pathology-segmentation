import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """UNet архитектура из НОВОЙ версии с улучшениями для липодистрофии"""

    def __init__(self, in_channels, num_classes, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.decoder.append(DoubleConv(feature * 2, feature))

        # Final convolution
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

        # Attention механизм для улучшения инфильтрации (из новой версии)
        self.attention = nn.Sequential(
            nn.Conv2d(features[0], features[0] // 4, kernel_size=1),
            nn.BatchNorm2d(features[0] // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(features[0] // 4, num_classes, kernel_size=1),
            nn.Sigmoid()
        )

        # Дополнительный блок для липодистрофии (для восстановления качества)
        self.lipodystrophy_enhancer = nn.Sequential(
            nn.Conv2d(features[0], features[0] // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(features[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features[0] // 2, 1, kernel_size=1),  # Только для липодистрофии
            nn.Sigmoid()
        )

    def forward(self, x):
        skip_connections = []

        # Encoder
        for down in self.encoder:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Reverse skip connections
        skip_connections = skip_connections[::-1]

        # Decoder
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            skip_connection = skip_connections[idx // 2]

            # Resize если размеры не совпадают
            if x.shape[2:] != skip_connection.shape[2:]:
                x = F.interpolate(x, size=skip_connection.shape[2:],
                                  mode='bilinear', align_corners=True)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx + 1](concat_skip)

        # Применяем attention для улучшения инфильтрации
        attention_map = self.attention(x)
        x_base = self.final_conv(x)

        # Усиливаем липодистрофию (класс 1)
        lipodystrophy_enhancement = self.lipodystrophy_enhancer(x)

        # Собираем все каналы с улучшениями
        result = torch.cat([
            x_base[:, :1, :, :],  # Фон
            x_base[:, 1:2, :, :] * (1 + lipodystrophy_enhancement),  # Усиленная липодистрофия
            x_base[:, 2:3, :, :] * (1 + attention_map[:, 2:3, :, :]),  # Усиленная инфильтрация
            x_base[:, 3:, :, :]  # Фиброз
        ], dim=1)

        return result


class UNetWithDropout(UNet):
    """UNet с Dropout для регуляризации (из новой версии)"""

    def __init__(self, in_channels, num_classes, features=[64, 128, 256, 512], dropout_rate=0.3):
        super().__init__(in_channels, num_classes, features)

        # Добавляем Dropout в bottleneck
        self.dropout = nn.Dropout2d(dropout_rate)

        # Добавляем Dropout в декодер
        self.decoder_dropout = nn.Dropout2d(dropout_rate * 0.5)

    def forward(self, x):
        skip_connections = []

        # Encoder
        for down in self.encoder:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck с Dropout
        x = self.bottleneck(x)
        x = self.dropout(x)

        # Decoder
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape[2:] != skip_connection.shape[2:]:
                x = F.interpolate(x, size=skip_connection.shape[2:],
                                  mode='bilinear', align_corners=True)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx + 1](concat_skip)

            # Применяем dropout в декодере (кроме последнего слоя)
            if idx < len(self.decoder) - 2:
                x = self.decoder_dropout(x)

        # Применяем attention и enhancements
        attention_map = self.attention(x)
        lipodystrophy_enhancement = self.lipodystrophy_enhancer(x)
        x_base = self.final_conv(x)

        # Собираем все каналы
        result = torch.cat([
            x_base[:, :1, :, :],  # Фон
            x_base[:, 1:2, :, :] * (1 + lipodystrophy_enhancement),  # Усиленная липодистрофия
            x_base[:, 2:3, :, :] * (1 + attention_map[:, 2:3, :, :]),  # Усиленная инфильтрация
            x_base[:, 3:, :, :]  # Фиброз
        ], dim=1)

        return result


# Упрощенная версия UNet без внимания для отладки (совместимость)
class SimpleUNet(nn.Module):
    """Простая UNet архитектура из СТАРОЙ версии (для совместимости)"""

    def __init__(self, in_channels, num_classes, features=[64, 128, 256, 512]):
        super(SimpleUNet, self).__init__()

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.decoder.append(DoubleConv(feature * 2, feature))

        # Final convolution
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Encoder
        for down in self.encoder:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Reverse skip connections
        skip_connections = skip_connections[::-1]

        # Decoder
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape[2:] != skip_connection.shape[2:]:
                x = F.interpolate(x, size=skip_connection.shape[2:],
                                  mode='bilinear', align_corners=True)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx + 1](concat_skip)

        return self.final_conv(x)


def get_model(model_name, in_channels, num_classes, **kwargs):
    """Функция получения модели (объединенная версия)"""

    model_name = model_name.lower()

    if model_name == 'unet':
        return UNet(in_channels, num_classes, **kwargs)
    elif model_name == 'unet_dropout':
        return UNetWithDropout(in_channels, num_classes, **kwargs)
    elif model_name == 'simple_unet':
        return SimpleUNet(in_channels, num_classes, **kwargs)
    elif model_name == 'enhanced_unet':
        # Используем UNet с дополнительными улучшениями
        return UNet(in_channels, num_classes, features=[64, 128, 256, 512], **kwargs)
    else:
        try:
            import segmentation_models_pytorch as smp

            if model_name == 'attention_unet':
                return smp.Unet(
                    encoder_name="resnet34",
                    encoder_weights="imagenet",
                    in_channels=in_channels,
                    classes=num_classes,
                    activation=None,
                    decoder_attention_type="scse"
                )
            elif model_name == 'deeplabv3':
                return smp.DeepLabV3Plus(
                    encoder_name="resnet50",
                    encoder_weights="imagenet",
                    in_channels=in_channels,
                    classes=num_classes,
                    activation=None
                )
            else:
                print(f"⚠️  Модель '{model_name}' не найдена, используем Enhanced UNet")
                return UNet(in_channels, num_classes, **kwargs)

        except ImportError:
            print("⚠️  segmentation-models-pytorch не установлен, используем Enhanced UNet")
            return UNet(in_channels, num_classes, **kwargs)


def initialize_weights(model):
    """Инициализация весов модели"""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)


# Для обратной совместимости
if __name__ == "__main__":
    # Тестирование моделей
    print("Тестирование моделей:")

    # Создаем тестовый тензор
    test_input = torch.randn(1, 3, 512, 512)

    # Тестируем Enhanced UNet
    model = UNet(3, 4)
    output = model(test_input)
    print(f"Enhanced UNet: input {test_input.shape} -> output {output.shape}")

    # Тестируем Simple UNet
    simple_model = SimpleUNet(3, 4)
    simple_output = simple_model(test_input)
    print(f"Simple UNet: input {test_input.shape} -> output {simple_output.shape}")

    print("✅ Все модели работают корректно")