import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import cv2
import numpy as np
import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import json


class SimpleCRNN(nn.Module):
    """
    Исправленная CRNN модель для распознавания автомобильных номеров
    """

    def __init__(self, num_chars, img_height=64, img_width=256):
        super(SimpleCRNN, self).__init__()
        self.img_height = img_height
        self.img_width = img_width

        # CNN часть
        # После каждого MaxPool2d: высота уменьшается в 2 раза, ширина тоже
        # 64 -> 32 -> 16 -> 8 -> 4 -> 2 (высота)
        # 256 -> 128 -> 64 -> 32 -> 16 -> 16 (ширина)

        self.cnn = nn.Sequential(
            # Conv Block 1: 1x64x256 -> 32x32x128
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32x128

            # Conv Block 2: 32x32x128 -> 64x16x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x16x64

            # Conv Block 3: 64x16x64 -> 128x8x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x8x32

            # Conv Block 4: 128x8x32 -> 256x4x32 (уменьшаем только высоту)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 256x4x32

            # Conv Block 5: 256x4x32 -> 512x2x32
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 512x2x32
        )

        # После CNN: 512 каналов, высота 2, ширина 32
        # features = 512 * 2 = 1024
        # sequence_length = 32

        # LSTM часть
        self.lstm_input_size = 512 * 2  # 1024
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        # Полносвязный слой
        self.fc = nn.Linear(512, num_chars)  # 2 * 256 = 512

        # Дропаут
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        # CNN forward
        x = self.cnn(x)  # [batch, 512, 2, 32]

        # Подготовка для LSTM
        batch_size, channels, height, width = x.size()
        x = x.view(batch_size, channels * height, width)  # [batch, 1024, 32]
        x = x.permute(0, 2, 1)  # [batch, 32, 1024] - sequence length = 32

        # LSTM forward
        x, _ = self.lstm(x)  # [batch, 32, 512]
        x = self.dropout(x)

        # Classification
        x = self.fc(x)  # [batch, 32, num_chars]
        x = x.permute(1, 0, 2)  # [32, batch, num_chars] для CTC loss

        # Log softmax для CTC
        x = F.log_softmax(x, dim=2)

        return x


class PlateDataset(Dataset):
    """Датасет для номерных знаков"""

    def __init__(self, data_dir, transform=None, img_size=(64, 256)):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.img_size = img_size

        # Собираем все изображения
        self.image_paths = []
        self.labels = []

        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

        for ext in extensions:
            for img_path in self.data_dir.glob(f'*{ext}'):
                plate_number = img_path.stem

                # Очищаем метку от лишних символов
                plate_number = self._clean_label(plate_number)

                if len(plate_number) >= 6:  # минимальная длина номера
                    self.image_paths.append(img_path)
                    self.labels.append(plate_number)

        print(f"📁 Загружено {len(self.image_paths)} изображений из {data_dir}")

        # Создаем алфавит
        self._create_alphabet()

    def _clean_label(self, label):
        """Очистка метки от посторонних символов"""
        # Удаляем все кроме букв и цифр российских номеров
        valid_chars = set('0123456789ABCEHKMOPTXY')
        cleaned = ''.join(c for c in label.upper() if c in valid_chars)
        return cleaned

    def _create_alphabet(self):
        """Создание алфавита"""
        all_chars = set()
        for label in self.labels:
            all_chars.update(label.upper())

        # Стандартный алфавит для российских номеров
        russian_plate_chars = '0123456789ABCEHKMOPTXY'
        self.alphabet = [c for c in russian_plate_chars if c in all_chars]

        if not self.alphabet:
            self.alphabet = list(russian_plate_chars)

        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.alphabet)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}

        print(f"📝 Алфавит ({len(self.alphabet)} символов): {''.join(self.alphabet)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        try:
            image = Image.open(img_path).convert('L')  # Grayscale

            if self.transform:
                image = self.transform(image)
            else:
                image = transforms.Resize(self.img_size)(image)
                image = transforms.ToTensor()(image)
                image = transforms.Normalize(mean=[0.5], std=[0.5])(image)

        except Exception as e:
            print(f"⚠️ Ошибка загрузки {img_path}: {e}")
            image = torch.zeros(1, *self.img_size)

        # Преобразуем метку в индексы
        label_indices = [self.char_to_idx.get(char, 0) for char in label]
        label_tensor = torch.tensor(label_indices, dtype=torch.long)

        return image, label_tensor, label

    def get_alphabet(self):
        return self.alphabet

    def get_char_to_idx(self):
        return self.char_to_idx

    def get_idx_to_char(self):
        return self.idx_to_char


class PlateRecognitionSystem:
    """Система для обучения и использования модели"""

    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        print(f"🖥️ Устройство: {self.device}")

        self.model = None
        self.alphabet = None
        self.char_to_idx = None
        self.idx_to_char = None

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)

    def train(self, train_dir, val_dir, test_dir=None,
              epochs=30, batch_size=64, learning_rate=0.001,
              save_path='plate_ocr_model.pth'):

        print("🚀 Начинаю обучение модели...")

        # Трансформации
        train_transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((64, 256)),
            transforms.RandomRotation(3),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        val_transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((64, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        # Загрузка датасетов
        print("📁 Загружаю датасеты...")
        train_dataset = PlateDataset(train_dir, transform=train_transform)
        val_dataset = PlateDataset(val_dir, transform=val_transform)

        # Используем алфавит из тренировочного датасета
        self.alphabet = train_dataset.get_alphabet()
        self.char_to_idx = train_dataset.get_char_to_idx()
        self.idx_to_char = train_dataset.get_idx_to_char()

        print(f"📝 Использую алфавит ({len(self.alphabet)} символов): {''.join(self.alphabet)}")

        # Создаем модель
        num_classes = len(self.alphabet) + 1
        self.model = SimpleCRNN(num_classes).to(self.device)

        # DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # На Windows ставим 0
            collate_fn=self.collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.collate_fn
        )

        # Оптимизатор и функция потерь
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        criterion = nn.CTCLoss(blank=0, zero_infinity=True)

        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0

        print(f"🎯 Начинаю обучение на {len(train_dataset)} тренировочных и {len(val_dataset)} валидационных образцах")

        for epoch in range(epochs):
            # Обучение
            self.model.train()
            train_loss = 0.0

            for batch_idx, (images, labels, target_lengths, input_lengths, _) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                target_lengths = target_lengths.to(self.device)
                input_lengths = input_lengths.to(self.device)

                optimizer.zero_grad()

                # Forward pass
                outputs = self.model(images)

                # CTC Loss
                loss = criterion(outputs, labels, input_lengths, target_lengths)

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5)
                optimizer.step()

                train_loss += loss.item()

                if batch_idx % 50 == 0:
                    print(
                        f'Epoch [{epoch + 1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}')

            avg_train_loss = train_loss / len(train_loader)

            # Валидация
            val_loss, val_accuracy = self.evaluate(val_loader)

            # Обновление learning rate
            scheduler.step()

            print(f'\n📊 Epoch [{epoch + 1}/{epochs}]:')
            print(f'   Train Loss: {avg_train_loss:.4f}')
            print(f'   Val Loss: {val_loss:.4f}')
            print(f'   Val Accuracy: {val_accuracy:.2f}%')
            print(f'   Learning Rate: {scheduler.get_last_lr()[0]:.6f}')

            # Сохранение лучшей модели
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model(save_path)
                patience_counter = 0
                print(f'   💾 Сохранена лучшая модель (loss: {val_loss:.4f})')
            else:
                patience_counter += 1

            # Ранняя остановка
            if patience_counter >= patience:
                print(f"🛑 Ранняя остановка: нет улучшений {patience} эпох подряд")
                break

        print("✅ Обучение завершено!")

        # Тестирование
        if test_dir and os.path.exists(test_dir):
            test_dataset = PlateDataset(test_dir, transform=val_transform)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=self.collate_fn
            )

            test_loss, test_accuracy = self.evaluate(test_loader)
            print(f"\n🧪 Тестовые результаты:")
            print(f'   Test Loss: {test_loss:.4f}')
            print(f'   Test Accuracy: {test_accuracy:.2f}%')

    def collate_fn(self, batch):
        """Функция для подготовки батча"""
        images, labels, texts = zip(*batch)

        images = torch.stack(images)

        target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
        labels = torch.cat(labels)

        # Для нашей архитектуры: после CNN ширина = 32
        input_lengths = torch.full((len(batch),), 32, dtype=torch.long)

        return images, labels, target_lengths, input_lengths, texts

    def evaluate(self, dataloader):
        """Оценка модели"""
        if self.model is None:
            return float('inf'), 0.0

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        criterion = nn.CTCLoss(blank=0, zero_infinity=True)

        with torch.no_grad():
            for images, labels, target_lengths, input_lengths, texts in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                target_lengths = target_lengths.to(self.device)
                input_lengths = input_lengths.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels, input_lengths, target_lengths)
                total_loss += loss.item()

                predictions = self.decode_predictions(outputs)

                for pred, true_text in zip(predictions, texts):
                    if pred == true_text:
                        correct += 1
                    total += 1

        avg_loss = total_loss / len(dataloader)
        accuracy = (correct / total) * 100 if total > 0 else 0

        return avg_loss, accuracy

    def decode_predictions(self, outputs):
        """Декодирование выходов модели"""
        _, max_indices = torch.max(outputs, dim=2)  # [seq_len, batch]
        max_indices = max_indices.permute(1, 0)  # [batch, seq_len]

        predictions = []
        for batch_idx in range(max_indices.size(0)):
            indices = max_indices[batch_idx].cpu().numpy()

            decoded_chars = []
            prev_char = -1

            for idx in indices:
                if idx != 0 and idx != prev_char:
                    if idx - 1 < len(self.alphabet):
                        decoded_chars.append(self.alphabet[idx - 1])
                prev_char = idx

            predictions.append(''.join(decoded_chars))

        return predictions

    def predict(self, image):
        """Предсказание для одного изображения"""
        if self.model is None:
            raise ValueError("Модель не загружена")

        self.model.eval()

        if isinstance(image, np.ndarray):
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = Image.fromarray(image)

        transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((64, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        image_tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            predictions = self.decode_predictions(outputs)

        return predictions[0] if predictions else ""

    def save_model(self, path):
        """Сохранение модели"""
        torch.save({
            'state_dict': self.model.state_dict(),
            'alphabet': self.alphabet,
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char,
            'config': {
                'num_classes': len(self.alphabet) + 1
            }
        }, path)

        print(f"💾 Модель сохранена: {path}")

    def load_model(self, path):
        """Загрузка модели"""
        if not os.path.exists(path):
            print(f"⚠️ Файл модели не найден: {path}")
            return False

        checkpoint = torch.load(path, map_location=self.device)

        self.alphabet = checkpoint['alphabet']
        self.char_to_idx = checkpoint['char_to_idx']
        self.idx_to_char = checkpoint['idx_to_char']

        num_classes = len(self.alphabet) + 1
        self.model = SimpleCRNN(num_classes).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()

        print(f"✅ Модель загружена: {path}")
        print(f"📝 Алфавит ({len(self.alphabet)} символов): {''.join(self.alphabet)}")

        return True


def train_model():
    """Функция для обучения модели"""
    print("🎯 Обучение модели распознавания номеров")

    # Проверяем наличие датасетов
    if not os.path.exists('plate_dataset/train/img'):
        print("❌ Папка 'train' не найдена!")
        print("   Создайте папки train/, val/, test/ с изображениями номеров")
        return

    # Инициализируем систему
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    system = PlateRecognitionSystem(device=device)

    # Обучаем
    system.train(
        train_dir='plate_dataset/train/img',
        val_dir='plate_dataset/val/img',
        test_dir='plate_dataset/test/img',
        epochs=30,
        batch_size=32,
        learning_rate=0.001,
        save_path='plate_ocr_model.pth'
    )

    print("✅ Обучение завершено! Модель сохранена в 'plate_ocr_model.pth'")


def test_model(model_path='plate_ocr_model.pth', test_dir='plate_dataset/test/img'):
    """Тестирование модели на нескольких примерах"""
    print("🧪 Тестирование модели...")

    if not os.path.exists(test_dir):
        print(f"❌ Тестовая папка '{test_dir}' не найдена")
        return

    # Загружаем модель
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    system = PlateRecognitionSystem(device=device)

    if not system.load_model(model_path):
        return

    # Загружаем тестовые изображения
    import random
    from pathlib import Path

    test_images = list(Path(test_dir).glob('*.jpg')) + list(Path(test_dir).glob('*.png'))

    if not test_images:
        print("❌ Тестовые изображения не найдены")
        return

    # Тестируем на 5 случайных изображениях
    test_images = random.sample(test_images, min(5, len(test_images)))

    print("\n🧪 Примеры предсказаний:")
    for img_path in test_images:
        true_label = img_path.stem

        # Загружаем и распознаем
        image = Image.open(img_path).convert('L')
        prediction = system.predict(image)

        status = "✅" if prediction == true_label else "❌"
        print(f"   {status} Файл: {img_path.name}")
        print(f"      Истина: {true_label}")
        print(f"      Предсказано: {prediction}")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='OCR для автомобильных номеров')
    parser.add_argument('--mode', choices=['train', 'test'], default='train',
                        help='Режим работы: train (обучение), test (тестирование)')
    parser.add_argument('--model', type=str, default='plate_ocr_model.pth',
                        help='Путь к модели для тестирования')

    args = parser.parse_args()

    if args.mode == 'train':
        train_model()
    elif args.mode == 'test':
        test_model(args.model)