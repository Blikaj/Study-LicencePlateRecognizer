# organize_dataset.py
import os
import shutil
import random
from pathlib import Path
import cv2
import numpy as np


class DatasetOrganizer:
    """Организация датасета номерных знаков"""

    def __init__(self, input_dir='raw_data', output_dir='plate_dataset'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

        # Создаем структуру папок
        self.train_dir = self.output_dir / 'train'
        self.val_dir = self.output_dir / 'val'
        self.test_dir = self.output_dir / 'test'

        for dir_path in [self.train_dir, self.val_dir, self.test_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def organize_from_folders(self, split_ratios=(0.7, 0.15, 0.15)):
        """
        Организация данных из структуры: raw_data/label1/, raw_data/label2/, ...
        Где label - это номер автомобиля
        """
        train_ratio, val_ratio, test_ratio = split_ratios

        all_samples = []

        # Собираем все изображения с метками
        for label_dir in self.input_dir.iterdir():
            if label_dir.is_dir():
                label = label_dir.name
                for img_file in label_dir.glob('*.jpg') + label_dir.glob('*.png') + label_dir.glob('*.jpeg'):
                    all_samples.append((img_file, label))

        # Перемешиваем
        random.shuffle(all_samples)

        # Разделяем
        n_total = len(all_samples)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_samples = all_samples[:n_train]
        val_samples = all_samples[n_train:n_train + n_val]
        test_samples = all_samples[n_train + n_val:]

        # Копируем файлы
        self._copy_samples(train_samples, self.train_dir)
        self._copy_samples(val_samples, self.val_dir)
        self._copy_samples(test_samples, self.test_dir)

        # Создаем аннотации
        self._create_annotations()

        print(f"✅ Датасет организован:")
        print(f"   Train: {len(train_samples)} samples")
        print(f"   Val: {len(val_samples)} samples")
        print(f"   Test: {len(test_samples)} samples")

    def organize_from_csv(self, csv_path, images_dir):
        """Организация из CSV файла с аннотациями"""
        import pandas as pd

        df = pd.read_csv(csv_path)

        # Предполагаем колонки: 'filename', 'plate_number', 'split'
        if 'split' in df.columns:
            # Если уже есть разделение
            for _, row in df.iterrows():
                img_path = Path(images_dir) / row['filename']
                label = row['plate_number']
                split = row['split']

                target_dir = self._get_split_dir(split)
                if target_dir:
                    self._copy_image(img_path, label, target_dir)
        else:
            # Случайное разделение
            all_samples = [(Path(images_dir) / row['filename'], row['plate_number'])
                           for _, row in df.iterrows()]

            random.shuffle(all_samples)
            n_total = len(all_samples)
            n_train = int(n_total * 0.7)
            n_val = int(n_total * 0.15)

            train_samples = all_samples[:n_train]
            val_samples = all_samples[n_train:n_train + n_val]
            test_samples = all_samples[n_train + n_val:]

            self._copy_samples(train_samples, self.train_dir)
            self._copy_samples(val_samples, self.val_dir)
            self._copy_samples(test_samples, self.test_dir)

        self._create_annotations()

    def _get_split_dir(self, split):
        """Получение директории для разделения"""
        if split == 'train':
            return self.train_dir
        elif split == 'val':
            return self.val_dir
        elif split == 'test':
            return self.test_dir
        return None

    def _copy_samples(self, samples, target_dir):
        """Копирование образцов в целевую директорию"""
        for img_path, label in samples:
            self._copy_image(img_path, label, target_dir)

    def _copy_image(self, img_path, label, target_dir):
        """Копирование одного изображения"""
        if not img_path.exists():
            print(f"⚠️ Файл не найден: {img_path}")
            return

        # Создаем уникальное имя файла
        filename = f"{label}_{img_path.stem}{img_path.suffix}"
        target_path = target_dir / filename

        # Копируем
        shutil.copy2(img_path, target_path)

    def _create_annotations(self):
        """Создание файлов аннотаций"""
        for split_dir, split_name in [(self.train_dir, 'train'),
                                      (self.val_dir, 'val'),
                                      (self.test_dir, 'test')]:

            annotations = []
            for img_file in split_dir.glob('*.jpg') + split_dir.glob('*.png') + split_dir.glob('*.jpeg'):
                # Извлекаем метку из имени файла
                filename = img_file.name
                # Предполагаем формат: plate_number_originalname.jpg
                label = filename.split('_')[0]

                annotations.append({
                    'filename': filename,
                    'plate_number': label,
                    'width': 256,  # или можно прочитать реальные размеры
                    'height': 64
                })

            # Сохраняем аннотации
            import json
            annotations_file = split_dir / 'annotations.json'
            with open(annotations_file, 'w', encoding='utf-8') as f:
                json.dump(annotations, f, indent=2, ensure_ascii=False)

            # Также создаем CSV для удобства
            import pandas as pd
            df = pd.DataFrame(annotations)
            df.to_csv(split_dir / 'annotations.csv', index=False)

            print(f"📝 Созданы аннотации для {split_name}: {len(annotations)} записей")


# Скрипт для подготовки синтетических данных если нет реальных
def create_synthetic_dataset(output_dir='synthetic_dataset', num_samples=1000):
    """Создание синтетического датасета для тестирования"""
    print(f"🎨 Создаю синтетический датасет ({num_samples} образцов)...")

    from simple_ocr import NumberPlateOCR

    organizer = DatasetOrganizer(output_dir='temp_data')
    os.makedirs('temp_data', exist_ok=True)

    ocr = NumberPlateOCR()

    for i in range(num_samples):
        # Генерируем номер
        plate_number = ocr.generate_synthetic_plate()

        # Создаем папку для этого номера
        plate_dir = Path('temp_data') / plate_number
        plate_dir.mkdir(parents=True, exist_ok=True)

        # Создаем несколько вариаций для каждого номера
        for j in range(3):  # 3 изображения на номер
            # Создаем изображение
            image = ocr.create_synthetic_image(plate_number)

            # Сохраняем
            img_path = plate_dir / f'plate_{i}_{j}.png'
            cv2.imwrite(str(img_path), image)

    print("✅ Синтетический датасет создан")
    return 'temp_data'


if __name__ == "__main__":
    # Проверяем, есть ли реальные данные
    if os.path.exists('raw_data'):
        print("📁 Найдены реальные данные в raw_data/")
        organizer = DatasetOrganizer(input_dir='raw_data', output_dir='plate_dataset')
        organizer.organize_from_folders()
    else:
        print("📁 Реальных данных не найдено. Создаю синтетические...")

        # Создаем синтетический датасет
        create_synthetic_dataset(num_samples=100)

        # Организуем его
        organizer = DatasetOrganizer(input_dir='temp_data', output_dir='plate_dataset')
        organizer.organize_from_folders()

        # Удаляем временные данные
        shutil.rmtree('temp_data', ignore_errors=True)

    print("🎯 Датасет готов для обучения!")