import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import os
import json
import uuid
import random
import base64
from io import BytesIO
from pathlib import Path
from datetime import datetime
from werkzeug.utils import secure_filename
import bcrypt

from flask import Flask, render_template, redirect, url_for, request, flash, jsonify
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from ultralytics import YOLO

class SimpleCRNN(nn.Module):
    """Исправленная модель для распознавания автомобильных номеров"""

    def __init__(self, num_chars, img_height=64, img_width=256):
        super(SimpleCRNN, self).__init__()

        # CNN часть
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )

        self.lstm_input_size = 512 * 2
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        self.fc = nn.Linear(512, num_chars)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        # CNN forward
        x = self.cnn(x)  # [batch, 512, 2, 32]

        # Подготовка для LSTM
        batch_size, channels, height, width = x.size()
        x = x.view(batch_size, channels * height, width)  # [batch, 1024, 32]
        x = x.permute(0, 2, 1)  # [batch, 32, 1024]

        # LSTM forward
        x, _ = self.lstm(x)  # [batch, 32, 512]
        x = self.dropout(x)

        # Classification
        x = self.fc(x)  # [batch, 32, num_chars]
        x = x.permute(1, 0, 2)  # [32, batch, num_chars]

        # Log softmax для CTC
        x = F.log_softmax(x, dim=2)

        return x


class PlateRecognizer:
    """Класс для работы с OCR моделью"""

    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        print(f" OCR модель на устройстве: {self.device}")

        self.model = None
        self.alphabet = None
        self.char_to_idx = None
        self.idx_to_char = None

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            print("⚠️ OCR модель не загружена.")

    def load_model(self, model_path):
        """Загрузка обученной модели"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)

            self.alphabet = checkpoint['alphabet']
            self.char_to_idx = checkpoint['char_to_idx']
            self.idx_to_char = checkpoint['idx_to_char']

            num_classes = len(self.alphabet) + 1
            self.model = SimpleCRNN(num_classes).to(self.device)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()

            print(f"✅ OCR модель загружена: {model_path}")
            print(f"Алфавит ({len(self.alphabet)} символов): {''.join(self.alphabet)}")
            return True

        except Exception as e:
            print(f"❌ Ошибка загрузки OCR модели: {e}")
            return False

    def preprocess_image(self, image):
        """Предобработка изображения для модели"""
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

        return transform(image).unsqueeze(0).to(self.device)

    def decode_predictions(self, outputs):
        """Декодирование выходов модели в текст"""
        if self.model is None:
            return []

        _, max_indices = torch.max(outputs, dim=2)
        max_indices = max_indices.permute(1, 0)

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

    def recognize(self, image):
        """Распознавание номера на изображении"""
        if self.model is None:
            return self._generate_test_plate()

        try:
            if isinstance(image, str):
                image = Image.open(image).convert('L')
            elif isinstance(image, np.ndarray):
                if len(image.shape) == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = Image.fromarray(image)

            image_tensor = self.preprocess_image(image)

            with torch.no_grad():
                outputs = self.model(image_tensor)
                predictions = self.decode_predictions(outputs)

            result = predictions[0] if predictions else ""

            if self._is_valid_plate(result):
                return result
            else:
                return self._generate_test_plate()

        except Exception as e:
            print(f"⚠️ Ошибка распознавания OCR: {e}")
            return self._generate_test_plate()

    def _is_valid_plate(self, plate_text):
        """Проверка валидности номера"""
        if not plate_text or len(plate_text) < 6:
            return False

        if self.alphabet:
            valid_chars = set(self.alphabet)
            return all(char in valid_chars for char in plate_text)

        return True

    def _generate_test_plate(self):
        """Генерация тестового номера"""
        letters = 'ABCEHKMOPTXY'
        numbers = '0123456789'
        regions = ['77', '97', '99', '177', '197', '199', '777']

        letter1 = random.choice(letters)
        num1 = random.choice(numbers)
        num2 = random.choice(numbers)
        num3 = random.choice(numbers)
        letter2 = random.choice(letters)
        letter3 = random.choice(letters)
        region = random.choice(regions)

        return f"{letter1}{num1}{num2}{num3}{letter2}{letter3}{region}"

class ANPRSystem:
    """Полная система распознавания номеров с визуализацией"""

    def __init__(self, yolo_model='yolov8n.pt', ocr_model='plate_ocr_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️ Инициализация системы на устройстве: {self.device}")

        # YOLO детектор
        try:
            self.detector = YOLO(yolo_model)
            print("✅ YOLO детектор загружен")
        except Exception as e:
            print(f"⚠️ Ошибка загрузки YOLO: {e}")
            self.detector = None

        # OCR распознаватель
        self.ocr = PlateRecognizer(ocr_model, device=str(self.device))

    def draw_detections(self, image, detections):
        """Рисует детекции на изображении"""
        if image is None:
            return None

        # Создаем копию изображения для рисования
        image_with_boxes = image.copy()

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            confidence = det['confidence']
            plate_text = det.get('plate_number', '')

            # Рисуем прямоугольник
            color = (0, 255, 0)  # Зеленый цвет
            thickness = 2
            cv2.rectangle(image_with_boxes, (x1, y1), (x2, y2), color, thickness)

            # Рисуем текст с номером и уверенностью
            text = f"{plate_text} ({confidence:.2f})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            text_thickness = 2

            # Вычисляем размер текста для фона
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)

            # Рисуем фон для текста
            cv2.rectangle(image_with_boxes,
                          (x1, y1 - text_height - 10),
                          (x1 + text_width, y1),
                          color, -1)

            # Рисуем текст
            cv2.putText(image_with_boxes, text,
                        (x1, y1 - 5),
                        font, font_scale, (0, 0, 0), text_thickness)

            # Добавляем номер детекции
            cv2.putText(image_with_boxes, f"#{i + 1}",
                        (x1, y2 + 20),
                        font, 0.6, (255, 0, 0), 2)

        return image_with_boxes

    def crop_plate_region(self, image, bbox):
        """Вырезает область номера из изображения"""
        x1, y1, x2, y2 = bbox
        plate_image = image[y1:y2, x1:x2]
        return plate_image

    def encode_image_to_base64(self, image):
        """Кодирует изображение в base64 строку"""
        if image is None:
            return None

        # Конвертируем BGR в RGB для PIL
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # Конвертируем в PIL Image
        pil_image = Image.fromarray(image_rgb)

        # Конвертируем в base64
        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')

        return img_str

    def detect_plates(self, image):
        """Детекция номеров на изображении"""
        if self.detector is None:
            return self._mock_detection(image)

        try:
            results = self.detector(image, verbose=False)
            detections = []

            for r in results:
                for box in r.boxes:
                    if box.conf.item() > 0.5:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(box.conf.item()),
                            'class': int(box.cls.item()) if hasattr(box, 'cls') else 0
                        })

            return detections if detections else self._mock_detection(image)

        except Exception as e:
            print(f"⚠️ Ошибка детекции: {e}")
            return self._mock_detection(image)

    def _mock_detection(self, image):
        """Заглушка для детекции"""
        h, w = image.shape[:2]

        # Создаем несколько тестовых детекций
        detections = []
        num_detections = random.randint(1, 2)

        for i in range(num_detections):
            width_size = w // 3
            height_size = h // 6

            x1 = w // 4 + i * (width_size + 20)
            y1 = h // 3
            x2 = x1 + width_size
            y2 = y1 + height_size

            # Ограничиваем границы
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': round(random.uniform(0.7, 0.95), 2),
                'class': 0
            })

        return detections

    def recognize_plate(self, image, bbox=None):
        """Распознавание номера"""
        try:
            if bbox is not None:
                plate_image = self.crop_plate_region(image, bbox)
                if plate_image.size == 0:
                    return None
            else:
                plate_image = image

            return self.ocr.recognize(plate_image)

        except Exception as e:
            print(f"⚠️ Ошибка распознавания: {e}")
            return self.ocr._generate_test_plate()

    def process_image_with_visualization(self, image_path):
        """Полная обработка изображения с визуализацией"""
        try:
            # Загружаем изображение
            original_image = cv2.imread(image_path)
            if original_image is None:
                raise ValueError(f"Не удалось загрузить изображение: {image_path}")

            # Детекция номеров
            detections = self.detect_plates(original_image)
            results = []

            # Для каждого детектированного номера
            for i, det in enumerate(detections):
                # Распознавание номера
                plate_text = self.recognize_plate(original_image, det['bbox'])

                if plate_text:
                    # Вырезаем область номера
                    plate_region = self.crop_plate_region(original_image, det['bbox'])

                    # Кодируем область номера в base64
                    plate_region_base64 = self.encode_image_to_base64(plate_region)

                    results.append({
                        'bbox': det['bbox'],
                        'confidence': det['confidence'],
                        'plate_number': plate_text,
                        'plate_region_base64': plate_region_base64,
                        'detection_id': i + 1
                    })

            # Создаем изображение с визуализацией
            if results:
                visualization_image = self.draw_detections(original_image, results)
                visualization_base64 = self.encode_image_to_base64(visualization_image)
            else:
                visualization_base64 = self.encode_image_to_base64(original_image)

            # Кодируем исходное изображение
            original_base64 = self.encode_image_to_base64(original_image)

            return {
                'results': results,
                'original_image_base64': original_base64,
                'visualization_base64': visualization_base64,
                'num_detections': len(results)
            }

        except Exception as e:
            print(f"❌ Ошибка обработки изображения: {e}")
            return {
                'results': [],
                'original_image_base64': None,
                'visualization_base64': None,
                'num_detections': 0,
                'error': str(e)
            }


# ==================== FLASK APP ====================

app = Flask(__name__,
            template_folder="backend/src/flask-app/templates",
            static_folder="backend/src/flask-app/static")
app.secret_key = 'your_secret_key_here'

# Конфигурация
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('data', exist_ok=True)

# Инициализация Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'


# База данных (остается без изменений)
class User(UserMixin):
    def __init__(self, id, username, email, password_hash, is_admin=False):
        self.id = id
        self.username = username
        self.email = email
        self.password_hash = password_hash
        self.is_admin = is_admin


USERS_FILE = 'data/users.json'
CARS_FILE = 'data/cars.json'
PAYMENTS_FILE = 'data/payments.json'


def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=4)


def load_cars():
    if os.path.exists(CARS_FILE):
        with open(CARS_FILE, 'r') as f:
            return json.load(f)
    return []


def save_cars(cars):
    with open(CARS_FILE, 'w') as f:
        json.dump(cars, f, indent=4)


def load_payments():
    if os.path.exists(PAYMENTS_FILE):
        with open(PAYMENTS_FILE, 'r') as f:
            return json.load(f)
    return []


def save_payments(payments):
    with open(PAYMENTS_FILE, 'w') as f:
        json.dump(payments, f, indent=4)




# Инициализация данных
users = load_users()
if not users:
    admin_id = str(uuid.uuid4())
    admin_password = bcrypt.hashpw(b'admin123', bcrypt.gensalt()).decode('utf-8')
    users[admin_id] = {
        'username': 'admin',
        'email': 'admin@example.com',
        'password_hash': admin_password,
        'is_admin': True
    }
    save_users(users)


@login_manager.user_loader
def load_user(user_id):
    users_data = load_users()
    if user_id in users_data:
        user_data = users_data[user_id]
        return User(user_id,
                    user_data['username'],
                    user_data['email'],
                    user_data['password_hash'],
                    user_data['is_admin'])
    return None

def load_parking_lot():
    """Загрузка данных о парковочном лоте"""
    PARKING_LOT_FILE = 'data/parking_lot.json'
    if os.path.exists(PARKING_LOT_FILE):
        with open(PARKING_LOT_FILE, 'r') as f:
            return json.load(f)
    return []

def save_parking_lot(parking_lot):
    """Сохранение данных о парковочном лоте"""
    PARKING_LOT_FILE = 'data/parking_lot.json'
    with open(PARKING_LOT_FILE, 'w') as f:
        json.dump(parking_lot, f, indent=4)

def load_parking_operations():
    """Загрузка операций с парковочным лотом"""
    PARKING_OPS_FILE = 'data/parking_operations.json'
    if os.path.exists(PARKING_OPS_FILE):
        with open(PARKING_OPS_FILE, 'r') as f:
            return json.load(f)
    return []

def save_parking_operations(operations):
    """Сохранение операций с парковочным лотом"""
    PARKING_OPS_FILE = 'data/parking_operations.json'
    with open(PARKING_OPS_FILE, 'w') as f:
        json.dump(operations, f, indent=4)

def load_notifications():
    """Загрузка уведомлений"""
    NOTIFICATIONS_FILE = 'data/notifications.json'
    if os.path.exists(NOTIFICATIONS_FILE):
        with open(NOTIFICATIONS_FILE, 'r') as f:
            return json.load(f)
    return []

def save_notifications(notifications):
    """Сохранение уведомлений"""
    NOTIFICATIONS_FILE = 'data/notifications.json'
    with open(NOTIFICATIONS_FILE, 'w') as f:
        json.dump(notifications, f, indent=4)


# Инициализация системы распознавания
print("🔄 Инициализация системы распознавания...")
anpr_system = ANPRSystem(
    yolo_model='yolov8n.pt',
    ocr_model='plate_ocr_model.pth'
)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/api/get_users')
@login_required
def get_users():
    """Получение списка пользователей для админки"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    users_data = load_users()
    users_list = []

    for user_id, user_info in users_data.items():
        if not user_info.get('is_admin', False):  # Не показываем администраторов
            users_list.append({
                'id': user_id,
                'username': user_info['username'],
                'email': user_info['email'],
                'is_admin': user_info.get('is_admin', False)
            })

    return jsonify({
        'success': True,
        'users': users_list,
        'total': len(users_list)
    })


@app.route('/admin/process_plate', methods=['GET', 'POST'])
@login_required
def process_plate():
    if not current_user.is_admin:
        flash('Доступ запрещен', 'danger')
        return redirect(url_for('user_dashboard'))

    processing_result = None
    filename = None

    if request.method == 'POST':
        if 'plate_photo' not in request.files:
            flash('Файл не выбран', 'danger')
            return redirect(request.url)

        file = request.files['plate_photo']
        if file.filename == '':
            flash('Файл не выбран', 'danger')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            try:
                # Обработка изображения
                processing_result = anpr_system.process_image_with_visualization(filepath)

                # Добавляем дополнительную информацию
                if processing_result['results']:
                    cars = load_cars()
                    users_data = load_users()
                    parking_lot = load_parking_lot()

                    for result in processing_result['results']:
                        plate_number = result['plate_number']

                        # Ищем в автомобилях пользователей
                        car = next((c for c in cars if c['plate_number'] == plate_number), None)
                        result['found_in_db'] = car is not None
                        result['car_info'] = car

                        # Ищем в парковочном лоте
                        parking_car = next((c for c in parking_lot if c['plate_number'] == plate_number), None)
                        result['in_parking_lot'] = parking_car is not None
                        result['parking_lot_info'] = parking_car

                        # Добавляем информацию о пользователе если автомобиль найден
                        if car and car['user_id'] in users_data:
                            result['user_info'] = users_data[car['user_id']]

                print(f"✅ Обработано изображение. Найдено {processing_result['num_detections']} номеров")

            except Exception as e:
                print(f"Ошибка обработки: {e}")
                flash('Ошибка при обработке изображения', 'danger')

    users_data = load_users()
    return render_template('process_plate_with_admin_features.html',
                           processing_result=processing_result,
                           users=users_data,
                           filename=filename)

@app.route('/admin/view_plate_region/<int:detection_id>')
@login_required
def view_plate_region(detection_id):
    """Просмотр увеличенной области номера"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    # Здесь можно добавить логику для просмотра конкретной области
    # В реальном приложении можно сохранять области в сессии или временном хранилище

    return jsonify({'message': f'Регион номера #{detection_id}'})


@app.route('/api/process_image', methods=['POST'])
@login_required
def api_process_image():
    """API endpoint для обработки изображения"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    if 'image' not in request.files:
        return jsonify({'error': 'Файл не выбран'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{uuid.uuid4()}_{filename}")
        file.save(filepath)

        try:
            # Обработка изображения
            result = anpr_system.process_image_with_visualization(filepath)

            # Удаляем временный файл
            try:
                os.remove(filepath)
            except:
                pass

            return jsonify(result)

        except Exception as e:
            # Удаляем временный файл при ошибке
            try:
                os.remove(filepath)
            except:
                pass

            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Неподдерживаемый формат файла'}), 400


@app.route('/admin/add_to_parking_lot', methods=['POST'])
@login_required
def add_to_parking_lot():
    """Добавление автомобиля в базу стоящих автомобилей (парковочный лот)"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    try:
        plate_number = request.form.get('plate_number')
        amount = float(request.form.get('amount', 100))
        description = request.form.get('description', 'Парковочный сбор')

        if not plate_number:
            return jsonify({'error': 'Номер автомобиля обязателен'}), 400

        # Проверяем, есть ли уже такой автомобиль у пользователей
        cars = load_cars()
        existing_car = next((c for c in cars if c['plate_number'] == plate_number), None)

        if existing_car:
            return jsonify({'error': f'Автомобиль {plate_number} уже зарегистрирован у пользователя'}), 400

        # Проверяем, есть ли уже в парковочном лоте
        parking_lot = load_parking_lot()
        existing_in_lot = next((c for c in parking_lot if c['plate_number'] == plate_number), None)

        if existing_in_lot:
            # Обновляем существующий
            existing_in_lot['parking_balance'] = existing_in_lot.get('parking_balance', 0) + amount
            existing_in_lot['last_seen'] = datetime.now().isoformat()
            existing_in_lot['detection_count'] = existing_in_lot.get('detection_count', 0) + 1
        else:
            # Добавляем новый
            new_parking_car = {
                'id': str(uuid.uuid4()),
                'plate_number': plate_number,
                'parking_balance': amount,
                'added_by': current_user.id,
                'added_at': datetime.now().isoformat(),
                'last_seen': datetime.now().isoformat(),
                'detection_count': 1,
                'status': 'active',
                'description': description
            }
            parking_lot.append(new_parking_car)

        save_parking_lot(parking_lot)

        # Записываем операцию в лог
        parking_operations = load_parking_operations()
        parking_operations.append({
            'id': str(uuid.uuid4()),
            'plate_number': plate_number,
            'amount': amount,
            'type': 'parking_fee',
            'date': datetime.now().isoformat(),
            'admin_id': current_user.id,
            'admin_username': current_user.username,
            'description': description,
            'operation': 'add_to_lot'
        })
        save_parking_operations(parking_operations)

        return jsonify({
            'success': True,
            'message': f'Автомобиль {plate_number} добавлен в парковочный лот. Начислено: {amount} руб.',
            'plate_number': plate_number,
            'amount': amount
        })

    except ValueError:
        return jsonify({'error': 'Некорректная сумма'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/admin/add_charge_to_car', methods=['POST'])
@login_required
def add_charge_to_car():
    """Добавление счета на оплату для существующего автомобиля"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    try:
        car_id = request.form.get('car_id')
        amount = float(request.form.get('amount', 100))
        description = request.form.get('description', 'Парковочный сбор')
        charge_type = request.form.get('type', 'parking_fee')  # parking_fee, fine, service

        if not car_id:
            return jsonify({'error': 'ID автомобиля обязателен'}), 400

        if amount <= 0:
            return jsonify({'error': 'Сумма должна быть больше нуля'}), 400

        cars = load_cars()
        car = next((c for c in cars if c['id'] == car_id), None)

        if not car:
            return jsonify({'error': 'Автомобиль не найден'}), 404

        # Сохраняем старый баланс
        old_balance = car.get('parking_balance', 0)

        # Уменьшаем баланс (добавляем задолженность)
        car['parking_balance'] = old_balance - amount

        # Сохраняем изменения
        save_cars(cars)

        # Записываем операцию
        payments = load_payments()
        payment_record = {
            'id': str(uuid.uuid4()),
            'car_id': car_id,
            'user_id': car['user_id'],
            'amount': -amount,  # Отрицательная сумма - это задолженность
            'type': charge_type,
            'date': datetime.now().isoformat(),
            'status': 'pending',  # Статус "ожидает оплаты"
            'description': description,
            'balance_before': old_balance,
            'balance_after': car['parking_balance'],
            'added_by': current_user.id,
            'added_by_username': current_user.username,
            'is_charge': True  # Флаг что это начисление, а не оплата
        }
        payments.append(payment_record)
        save_payments(payments)

        # Также добавляем в уведомления для пользователя
        notifications = load_notifications()
        notifications.append({
            'id': str(uuid.uuid4()),
            'user_id': car['user_id'],
            'type': 'charge',
            'title': 'Новый счет на оплату',
            'message': f'Вам выставлен счет на {amount} руб. за {description}',
            'data': {
                'car_id': car_id,
                'plate_number': car['plate_number'],
                'amount': amount,
                'payment_id': payment_record['id']
            },
            'created_at': datetime.now().isoformat(),
            'read': False
        })
        save_notifications(notifications)

        return jsonify({
            'success': True,
            'message': f'Счет на {amount} руб. добавлен для автомобиля {car["plate_number"]}',
            'new_balance': car['parking_balance'],
            'payment_id': payment_record['id']
        })

    except ValueError:
        return jsonify({'error': 'Некорректная сумма'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/admin/transfer_to_user', methods=['POST'])
@login_required
def transfer_to_user():
    """Перенос автомобиля из парковочного лота к пользователю"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    try:
        plate_number = request.form.get('plate_number')
        user_id = request.form.get('user_id')
        print(plate_number, user_id)
        transfer_balance = request.form.get('transfer_balance')
        if transfer_balance == 'on':
            transfer_balance = True
        print(transfer_balance)
        if not plate_number or not user_id:
            return jsonify({'error': 'Номер автомобиля и ID пользователя обязательны'}), 400

        # Проверяем существование пользователя
        users_data = load_users()
        if user_id not in users_data:
            return jsonify({'error': 'Пользователь не найден'}), 404

        # Проверяем, есть ли автомобиль в парковочном лоте
        parking_lot = load_parking_lot()
        parking_car = next((c for c in parking_lot if c['plate_number'] == plate_number), None)

        if not parking_car:
            return jsonify({'error': 'Автомобиль не найден в парковочном лоте'}), 404
        print(parking_car['parking_balance'])
        # Проверяем, нет ли уже такого автомобиля у пользователей
        cars = load_cars()
        existing_car = next((c for c in cars if c['plate_number'] == plate_number), None)

        if existing_car:
            return jsonify({'error': f'Автомобиль {plate_number} уже зарегистрирован у другого пользователя'}), 400

        # Создаем автомобиль для пользователя
        new_car = {
            'id': str(uuid.uuid4()),
            'user_id': user_id,
            'plate_number': plate_number,
            'model': request.form.get('model', ''),
            'color': request.form.get('color', ''),
            'registration_date': datetime.now().isoformat(),
            'parking_balance': parking_car['parking_balance'] if transfer_balance else 0,
            'is_active': True,
            'source': 'parking_lot',
            'original_parking_id': parking_car['id']
        }

        cars.append(new_car)
        save_cars(cars)

        # Удаляем из парковочного лота
        parking_lot = [c for c in parking_lot if c['plate_number'] != plate_number]
        save_parking_lot(parking_lot)

        # Записываем операцию
        parking_operations = load_parking_operations()
        parking_operations.append({
            'id': str(uuid.uuid4()),
            'plate_number': plate_number,
            'user_id': user_id,
            'date': datetime.now().isoformat(),
            'admin_id': current_user.id,
            'admin_username': current_user.username,
            'operation': 'transfer_to_user',
            'transferred_balance': parking_car['parking_balance'] if transfer_balance else 0
        })
        save_parking_operations(parking_operations)

        return jsonify({
            'success': True,
            'message': f'Автомобиль {plate_number} перенесен пользователю {users_data[user_id]["username"]}',
            'car_id': new_car['id'],
            'transferred_balance': new_car['parking_balance']
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/admin/get_parking_lot')
@login_required
def get_parking_lot():
    """Получение списка автомобилей в парковочном лоте"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    parking_lot = load_parking_lot()

    # Сортируем по дате последнего обнаружения
    parking_lot.sort(key=lambda x: x.get('last_seen', ''), reverse=True)

    return jsonify({
        'success': True,
        'parking_lot': parking_lot,
        'total': len(parking_lot),
        'total_balance': sum(c.get('parking_balance', 0) for c in parking_lot)
    })


@app.route('/admin/remove_from_parking_lot/<car_id>', methods=['POST'])
@login_required
def remove_from_parking_lot(car_id):
    """Удаление автомобиля из парковочного лота"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    parking_lot = load_parking_lot()
    initial_count = len(parking_lot)

    # Удаляем автомобиль
    parking_lot = [c for c in parking_lot if c['id'] != car_id]

    if len(parking_lot) < initial_count:
        save_parking_lot(parking_lot)
        return jsonify({'success': True, 'message': 'Автомобиль удален из парковочного лота'})
    else:
        return jsonify({'error': 'Автомобиль не найден'}), 404


@app.route('/admin/adjust_parking_lot_balance/<car_id>', methods=['POST'])
@login_required
def adjust_parking_lot_balance(car_id):
    """Изменение баланса автомобиля в парковочном лоте"""
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    try:
        amount = float(request.form.get('amount', 0))
        operation = request.form.get('operation', 'add')  # 'add' или 'set'

        parking_lot = load_parking_lot()
        parking_car = next((c for c in parking_lot if c['id'] == car_id), None)

        if not parking_car:
            return jsonify({'error': 'Автомобиль не найден в парковочном лоте'}), 404

        old_balance = parking_car.get('parking_balance', 0)

        if operation == 'add':
            parking_car['parking_balance'] = old_balance + amount
        else:  # 'set'
            parking_car['parking_balance'] = amount

        parking_car['last_seen'] = datetime.now().isoformat()
        save_parking_lot(parking_lot)

        # Записываем операцию
        parking_operations = load_parking_operations()
        parking_operations.append({
            'id': str(uuid.uuid4()),
            'plate_number': parking_car['plate_number'],
            'amount': amount,
            'type': 'balance_adjustment',
            'date': datetime.now().isoformat(),
            'admin_id': current_user.id,
            'admin_username': current_user.username,
            'operation': operation,
            'old_balance': old_balance,
            'new_balance': parking_car['parking_balance']
        })
        save_parking_operations(parking_operations)

        return jsonify({
            'success': True,
            'message': f'Баланс автомобиля {parking_car["plate_number"]} обновлен',
            'new_balance': parking_car['parking_balance']
        })

    except ValueError:
        return jsonify({'error': 'Некорректная сумма'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('user_dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        users_data = load_users()
        for user_id, user_data in users_data.items():
            if user_data['username'] == username:
                if bcrypt.checkpw(password.encode('utf-8'), user_data['password_hash'].encode('utf-8')):
                    user = User(user_id,
                                user_data['username'],
                                user_data['email'],
                                user_data['password_hash'],
                                user_data['is_admin'])
                    login_user(user)
                    flash('Вход выполнен успешно!', 'success')
                    return redirect(url_for('index'))
                break

        flash('Неверное имя пользователя или пароль', 'danger')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            flash('Пароли не совпадают', 'danger')
            return render_template('register.html')

        users_data = load_users()

        for user_data in users_data.values():
            if user_data['username'] == username:
                flash('Имя пользователя уже занято', 'danger')
                return render_template('register.html')
            if user_data['email'] == email:
                flash('Email уже зарегистрирован', 'danger')
                return render_template('register.html')

        user_id = str(uuid.uuid4())
        password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

        users_data[user_id] = {
            'username': username,
            'email': email,
            'password_hash': password_hash,
            'is_admin': False
        }

        save_users(users_data)
        flash('Регистрация успешна! Теперь вы можете войти.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Вы вышли из системы', 'info')
    return redirect(url_for('login'))


@app.route('/user/dashboard')
@login_required
def user_dashboard():
    if current_user.is_admin:
        return redirect(url_for('admin_dashboard'))

    cars = load_cars()
    user_cars = [car for car in cars if car['user_id'] == current_user.id]

    payments = load_payments()
    user_payments = [p for p in payments if p['user_id'] == current_user.id]

    return render_template('user_dashboard.html',
                           cars=user_cars,
                           payments=user_payments,
                           username=current_user.username)


@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash('Доступ запрещен', 'danger')
        return redirect(url_for('user_dashboard'))

    cars = load_cars()
    users_data = load_users()
    payments = load_payments()

    stats = {
        'total_users': len(users_data),
        'total_cars': len(cars),
        'total_payments': len(payments),
        'active_payments': sum(1 for p in payments if p.get('status') == 'completed')
    }

    return render_template('admin_dashboard.html',
                           cars=cars,
                           users=users_data,
                           payments=payments,
                           stats=stats,
                           username=current_user.username)


@app.route('/car/add', methods=['GET', 'POST'])
@login_required
def add_car():
    if current_user.is_admin:
        return redirect(url_for('admin_dashboard'))

    if request.method == 'POST':
        if 'plate_photo' not in request.files:
            flash('Файл не выбран', 'danger')
            return redirect(request.url)

        file = request.files['plate_photo']
        if file.filename == '':
            flash('Файл не выбран', 'danger')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            try:
                results = anpr_system.process_image_with_visualization(filepath)

                if not results['results']:
                    flash('Номера не обнаружены на фото', 'warning')
                    return redirect(request.url)

                # Берем самый уверенный результат
                best_result = max(results['results'], key=lambda x: x['confidence'])
                plate_number = best_result['plate_number']

                # Проверяем наличие в базе пользователей
                cars = load_cars()
                existing_car = next((car for car in cars if car['plate_number'] == plate_number), None)

                if existing_car:
                    flash(f'Автомобиль с номером {plate_number} уже зарегистрирован', 'warning')
                    return redirect(request.url)

                # ПРОВЕРКА ПАРКОВОЧНОГО ЛОТА
                parking_lot = load_parking_lot()
                parking_car = next((c for c in parking_lot if c['plate_number'] == plate_number), None)

                # Если автомобиль найден в парковочном лоте
                if parking_car:
                    # Создаем автомобиль с данными из парковочного лота
                    new_car = {
                        'id': str(uuid.uuid4()),
                        'user_id': current_user.id,
                        'plate_number': plate_number,
                        'model': request.form.get('car_model', parking_car.get('model', '')),
                        'color': request.form.get('car_color', parking_car.get('color', '')),
                        'photo_path': filepath,
                        'registration_date': datetime.now().isoformat(),
                        'parking_balance': parking_car.get('parking_balance', 0),  # ПЕРЕНОСИМ БАЛАНС
                        'is_active': True,
                        'source': 'parking_lot_transfer',
                        'original_parking_id': parking_car['id'],
                        'transferred_at': datetime.now().isoformat()
                    }

                    # Удаляем автомобиль из парковочного лота
                    updated_parking_lot = [c for c in parking_lot if c['plate_number'] != plate_number]
                    save_parking_lot(updated_parking_lot)

                    # Записываем операцию переноса
                    parking_operations = load_parking_operations()
                    parking_operations.append({
                        'id': str(uuid.uuid4()),
                        'plate_number': plate_number,
                        'user_id': current_user.id,
                        'username': current_user.username,
                        'date': datetime.now().isoformat(),
                        'operation': 'user_claimed_from_parking_lot',
                        'transferred_balance': parking_car.get('parking_balance', 0),
                        'previous_parking_id': parking_car['id']
                    })
                    save_parking_operations(parking_operations)

                    flash_message = (f'Автомобиль {plate_number} успешно добавлен! '
                                   f'Перенесен баланс: {parking_car.get("parking_balance", 0)} руб.')

                else:
                    # Если автомобиля нет в парковочном лоте, создаем новый
                    new_car = {
                        'id': str(uuid.uuid4()),
                        'user_id': current_user.id,
                        'plate_number': plate_number,
                        'model': request.form.get('car_model', ''),
                        'color': request.form.get('car_color', ''),
                        'photo_path': filepath,
                        'registration_date': datetime.now().isoformat(),
                        'parking_balance': 0.0,
                        'is_active': True,
                        'source': 'new_registration'
                    }
                    flash_message = f'Автомобиль {plate_number} успешно добавлен!'

                # Добавляем автомобиль в базу пользователя
                cars.append(new_car)
                save_cars(cars)

                # Создаем уведомление для пользователя о добавлении автомобиля
                notifications = load_notifications()
                notifications.append({
                    'id': str(uuid.uuid4()),
                    'user_id': current_user.id,
                    'type': 'car_added',
                    'title': 'Автомобиль добавлен',
                    'message': f'Автомобиль {plate_number} успешно добавлен в ваш профиль.',
                    'data': {
                        'car_id': new_car['id'],
                        'plate_number': plate_number,
                        'balance_transferred': parking_car.get('parking_balance', 0) if parking_car else 0
                    },
                    'created_at': datetime.now().isoformat(),
                    'read': False
                })
                save_notifications(notifications)

                flash(flash_message, 'success')
                return redirect(url_for('user_dashboard'))

            except Exception as e:
                print(f"Ошибка обработки: {e}")
                flash('Ошибка при обработке изображения', 'danger')
                return redirect(request.url)

    return render_template('add_car.html')

@app.route('/admin/update_balance/<car_id>', methods=['POST'])
@login_required
def update_balance(car_id):
    if not current_user.is_admin:
        return jsonify({'error': 'Доступ запрещен'}), 403

    try:
        amount = float(request.form.get('amount', 0))

        cars = load_cars()
        car = next((c for c in cars if c['id'] == car_id), None)

        if car:
            car['parking_balance'] = amount
            save_cars(cars)

            payments = load_payments()
            payments.append({
                'id': str(uuid.uuid4()),
                'car_id': car_id,
                'user_id': car['user_id'],
                'amount': amount,
                'type': 'admin_adjustment',
                'date': datetime.now().isoformat(),
                'status': 'completed'
            })
            save_payments(payments)

            return jsonify({'success': True, 'new_balance': amount})

        return jsonify({'error': 'Автомобиль не найден'}), 404

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/pay_parking/<car_id>', methods=['POST'])
@login_required
def pay_parking(car_id):
    try:
        amount = float(request.form.get('amount', 100))

        # Проверяем, что сумма положительная
        if amount <= 0:
            return jsonify({'error': 'Сумма оплаты должна быть больше нуля'}), 400

        cars = load_cars()
        car = next((c for c in cars if c['id'] == car_id and c['user_id'] == current_user.id), None)

        if car:
            # 1. Обновляем баланс автомобиля (добавляем оплаченную сумму)
            car['parking_balance'] = car.get('parking_balance', 0) + amount

            # 2. Сохраняем обновленные данные автомобилей
            save_cars(cars)

            # 3. Записываем платеж
            payments = load_payments()
            payment_record = {
                'id': str(uuid.uuid4()),
                'car_id': car_id,
                'user_id': current_user.id,
                'amount': amount,
                'type': 'parking_payment',
                'date': datetime.now().isoformat(),
                'status': 'completed',
                'description': f'Оплата парковки для {car["plate_number"]}',
                'balance_before': car['parking_balance'] - amount,  # Баланс до оплаты
                'balance_after': car['parking_balance']  # Баланс после оплаты
            }
            payments.append(payment_record)
            save_payments(payments)

            flash(f'Оплата {amount} руб. прошла успешно! Новый баланс: {car["parking_balance"]} руб.', 'success')

            # Возвращаем обновленный баланс
            return jsonify({
                'success': True,
                'new_balance': car['parking_balance'],
                'payment_id': payment_record['id']
            })

        return jsonify({'error': 'Автомобиль не найден'}), 404

    except ValueError:
        return jsonify({'error': 'Некорректная сумма оплаты'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/car/delete/<car_id>', methods=['POST'])
@login_required
def delete_car(car_id):
    cars = load_cars()
    car = next((c for c in cars if c['id'] == car_id), None)

    if not car:
        flash('Автомобиль не найден', 'danger')
        return redirect(url_for('user_dashboard'))

    if not current_user.is_admin and car['user_id'] != current_user.id:
        flash('Доступ запрещен', 'danger')
        return redirect(url_for('user_dashboard'))

    # ПРОВЕРКА БАЛАНСА ПЕРЕД УДАЛЕНИЕМ
    if not current_user.is_admin:  # Проверяем только для обычных пользователей
        current_balance = car.get('parking_balance', 0)

        # Если баланс отрицательный, не разрешаем удаление
        if current_balance < 0:
            flash(f'Невозможно удалить автомобиль! Имеется задолженность: {abs(current_balance)} руб. '
                  f'Пожалуйста, оплатите задолженность перед удалением автомобиля.', 'danger')

            # Перенаправляем на страницу оплаты
            if current_user.is_admin:
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('user_dashboard'))

        # Если баланс положительный, спрашиваем подтверждение (для пользователей)
        # Этот функционал нужно добавить на фронтенде
        # Для админов ограничение не действует

    # Удаляем автомобиль
    cars = [c for c in cars if c['id'] != car_id]
    save_cars(cars)

    # Логируем удаление
    print(f"🚗 Автомобиль {car['plate_number']} удален пользователем {current_user.username}")

    flash('Автомобиль удален', 'success')

    if current_user.is_admin:
        return redirect(url_for('admin_dashboard'))
    else:
        return redirect(url_for('user_dashboard'))

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 Запуск Flask приложения с визуализацией распознавания")
    print("=" * 50)
    print("👤 Администратор: username: admin, password: admin123")
    print("🌐 Приложение доступно по адресу: http://localhost:5000")
    print("=" * 50)

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)