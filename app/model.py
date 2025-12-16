"""
Модуль для загрузки и использования модели классификации блюд.
Использует EfficientNet-B0 для классификации изображений еды.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from typing import Tuple, Optional


class DishClassifier:
    """Класс для работы с моделью классификации блюд."""
    
    def __init__(self, model_path: str, num_classes: int = 101, device: Optional[str] = None):
        """
        Инициализация классификатора.
        
        Args:
            model_path: Путь к файлу с весами модели (model.pth)
            num_classes: Количество классов блюд (по умолчанию 101)
            device: Устройство для вычислений ('cuda' или 'cpu')
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        self.model = None
        self.class_names = None
        
        # Трансформации для предобработки изображения
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self._load_model(model_path)
    
    def _load_model(self, model_path: str):
        """
        Загружает модель EfficientNet-B0 с весами из файла.
        
        Args:
            model_path: Путь к файлу model.pth
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        
        # Загружаем checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Создаем модель EfficientNet-B0
        model = models.efficientnet_b0(weights='IMAGENET1K_V1')
        
        # Заменяем классификатор
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(num_features, self.num_classes)
        )
        
        # Загружаем веса
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif isinstance(checkpoint, dict) and any(k.startswith('classifier') or k.startswith('features') for k in checkpoint.keys()):
            # Если это словарь с весами модели напрямую
            model.load_state_dict(checkpoint)
        else:
            # Пробуем загрузить как state_dict
            try:
                model.load_state_dict(checkpoint)
            except Exception as e:
                raise ValueError(f"Не удалось загрузить веса модели: {e}")
        
        model = model.to(self.device)
        model.eval()  # Режим инференса
        
        self.model = model
        
        # Загружаем имена классов, если они есть в checkpoint
        if 'class_names' in checkpoint:
            class_names_data = checkpoint['class_names']
            # Проверяем тип данных
            if isinstance(class_names_data, list):
                # Если это список, преобразуем в словарь {index: name}
                self.class_names = {idx: name for idx, name in enumerate(class_names_data)}
            elif isinstance(class_names_data, dict):
                # Если это словарь, проверяем формат
                # Может быть {index: name} или {name: index}
                first_key = list(class_names_data.keys())[0]
                if isinstance(first_key, int):
                    # Формат {index: name} - используем как есть
                    self.class_names = class_names_data
                else:
                    # Формат {name: index} - инвертируем
                    self.class_names = {v: k for k, v in class_names_data.items()}
            else:
                self.class_names = None
        elif 'class_to_idx' in checkpoint:
            # Создаем обратный словарь {index: name}
            class_to_idx = checkpoint['class_to_idx']
            self.class_names = {v: k for k, v in class_to_idx.items()}
        else:
            self.class_names = None
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """
        Предобрабатывает изображение для модели.
        
        Args:
            image: PIL Image объект
            
        Returns:
            Тензор с предобработанным изображением
        """
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def predict_dish(self, image: Image.Image) -> Tuple[str, float]:
        """
        Классифицирует блюдо на изображении.
        
        Args:
            image: PIL Image объект с изображением блюда
            
        Returns:
            Tuple (class_name, confidence): название класса и уверенность модели
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена")
        
        # Предобработка
        image_tensor = self.preprocess_image(image)
        
        # Инференс
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            
            confidence = confidence.item()
            predicted_idx = predicted_idx.item()
        
        # Получаем имя класса
        if self.class_names:
            # Проверяем тип class_names
            if isinstance(self.class_names, dict):
                # Если это словарь, используем .get()
                class_name = self.class_names.get(predicted_idx, f"class_{predicted_idx}")
            elif isinstance(self.class_names, list):
                # Если это список, используем индекс
                if 0 <= predicted_idx < len(self.class_names):
                    class_name = self.class_names[predicted_idx]
                else:
                    class_name = f"class_{predicted_idx}"
            else:
                # Неожиданный тип
                class_name = f"class_{predicted_idx}"
        else:
            # Если имена классов не загружены, используем индекс
            class_name = f"class_{predicted_idx}"
        
        return class_name, confidence
    
    def set_class_names(self, class_names):
        """
        Устанавливает словарь или список имен классов.
        
        Args:
            class_names: Словарь {index: class_name} или {class_name: index}, 
                        или список [class_name1, class_name2, ...]
        """
        if isinstance(class_names, list):
            # Если это список, преобразуем в словарь {index: name}
            self.class_names = {idx: name for idx, name in enumerate(class_names)}
        elif isinstance(class_names, dict):
            # Проверяем формат словаря
            if not class_names:
                self.class_names = None
                return
            
            first_key = list(class_names.keys())[0]
            if isinstance(first_key, int):
                # Формат {index: class_name} - используем как есть
                self.class_names = class_names
            else:
                # Формат {class_name: index} - инвертируем
                self.class_names = {v: k for k, v in class_names.items()}
        else:
            raise ValueError(f"class_names должен быть словарем или списком, получен {type(class_names)}")

