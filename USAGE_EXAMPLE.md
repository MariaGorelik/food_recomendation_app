# Пример использования Food Recommender

## Структура данных

### Формат dishes.json

**Важно:** Каждое блюдо должно иметь ровно один диетический тег.

**Диетические теги (обязательно):**
- `"vegetarian"` - без мяса и рыбы
- `"vegan"` - без продуктов животного происхождения  
- `"pescatarian"` - разрешена рыба
- `"omnivore"` - без ограничений

**Аллергенные теги (если аллерген присутствует):**
- `"contains_gluten"`, `"contains_dairy"`, `"contains_nuts"`, `"contains_eggs"`, `"contains_soy"`, `"contains_fish"`, `"contains_shellfish"`

```json
{
  "pizza_margherita": {
    "ingredients": ["tomato", "mozzarella", "basil", "olive_oil", "flour", "yeast"],
    "tags": ["vegetarian", "contains_gluten", "contains_dairy"],
    "calories": 250
  },
  "caprese_salad": {
    "ingredients": ["tomato", "mozzarella", "basil", "olive_oil"],
    "tags": ["vegetarian", "contains_dairy"],
    "calories": 180
  },
  "vegetable_stir_fry": {
    "ingredients": ["broccoli", "carrot", "bell_pepper", "soy_sauce"],
    "tags": ["vegan", "contains_soy"],
    "calories": 150
  }
}
```

### Формат checkpoint модели (model.pth)

Модель должна содержать:
- `model_state_dict` - веса модели (обязательно)
- `class_names` или `class_to_idx` - имена классов (опционально, но рекомендуется)

Если имена классов не загружены из checkpoint, их можно установить программно:

```python
from app.model import DishClassifier

classifier = DishClassifier("data/model.pth", num_classes=101)

# Установка имен классов вручную
class_names = {0: "pizza_margherita", 1: "caprese_salad", ...}
classifier.set_class_names(class_names)
```

## Пример использования API

### Программное использование (без UI)

```python
from PIL import Image
from app.model import DishClassifier
from app.recommender import DishRecommender

# Инициализация
classifier = DishClassifier("data/model.pth", num_classes=101)
recommender = DishRecommender("data/dishes.json")

# Профиль пользователя
user_profile = {
    "diet": "vegetarian",  # vegetarian, vegan, pescatarian, omnivore
    "allergies": ["gluten", "dairy", "nuts"],  # можно указать короткие названия
    "exclude": ["pork"]
}

# Классификация
image = Image.open("path/to/image.jpg")
dish_name, confidence = classifier.predict_dish(image)
print(f"Распознано: {dish_name} (уверенность: {confidence:.2%})")

# Рекомендации
recommendations = recommender.recommend_dishes(
    dish_name,
    user_profile,
    top_n=5
)

for rec in recommendations:
    print(f"{rec['name']}: {rec['similarity']:.2%} - {rec['reason']}")
```

## Запуск через Streamlit

```bash
# Из корневой директории проекта
streamlit run app/main.py
```

## Проверка настройки

Перед первым запуском проверьте настройку:

```bash
python check_setup.py
```

Скрипт проверит:
- Наличие необходимых файлов
- Установленные зависимости
- Корректность импортов

