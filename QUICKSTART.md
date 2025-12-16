# 🚀 Быстрый старт

## Шаг 1: Установка зависимостей

```bash
pip install -r requirements.txt
```

## Шаг 2: Добавление файлов

Поместите следующие файлы в соответствующие директории:

- `data/model.pth` - обученная модель EfficientNet-B0
- `data/dishes.json` - база знаний блюд (см. пример в `data/dishes_example.json`)

## Шаг 3: Проверка настройки

```bash
python check_setup.py
```

## Шаг 3.5: Проверка JSON файла (рекомендуется)

Перед запуском проверьте корректность dishes.json:

```bash
python validate_json.py
```

Это поможет найти синтаксические ошибки в JSON файле.

## Шаг 4: Запуск приложения

**Важно:** Запускайте из корневой директории проекта!

```bash
# Из корневой директории проекта (D:\FPMI\4_course\курсач\my_best_application)
streamlit run app/main.py
```

Или используйте скрипт запуска:

```bash
# Windows
python run_app.py

# Linux/Mac
python3 run_app.py
```

Приложение откроется в браузере по адресу `http://localhost:8501`

## Использование

1. Настройте профиль в боковой панели (диета, аллергии, исключения)
2. Загрузите изображение блюда
3. Нажмите "Распознать блюдо"
4. Нажмите "Получить рекомендации"
5. Просмотрите Top-5 рекомендаций

## Формат dishes.json

**Важно:** 
- Названия блюд в `dishes.json` должны совпадать с именами классов, которые возвращает модель!
- Каждое блюдо должно иметь ровно один диетический тег

**Диетические теги (обязательно, один на блюдо):**
- `"vegetarian"` - без мяса и рыбы
- `"vegan"` - без продуктов животного происхождения
- `"pescatarian"` - разрешена рыба
- `"omnivore"` - без ограничений

**Аллергенные теги (если аллерген присутствует):**
- `"contains_gluten"`, `"contains_dairy"`, `"contains_nuts"`, `"contains_eggs"`, `"contains_soy"`, `"contains_fish"`, `"contains_shellfish"`

```json
{
  "pizza_margherita": {
    "ingredients": ["tomato", "mozzarella", "basil", "olive_oil", "flour"],
    "tags": ["vegetarian", "contains_gluten", "contains_dairy"],
    "calories": 250
  }
}
```

