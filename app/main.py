"""
Основной модуль веб-приложения для рекомендации блюд.
Использует Streamlit для UI.
"""

import streamlit as st
import os
import sys
from pathlib import Path
from PIL import Image
from typing import Dict, Optional
import json

# Добавляем корневую директорию проекта в sys.path
# Это позволяет импортировать модули из пакета app
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.model import DishClassifier
from app.recommender import DishRecommender
from app.utils import get_dish_ingredients, get_dish_tags, get_dish_calories


# Конфигурация страницы
st.set_page_config(
    page_title="Food Recommender",
    page_icon="🍽️",
    layout="wide"
)

# Пути к файлам (можно настроить через конфиг)
MODEL_PATH = "data/model.pth"
DISHES_PATH = "data/dishes.json"
VOCAB_PATH = "data/ingredient_vocab.json"
IMAGES_DIR = "images"
NUM_CLASSES = 101  # Количество классов в модели


@st.cache_resource
def load_classifier():
    """Загружает модель классификации (с кешированием)."""
    try:
        classifier = DishClassifier(MODEL_PATH, num_classes=NUM_CLASSES)
        return classifier
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {e}")
        return None


@st.cache_resource
def load_recommender():
    """Загружает рекомендательную систему (с кешированием)."""
    try:
        recommender = DishRecommender(DISHES_PATH, VOCAB_PATH)
        return recommender
    except json.JSONDecodeError as e:
        st.error(f"❌ Ошибка парсинга JSON файла dishes.json:\n\n"
                f"**Строка {e.lineno}, колонка {e.colno}**\n"
                f"Позиция: {e.pos}\n\n"
                f"**Проверьте синтаксис JSON файла.**\n\n"
                f"Запустите валидацию: `python validate_json.py`")
        return None
    except FileNotFoundError as e:
        st.error(f"❌ Файл не найден: {e}\n\n"
                f"Убедитесь, что файл `{DISHES_PATH}` существует.")
        return None
    except Exception as e:
        st.error(f"❌ Ошибка загрузки рекомендательной системы: {e}\n\n"
                f"Проверьте файл `{DISHES_PATH}` и запустите валидацию: `python validate_json.py`")
        import traceback
        with st.expander("Детали ошибки"):
            st.code(traceback.format_exc())
        return None


def load_user_profile() -> Dict:
    """Загружает профиль пользователя из session_state или возвращает дефолтный."""
    if 'user_profile' not in st.session_state:
        return {
            "diet": "",
            "allergies": [],
            "exclude": []
        }
    return st.session_state.user_profile


def save_user_profile(profile: Dict):
    """Сохраняет профиль пользователя в session_state."""
    st.session_state.user_profile = profile


def format_dish_name(dish_name: str) -> str:
    """Форматирует название блюда для отображения."""
    return dish_name.replace('_', ' ').title()


def get_dish_image_path(dish_name: str) -> Optional[str]:
    """Возвращает путь к изображению блюда, если оно существует."""
    # Пробуем разные расширения
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        image_path = os.path.join(IMAGES_DIR, f"{dish_name}{ext}")
        if os.path.exists(image_path):
            return image_path
    
    # Пробуем найти по части имени
    dish_name_clean = dish_name.replace('_', '')
    for filename in os.listdir(IMAGES_DIR) if os.path.exists(IMAGES_DIR) else []:
        if dish_name_clean.lower() in filename.lower():
            return os.path.join(IMAGES_DIR, filename)
    
    return None


def main():
    """Основная функция приложения."""
    
    st.title("🍽️ Персонализированная рекомендация блюд")
    st.markdown("Загрузите изображение блюда, и мы предложим вам похожие блюда с учетом ваших предпочтений!")
    
    # Загружаем модели
    classifier = load_classifier()
    recommender = load_recommender()
    
    if classifier is None or recommender is None:
        st.error("Не удалось загрузить необходимые компоненты. Проверьте наличие файлов model.pth и dishes.json")
        return
    
    # Боковая панель для настроек профиля
    with st.sidebar:
        st.header("⚙️ Настройки профиля")
        
        user_profile = load_user_profile()
        
        # Диета
        diet_options = ["", "vegetarian", "vegan", "pescatarian", "omnivore"]
        user_profile["diet"] = st.selectbox(
            "Тип диеты",
            diet_options,
            index=diet_options.index(user_profile.get("diet", "")) if user_profile.get("diet") in diet_options else 0,
            help="vegetarian - без мяса и рыбы\nvegan - без продуктов животного происхождения\npescatarian - разрешена рыба\nomnivore - без ограничений"
        )
        
        # Аллергии
        st.markdown("**Аллергии:**")
        allergy_options = ["gluten", "dairy", "nuts", "eggs", "soy", "fish", "shellfish"]
        selected_allergies = st.multiselect(
            "Выберите аллергены",
            allergy_options,
            default=[a for a in user_profile.get("allergies", []) if a in allergy_options],
            help="Выберите все аллергены, которые нужно исключить"
        )
        user_profile["allergies"] = selected_allergies
        
        # Дополнительные аллергии через текстовое поле (для расширяемости)
        additional_allergies_text = st.text_input(
            "Дополнительные аллергии (через запятую)",
            value=", ".join([a for a in user_profile.get("allergies", []) if a not in allergy_options]),
            help="Можно указать дополнительные аллергены вручную"
        )
        additional_allergies = [a.strip() for a in additional_allergies_text.split(",") if a.strip()]
        user_profile["allergies"] = selected_allergies + additional_allergies
        
        # Исключения
        exclude_text = st.text_input(
            "Исключить (через запятую)",
            value=", ".join(user_profile.get("exclude", []))
        )
        user_profile["exclude"] = [e.strip() for e in exclude_text.split(",") if e.strip()]
        
        save_user_profile(user_profile)
        
        st.markdown("---")
        st.markdown("### 📊 Профиль")
        st.json(user_profile)
    
    # Основная область
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Загрузка изображения")
        uploaded_file = st.file_uploader(
            "Выберите изображение блюда",
            type=['png', 'jpg', 'jpeg'],
            help="Загрузите изображение блюда для классификации"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Загруженное изображение", use_container_width=True)
            
            # Кнопка классификации
            if st.button("🔍 Распознать блюдо", type="primary"):
                with st.spinner("Анализирую изображение..."):
                    try:
                        # Классификация
                        dish_name, confidence = classifier.predict_dish(image)
                        
                        # Проверяем, что блюдо есть в базе данных
                        if recommender and dish_name in recommender.dishes:
                            dish_data = recommender.dishes[dish_name]
                            if not isinstance(dish_data, dict):
                                st.warning(f"⚠️ Блюдо '{dish_name}' найдено, но имеет некорректную структуру данных. "
                                          f"Ожидается словарь, получен {type(dish_data).__name__}")
                        
                        # Сохраняем результат в session_state
                        st.session_state.recognized_dish = {
                            "name": dish_name,
                            "confidence": confidence
                        }
                        
                        st.success("Блюдо распознано!")
                        
                    except Exception as e:
                        st.error(f"Ошибка при классификации: {e}")
                        import traceback
                        with st.expander("Детали ошибки"):
                            st.code(traceback.format_exc())
    
    with col2:
        st.header("🎯 Результаты")
        
        if 'recognized_dish' in st.session_state:
            recognized = st.session_state.recognized_dish
            dish_name = recognized["name"]
            confidence = recognized["confidence"]
            
            # Отображаем распознанное блюдо
            st.subheader("Распознанное блюдо")
            st.markdown(f"**{format_dish_name(dish_name)}**")
            st.progress(confidence, text=f"Уверенность: {confidence:.1%}")
            
            # Информация о блюде
            try:
                # Проверяем наличие блюда в базе
                if dish_name not in recommender.dishes:
                    st.warning(f"⚠️ Блюдо '{dish_name}' не найдено в базе данных.")
                else:
                    dish_data = recommender.dishes[dish_name]
                    if not isinstance(dish_data, dict):
                        st.error(f"❌ Некорректная структура данных для блюда '{dish_name}'. "
                                f"Ожидается словарь, получен {type(dish_data).__name__}.\n\n"
                                f"Проверьте структуру файла dishes.json.")
                    else:
                        ingredients = get_dish_ingredients(dish_name, recommender.dishes)
                        tags = get_dish_tags(dish_name, recommender.dishes)
                        calories = get_dish_calories(dish_name, recommender.dishes)
                        
                        if ingredients:
                            st.markdown("**Ингредиенты:**")
                            st.write(", ".join(ingredients))
                        
                        if tags:
                            st.markdown("**Теги:**")
                            st.write(", ".join(tags))
                        
                        if calories:
                            st.markdown(f"**Калорийность:** {calories} ккал")
                    
            except Exception as e:
                st.warning(f"Информация о блюде не найдена: {e}")
                import traceback
                with st.expander("Детали ошибки"):
                    st.code(traceback.format_exc())
            
            # Генерируем рекомендации
            if st.button("💡 Получить рекомендации", type="primary"):
                with st.spinner("Формирую рекомендации..."):
                    try:
                        recommendations = recommender.recommend_dishes(
                            dish_name,
                            user_profile,
                            top_n=5
                        )
                        st.session_state.recommendations = recommendations
                    except Exception as e:
                        st.error(f"Ошибка при генерации рекомендаций: {e}")
        else:
            st.info("Загрузите изображение и нажмите 'Распознать блюдо'")
    
    # Отображение рекомендаций
    if 'recommendations' in st.session_state:
        recommendations = st.session_state.recommendations
        
        if recommendations:
            st.markdown("---")
            st.header("🌟 Рекомендации")
            st.markdown(f"Найдено {len(recommendations)} рекомендаций")
            
            # Отображаем рекомендации в виде карточек
            cols = st.columns(min(5, len(recommendations)))
            
            for idx, rec in enumerate(recommendations):
                with cols[idx % len(cols)]:
                    with st.container():
                        # Изображение блюда
                        image_path = get_dish_image_path(rec['name'])
                        if image_path:
                            st.image(image_path, use_container_width=True)
                        else:
                            st.image("https://via.placeholder.com/200x150?text=No+Image", use_container_width=True)
                        
                        # Название
                        st.markdown(f"**{format_dish_name(rec['name'])}**")
                        
                        # Похожесть
                        st.caption(f"Похожесть: {rec['similarity']:.1%}")
                        
                        # Причина
                        st.info(rec['reason'])
                        
                        # Дополнительная информация
                        with st.expander("Подробнее"):
                            try:
                                dish_ingredients = get_dish_ingredients(rec['name'], recommender.dishes)
                                dish_tags = get_dish_tags(rec['name'], recommender.dishes)
                                dish_calories = get_dish_calories(rec['name'], recommender.dishes)
                                
                                if dish_ingredients:
                                    st.write("**Ингредиенты:**", ", ".join(dish_ingredients))
                                if dish_tags:
                                    st.write("**Теги:**", ", ".join(dish_tags))
                                if dish_calories:
                                    st.write(f"**Калорийность:** {dish_calories} ккал")
                            except:
                                pass
        else:
            st.warning("Рекомендации не найдены. Попробуйте изменить настройки профиля.")


if __name__ == "__main__":
    main()

