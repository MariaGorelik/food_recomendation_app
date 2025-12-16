"""
Модуль рекомендательной системы для блюд.
Реализует фильтрацию по диете и аллергенам, вычисление похожести и формирование рекомендаций.
"""

import os
import sys
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

# Добавляем корневую директорию проекта в sys.path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.utils import (
    load_dishes_db,
    build_ingredient_vocabulary,
    ingredients_to_vector,
    get_dish_ingredients,
    get_dish_tags,
    find_common_ingredients
)


class DishRecommender:
    """Класс для генерации рекомендаций блюд."""
    
    def __init__(self, dishes_path: str, vocab_path: Optional[str] = None):
        """
        Инициализация рекомендательной системы.
        
        Args:
            dishes_path: Путь к файлу dishes.json
            vocab_path: Опциональный путь к файлу ingredient_vocab.json
        """
        self.dishes = load_dishes_db(dishes_path)
        
        # Загружаем или создаем словарь ингредиентов
        if vocab_path:
            from app.utils import load_ingredient_vocab, save_ingredient_vocab
            self.vocab = load_ingredient_vocab(vocab_path)
            # Если словарь пустой или не загружен, создаем новый
            if not self.vocab:
                self.vocab = build_ingredient_vocabulary(self.dishes)
                # Создаем директорию, если её нет
                os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
                save_ingredient_vocab(self.vocab, vocab_path)
        else:
            self.vocab = build_ingredient_vocabulary(self.dishes)
        
        # Предвычисляем векторы для всех блюд
        self._build_dish_vectors()
    
    def _build_dish_vectors(self):
        """Предвычисляет векторы ингредиентов для всех блюд."""
        self.dish_vectors = {}
        for dish_name in self.dishes.keys():
            ingredients = get_dish_ingredients(dish_name, self.dishes)
            self.dish_vectors[dish_name] = ingredients_to_vector(ingredients, self.vocab)
    
    def is_dish_allowed(self, dish_name: str, user_profile: Dict) -> Tuple[bool, Optional[str]]:
        """
        Проверяет, разрешено ли блюдо для пользователя с учетом диеты и аллергий.
        Использует теги из dishes.json для фильтрации.
        
        Args:
            dish_name: Название блюда
            user_profile: Профиль пользователя с полями:
                - diet: тип диеты ('vegetarian', 'vegan', 'pescatarian', 'omnivore')
                - allergies: список аллергенов (например, ['gluten', 'dairy', 'nuts'])
                - exclude: список исключаемых ингредиентов/блюд
        
        Returns:
            Tuple (is_allowed, reason): разрешено ли блюдо и причина (если не разрешено)
        """
        if dish_name not in self.dishes:
            return False, "Блюдо не найдено в базе"
        
        dish_data = self.dishes[dish_name]
        
        # Проверяем, что dish_data - это словарь, а не список
        if not isinstance(dish_data, dict):
            return False, f"Некорректная структура данных для блюда '{dish_name}' (ожидается словарь, получен {type(dish_data).__name__})"
        
        ingredients = dish_data.get('ingredients', [])
        tags = dish_data.get('tags', [])
        tags_lower = [tag.lower() for tag in tags]
        
        # Диетические теги (обязательно один на блюдо)
        diet_tags = ['vegetarian', 'vegan', 'pescatarian', 'omnivore']
        dish_diet_tag = None
        for tag in tags_lower:
            if tag in diet_tags:
                dish_diet_tag = tag
                break
        
        # Проверка диеты пользователя
        if 'diet' in user_profile and user_profile['diet']:
            user_diet = user_profile['diet'].lower()
            
            # Если у блюда нет диетического тега, это ошибка данных
            if dish_diet_tag is None:
                return False, "У блюда отсутствует диетический тег"
            
            # Проверяем соответствие диете
            if user_diet != dish_diet_tag:
                # Логика совместимости диет:
                # - vegan может есть только vegan
                # - vegetarian может есть vegetarian и vegan
                # - pescatarian может есть vegetarian, vegan, pescatarian
                # - omnivore может есть все
                
                if user_diet == 'vegan':
                    # Vegan может есть только vegan блюда
                    return False, f"Блюдо не соответствует диете '{user_diet}' (требуется vegan, найдено {dish_diet_tag})"
                
                elif user_diet == 'vegetarian':
                    # Vegetarian может есть vegetarian и vegan
                    if dish_diet_tag not in ['vegetarian', 'vegan']:
                        return False, f"Блюдо не соответствует диете '{user_diet}' (найдено {dish_diet_tag})"
                
                elif user_diet == 'pescatarian':
                    # Pescatarian может есть vegetarian, vegan, pescatarian
                    if dish_diet_tag not in ['vegetarian', 'vegan', 'pescatarian']:
                        return False, f"Блюдо не соответствует диете '{user_diet}' (найдено {dish_diet_tag})"
                
                elif user_diet == 'omnivore':
                    # Omnivore может есть все
                    pass
                
                else:
                    # Неизвестная диета - строгая проверка
                    return False, f"Блюдо не соответствует диете '{user_diet}' (найдено {dish_diet_tag})"
        
        # Проверка аллергенов через теги contains_*
        if 'allergies' in user_profile and user_profile['allergies']:
            user_allergies = [a.lower().strip() for a in user_profile['allergies']]
            
            # Маппинг аллергенов пользователя на теги блюд
            allergy_tag_mapping = {
                'gluten': 'contains_gluten',
                'dairy': 'contains_dairy',
                'nuts': 'contains_nuts',
                'eggs': 'contains_eggs',
                'soy': 'contains_soy',
                'fish': 'contains_fish',
                'shellfish': 'contains_shellfish',
                # Поддержка полных названий тегов
                'contains_gluten': 'contains_gluten',
                'contains_dairy': 'contains_dairy',
                'contains_nuts': 'contains_nuts',
                'contains_eggs': 'contains_eggs',
                'contains_soy': 'contains_soy',
                'contains_fish': 'contains_fish',
                'contains_shellfish': 'contains_shellfish',
            }
            
            for user_allergy in user_allergies:
                # Получаем соответствующий тег
                dish_allergy_tag = allergy_tag_mapping.get(user_allergy, None)
                
                if dish_allergy_tag and dish_allergy_tag in tags_lower:
                    # Форматируем название аллергена для сообщения
                    allergy_name = user_allergy.replace('contains_', '').replace('_', ' ')
                    return False, f"Содержит аллерген: {allergy_name}"
        
        # Проверка исключений (по названию блюда или ингредиентам)
        if 'exclude' in user_profile and user_profile['exclude']:
            exclude_list = [e.lower().strip() for e in user_profile['exclude']]
            
            # Проверяем название блюда
            if dish_name.lower() in exclude_list:
                return False, "Блюдо в списке исключений"
            
            # Проверяем ингредиенты
            ingredients_lower = [ing.lower() for ing in ingredients]
            for excluded in exclude_list:
                if excluded in ingredients_lower or any(excluded in ing for ing in ingredients_lower):
                    return False, f"Содержит исключаемый ингредиент: {excluded}"
        
        return True, None
    
    def compute_similarity(self, dish1: str, dish2: str) -> float:
        """
        Вычисляет косинусную близость между двумя блюдами.
        
        Args:
            dish1: Название первого блюда
            dish2: Название второго блюда
            
        Returns:
            Косинусная близость (от 0 до 1)
        """
        if dish1 not in self.dish_vectors or dish2 not in self.dish_vectors:
            return 0.0
        
        vec1 = self.dish_vectors[dish1].reshape(1, -1)
        vec2 = self.dish_vectors[dish2].reshape(1, -1)
        
        similarity = cosine_similarity(vec1, vec2)[0][0]
        return float(similarity)
    
    def recommend_dishes(
        self,
        current_dish: str,
        user_profile: Dict,
        top_n: int = 5
    ) -> List[Dict]:
        """
        Формирует Top-N рекомендаций похожих блюд с учетом предпочтений пользователя.
        
        Args:
            current_dish: Название текущего блюда
            user_profile: Профиль пользователя
            top_n: Количество рекомендаций
            
        Returns:
            Список словарей с рекомендациями:
                {
                    'name': название блюда,
                    'similarity': похожесть (0-1),
                    'reason': причина рекомендации,
                    'common_ingredients': общие ингредиенты
                }
        """
        if current_dish not in self.dishes:
            return []
        
        # Вычисляем похожесть со всеми блюдами
        similarities = []
        for dish_name in self.dishes.keys():
            if dish_name == current_dish:
                continue  # Пропускаем само текущее блюдо
            
            # Проверяем, разрешено ли блюдо
            is_allowed, reason = self.is_dish_allowed(dish_name, user_profile)
            if not is_allowed:
                continue
            
            similarity = self.compute_similarity(current_dish, dish_name)
            similarities.append((dish_name, similarity))
        
        # Сортируем по убыванию похожести
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Берем топ-N
        top_dishes = similarities[:top_n]
        
        # Формируем результат с объяснениями
        recommendations = []
        current_ingredients = get_dish_ingredients(current_dish, self.dishes)
        
        for dish_name, similarity in top_dishes:
            dish_ingredients = get_dish_ingredients(dish_name, self.dishes)
            common_ingredients = find_common_ingredients(current_ingredients, dish_ingredients)
            
            # Формируем причину рекомендации
            if common_ingredients:
                reason = f"Содержит общие ингредиенты: {', '.join(common_ingredients[:3])}"
                if len(common_ingredients) > 3:
                    reason += f" и еще {len(common_ingredients) - 3}"
            else:
                reason = "Похожее блюдо по составу"
            
            recommendations.append({
                'name': dish_name,
                'similarity': round(similarity, 3),
                'reason': reason,
                'common_ingredients': common_ingredients
            })
        
        return recommendations

