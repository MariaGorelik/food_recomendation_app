"""
Вспомогательные функции для работы с базой знаний блюд.
"""

import json
import os
from typing import Dict, List, Set, Optional
import numpy as np
from collections import Counter


def load_dishes_db(dishes_path: str) -> Dict:
    """
    Загружает базу знаний блюд из JSON файла.
    
    Args:
        dishes_path: Путь к файлу dishes.json
        
    Returns:
        Словарь с данными о блюдах
        
    Raises:
        FileNotFoundError: Если файл не найден
        json.JSONDecodeError: Если файл содержит синтаксические ошибки JSON
    """
    if not os.path.exists(dishes_path):
        raise FileNotFoundError(f"Файл базы знаний не найден: {dishes_path}")
    
    try:
        with open(dishes_path, 'r', encoding='utf-8') as f:
            dishes = json.load(f)
    except json.JSONDecodeError as e:
        # Формируем детальное сообщение об ошибке
        error_msg = (
            f"Ошибка парсинга JSON в файле {dishes_path}:\n"
            f"  Строка {e.lineno}, колонка {e.colno}\n"
            f"  Позиция: {e.pos}\n"
            f"  Сообщение: {e.msg}\n"
            f"\nПроверьте синтаксис JSON файла. "
            f"Возможные проблемы:\n"
            f"  - Отсутствующая запятая\n"
            f"  - Лишняя запятая в конце массива/объекта\n"
            f"  - Незакрытые кавычки\n"
            f"  - Некорректные символы"
        )
        raise json.JSONDecodeError(error_msg, e.doc, e.pos) from e
    
    return dishes


def build_ingredient_vocabulary(dishes: Dict) -> Dict[str, int]:
    """
    Создает словарь всех уникальных ингредиентов из базы знаний.
    
    Args:
        dishes: Словарь с данными о блюдах
        
    Returns:
        Словарь {ingredient: index} для всех ингредиентов
    """
    all_ingredients = set()
    
    for dish_data in dishes.values():
        if 'ingredients' in dish_data:
            all_ingredients.update(dish_data['ingredients'])
    
    # Сортируем для детерминированности
    sorted_ingredients = sorted(all_ingredients)
    vocab = {ingredient: idx for idx, ingredient in enumerate(sorted_ingredients)}
    
    return vocab


def save_ingredient_vocab(vocab: Dict[str, int], vocab_path: str):
    """
    Сохраняет словарь ингредиентов в JSON файл.
    
    Args:
        vocab: Словарь ингредиентов
        vocab_path: Путь для сохранения
    """
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_ingredient_vocab(vocab_path: str) -> Dict[str, int]:
    """
    Загружает словарь ингредиентов из JSON файла.
    
    Args:
        vocab_path: Путь к файлу словаря
        
    Returns:
        Словарь ингредиентов
    """
    if not os.path.exists(vocab_path):
        return {}
    
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    
    return vocab


def ingredients_to_vector(ingredients: List[str], vocab: Dict[str, int]) -> np.ndarray:
    """
    Преобразует список ингредиентов в бинарный вектор.
    
    Args:
        ingredients: Список названий ингредиентов
        vocab: Словарь ингредиентов {ingredient: index}
        
    Returns:
        Бинарный numpy массив, где 1 означает наличие ингредиента
    """
    vector = np.zeros(len(vocab), dtype=np.float32)
    
    for ingredient in ingredients:
        if ingredient in vocab:
            vector[vocab[ingredient]] = 1.0
    
    return vector


def get_dish_ingredients(dish_name: str, dishes: Dict) -> List[str]:
    """
    Извлекает список ингредиентов для блюда.
    
    Args:
        dish_name: Название блюда
        dishes: База знаний блюд
        
    Returns:
        Список ингредиентов или пустой список, если блюдо не найдено
    """
    if dish_name not in dishes:
        return []
    
    dish_data = dishes[dish_name]
    
    # Проверяем, что dish_data - это словарь, а не список
    if not isinstance(dish_data, dict):
        return []
    
    return dish_data.get('ingredients', [])


def get_dish_tags(dish_name: str, dishes: Dict) -> List[str]:
    """
    Извлекает теги блюда (например, 'vegetarian', 'vegan').
    
    Args:
        dish_name: Название блюда
        dishes: База знаний блюд
        
    Returns:
        Список тегов или пустой список
    """
    if dish_name not in dishes:
        return []
    
    dish_data = dishes[dish_name]
    
    # Проверяем, что dish_data - это словарь, а не список
    if not isinstance(dish_data, dict):
        return []
    
    return dish_data.get('tags', [])


def get_dish_calories(dish_name: str, dishes: Dict) -> Optional[int]:
    """
    Извлекает калорийность блюда.
    
    Args:
        dish_name: Название блюда
        dishes: База знаний блюд
        
    Returns:
        Калорийность или None
    """
    if dish_name not in dishes:
        return None
    
    dish_data = dishes[dish_name]
    
    # Проверяем, что dish_data - это словарь, а не список
    if not isinstance(dish_data, dict):
        return None
    
    return dish_data.get('calories')


def find_common_ingredients(ingredients1: List[str], ingredients2: List[str]) -> List[str]:
    """
    Находит общие ингредиенты между двумя блюдами.
    
    Args:
        ingredients1: Ингредиенты первого блюда
        ingredients2: Ингредиенты второго блюда
        
    Returns:
        Список общих ингредиентов
    """
    set1 = set(ingredients1)
    set2 = set(ingredients2)
    return list(set1.intersection(set2))

