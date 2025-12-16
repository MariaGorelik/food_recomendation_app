"""
Утилита для проверки корректности JSON файла dishes.json.
Помогает найти и исправить синтаксические ошибки.
"""

import json
import sys
from pathlib import Path


def validate_json_file(file_path: str) -> bool:
    """
    Проверяет корректность JSON файла.
    
    Args:
        file_path: Путь к JSON файлу
        
    Returns:
        True если файл корректен, False иначе
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"❌ Файл не найден: {file_path}")
        return False
    
    print(f"📂 Проверка файла: {file_path}")
    print(f"   Размер: {file_path.stat().st_size / 1024:.2f} KB")
    print("-" * 60)
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            dishes = json.loads(content)
        
        print("✅ JSON файл корректен!")
        print(f"   Загружено блюд: {len(dishes)}")
        
        # Проверяем структуру
        print("\n📋 Проверка структуры данных...")
        errors = []
        warnings = []
        
        diet_tags = ['vegetarian', 'vegan', 'pescatarian', 'omnivore']
        allergy_tags = [
            'contains_gluten', 'contains_dairy', 'contains_nuts',
            'contains_eggs', 'contains_soy', 'contains_fish', 'contains_shellfish'
        ]
        
        for dish_name, dish_data in dishes.items():
            # Проверка обязательных полей
            if 'ingredients' not in dish_data:
                errors.append(f"  ❌ {dish_name}: отсутствует поле 'ingredients'")
            elif not isinstance(dish_data['ingredients'], list):
                errors.append(f"  ❌ {dish_name}: 'ingredients' должен быть массивом")
            
            if 'tags' not in dish_data:
                errors.append(f"  ❌ {dish_name}: отсутствует поле 'tags'")
            elif not isinstance(dish_data['tags'], list):
                errors.append(f"  ❌ {dish_name}: 'tags' должен быть массивом")
            else:
                # Проверка диетических тегов
                dish_tags = [tag.lower() for tag in dish_data['tags']]
                diet_tags_found = [tag for tag in dish_tags if tag in diet_tags]
                
                if len(diet_tags_found) == 0:
                    errors.append(f"  ❌ {dish_name}: отсутствует диетический тег (нужен один из: {', '.join(diet_tags)})")
                elif len(diet_tags_found) > 1:
                    warnings.append(f"  ⚠️  {dish_name}: найдено несколько диетических тегов: {diet_tags_found}")
        
        if errors:
            print("\n❌ Найдены ошибки:")
            for error in errors:
                print(error)
        
        if warnings:
            print("\n⚠️  Найдены предупреждения:")
            for warning in warnings:
                print(warning)
        
        if not errors and not warnings:
            print("   ✅ Все проверки пройдены!")
        
        return len(errors) == 0
        
    except json.JSONDecodeError as e:
        print(f"❌ Ошибка парсинга JSON:")
        print(f"   Строка: {e.lineno}")
        print(f"   Колонка: {e.colno}")
        print(f"   Позиция: {e.pos}")
        print(f"   Сообщение: {e.msg}")
        
        # Показываем контекст ошибки
        if e.doc:
            lines = e.doc.split('\n')
            error_line_idx = e.lineno - 1
            
            print(f"\n📄 Контекст ошибки:")
            # Показываем 3 строки до и после ошибки
            start = max(0, error_line_idx - 3)
            end = min(len(lines), error_line_idx + 4)
            
            for i in range(start, end):
                marker = ">>> " if i == error_line_idx else "    "
                line_num = f"{i + 1:4d}"
                print(f"{marker}{line_num}: {lines[i]}")
                
                if i == error_line_idx:
                    # Показываем указатель на позицию ошибки
                    pointer = " " * (e.colno + 8) + "^" * max(1, len(lines[i][e.colno-1:e.colno+10]))
                    print(f"     {pointer}")
        
        return False
    
    except Exception as e:
        print(f"❌ Неожиданная ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Основная функция."""
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "data/dishes.json"
    
    print("=" * 60)
    print("🔍 Валидация JSON файла dishes.json")
    print("=" * 60)
    print()
    
    is_valid = validate_json_file(file_path)
    
    print()
    print("=" * 60)
    if is_valid:
        print("✅ Файл корректен и готов к использованию!")
        sys.exit(0)
    else:
        print("❌ Файл содержит ошибки. Исправьте их перед использованием.")
        print("\n💡 Советы по исправлению:")
        print("   - Проверьте запятые между элементами")
        print("   - Убедитесь, что все строки в кавычках")
        print("   - Проверьте закрывающие скобки и фигурные скобки")
        print("   - Используйте онлайн-валидатор JSON (например, jsonlint.com)")
        sys.exit(1)


if __name__ == "__main__":
    main()

