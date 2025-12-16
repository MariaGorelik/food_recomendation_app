"""
Скрипт для проверки корректности настройки проекта.
Проверяет наличие необходимых файлов и возможность загрузки компонентов.
"""

import os
import sys

def check_files():
    """Проверяет наличие необходимых файлов."""
    required_files = {
        "data/model.pth": "Модель классификации",
        "data/dishes.json": "База знаний блюд"
    }
    
    missing_files = []
    for file_path, description in required_files.items():
        if not os.path.exists(file_path):
            missing_files.append(f"  ❌ {file_path} - {description}")
        else:
            print(f"  ✓ {file_path} - {description}")
    
    return len(missing_files) == 0, missing_files


def check_imports():
    """Проверяет возможность импорта модулей."""
    try:
        from app.model import DishClassifier
        print("  ✓ app.model импортирован")
    except Exception as e:
        print(f"  ❌ Ошибка импорта app.model: {e}")
        return False
    
    try:
        from app.recommender import DishRecommender
        print("  ✓ app.recommender импортирован")
    except Exception as e:
        print(f"  ❌ Ошибка импорта app.recommender: {e}")
        return False
    
    try:
        from app.utils import load_dishes_db
        print("  ✓ app.utils импортирован")
    except Exception as e:
        print(f"  ❌ Ошибка импорта app.utils: {e}")
        return False
    
    return True


def check_dependencies():
    """Проверяет установленные зависимости."""
    dependencies = {
        "torch": "PyTorch",
        "torchvision": "Torchvision",
        "streamlit": "Streamlit",
        "PIL": "Pillow",
        "numpy": "NumPy",
        "sklearn": "scikit-learn"
    }
    
    all_ok = True
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {name} установлен")
        except ImportError:
            print(f"  ❌ {name} не установлен")
            all_ok = False
    
    return all_ok


def main():
    """Основная функция проверки."""
    print("=" * 60)
    print("Проверка настройки проекта Food Recommender")
    print("=" * 60)
    
    print("\n1. Проверка файлов:")
    files_ok, missing = check_files()
    if not files_ok:
        print("\nОтсутствующие файлы:")
        for msg in missing:
            print(msg)
        print("\n⚠️  Добавьте недостающие файлы в соответствующие директории.")
    
    print("\n2. Проверка зависимостей:")
    deps_ok = check_dependencies()
    if not deps_ok:
        print("\n⚠️  Установите недостающие зависимости:")
        print("   pip install -r requirements.txt")
    
    print("\n3. Проверка импортов:")
    imports_ok = check_imports()
    
    print("\n" + "=" * 60)
    if files_ok and deps_ok and imports_ok:
        print("✓ Все проверки пройдены! Проект готов к использованию.")
        print("\nЗапуск приложения:")
        print("   streamlit run app/main.py")
    else:
        print("⚠️  Обнаружены проблемы. Исправьте их перед запуском.")
    print("=" * 60)


if __name__ == "__main__":
    main()

