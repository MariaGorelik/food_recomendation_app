"""
Скрипт для запуска Streamlit приложения.
Убеждается, что запуск происходит из корневой директории проекта.
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """Запускает Streamlit приложение."""
    # Получаем корневую директорию проекта (где находится этот файл)
    project_root = Path(__file__).parent.absolute()
    
    # Меняем рабочую директорию на корневую
    os.chdir(project_root)
    
    # Путь к main.py
    main_py = project_root / "app" / "main.py"
    
    if not main_py.exists():
        print(f"❌ Ошибка: файл {main_py} не найден!")
        print(f"   Убедитесь, что вы находитесь в корневой директории проекта.")
        sys.exit(1)
    
    print(f"📂 Рабочая директория: {project_root}")
    print(f"🚀 Запуск приложения: {main_py}")
    print("-" * 60)
    
    # Запускаем Streamlit
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(main_py)],
            check=True
        )
    except KeyboardInterrupt:
        print("\n\n👋 Приложение остановлено пользователем")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Ошибка при запуске: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

