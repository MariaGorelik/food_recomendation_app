"""
Скрипт для офлайн-тестирования рекомендательной системы.

Функции:
- прогон рекомендаций для пар (блюдо, профиль пользователя) из JSON файлов в папке `testing`;
- вычисление метрики Constraint Satisfaction Rate (CSR) для каждого теста;
- сохранение подробных результатов и итогового среднего CSR в `testing/`.

Ожидаемая структура файлов:

testing/dishes_for_test.json
{
  "test_dishes": [
    {
      "name": "apple_pie"
    },
    {
      "name": "pizza_margherita"
    }
  ]
}

testing/users_for_test.json
{
  "user_profiles": [
    {
      "id": "user_1",
      "name": "Вегетарианец без аллергий",
      "dietary_preference": "vegetarian",
      "allergies": ["nuts"],
      "exclude": ["pork"]
    }
  ]
}
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple

from app.recommender import DishRecommender


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
TESTING_DIR = PROJECT_ROOT / "testing"

DEFAULT_DISHES_PATH = DATA_DIR / "dishes.json"
DEFAULT_VOCAB_PATH = DATA_DIR / "ingredient_vocab.json"

TEST_DISHES_FILE = TESTING_DIR / "dishes_for_test.json"
TEST_USERS_FILE = TESTING_DIR / "users_for_test.json"

RESULTS_DETAIL_FILE = TESTING_DIR / "csr_results_detail.json"
RESULTS_SUMMARY_FILE = TESTING_DIR / "csr_summary.json"


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_user_profile(raw_user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Преобразует структуру пользователя из users_for_test.json
    в формат, ожидаемый рекомендательной системой.
    """
    return {
        "diet": raw_user.get("dietary_preference", "") or "",
        "allergies": raw_user.get("allergies", []) or [],
        "exclude": raw_user.get("exclude", []) or [],
    }


def compute_csr_for_test_case(
    recommender: DishRecommender,
    input_dish: str,
    user_profile: Dict[str, Any],
    top_n: int = 5,
) -> Tuple[float, Dict[str, Any]]:
    """
    Считает CSR для одной пары (блюдо, профиль пользователя).

    CSR = число допустимых рекомендаций / top_n
    Допустимость проверяется через is_dish_allowed().
    """
    recommendations = recommender.recommend_dishes(
        current_dish=input_dish,
        user_profile=user_profile,
        top_n=top_n,
    )

    allowed_count = 0
    rec_results: List[Dict[str, Any]] = []

    for rec in recommendations:
        rec_name = rec["name"]
        is_allowed, reason = recommender.is_dish_allowed(rec_name, user_profile)
        if is_allowed:
            allowed_count += 1

        rec_results.append(
            {
                "name": rec_name,
                "similarity": rec.get("similarity"),
                "reason": rec.get("reason"),
                "is_allowed": is_allowed,
                "violation_reason": reason,
            }
        )

    # Если рекомендаций меньше top_n (например, мало допустимых блюд),
    # считаем CSR относительно фактического числа рекомендаций,
    # но в отчете фиксируем ожидаемый top_n.
    denom = top_n if top_n > 0 else 1
    csr_value = allowed_count / denom

    detail = {
        "input_dish": input_dish,
        "user_profile": user_profile,
        "top_n": top_n,
        "allowed_count": allowed_count,
        "csr": csr_value,
        "recommendations": rec_results,
    }

    return csr_value, detail


def run_csr_tests() -> None:
    """
    Основная функция:
    - загружает рекомендательную систему;
    - читает тестовые блюда и профили пользователей;
    - прогоняет все пары (блюдо, пользователь);
    - сохраняет результаты в папку testing;
    - печатает итоговый CSR.
    """
    print("=" * 80)
    print("🔍 Запуск офлайн-тестов рекомендательной системы (CSR)")
    print("=" * 80)
    print()

    # Создаем директорию testing, если её нет
    os.makedirs(TESTING_DIR, exist_ok=True)

    # Загружаем рекомендательную систему
    print("📦 Загрузка рекомендательной системы...")
    recommender = DishRecommender(
        dishes_path=str(DEFAULT_DISHES_PATH),
        vocab_path=str(DEFAULT_VOCAB_PATH),
    )
    print(f"   Блюд в базе: {len(recommender.dishes)}")
    print()

    # Загружаем тестовые данные
    print(f"📂 Чтение тестовых файлов из папки '{TESTING_DIR.name}'")
    dishes_data = load_json(TEST_DISHES_FILE)
    users_data = load_json(TEST_USERS_FILE)

    test_dishes_raw = dishes_data.get("test_dishes", [])
    user_profiles_raw = users_data.get("user_profiles", [])

    # Имя блюда берем из поля "name"
    test_dish_names = [d["name"] for d in test_dishes_raw if "name" in d]

    if not test_dish_names:
        raise ValueError("В файле dishes_for_test.json не найдено ни одного блюда с полем 'name'")
    if not user_profiles_raw:
        raise ValueError("В файле users_for_test.json не найдено ни одного профиля пользователя")

    print(f"   Тестовых блюд: {len(test_dish_names)}")
    print(f"   Профилей пользователей: {len(user_profiles_raw)}")
    print()

    # Перебираем все пары (блюдо, пользователь)
    all_details: List[Dict[str, Any]] = []
    csr_values: List[float] = []

    total_tests = len(test_dish_names) * len(user_profiles_raw)
    print(f"▶️  Всего тест-кейсов: {total_tests}")
    print()

    test_index = 0
    for dish_name in test_dish_names:
        if dish_name not in recommender.dishes:
            print(f"⚠️  Блюдо '{dish_name}' отсутствует в основной базе dishes.json — пропускаю.")
            continue

        for raw_user in user_profiles_raw:
            test_index += 1
            user_id = raw_user.get("id", f"user_{test_index}")
            user_profile = build_user_profile(raw_user)

            print(f"[{test_index:03d}/{total_tests}] Блюдо='{dish_name}', пользователь='{user_id}'")

            csr_value, detail = compute_csr_for_test_case(
                recommender=recommender,
                input_dish=dish_name,
                user_profile=user_profile,
                top_n=5,
            )

            csr_values.append(csr_value)
            # Добавляем метаданные пользователя в детальный результат
            detail["user_meta"] = {
                "id": user_id,
                "name": raw_user.get("name"),
                "description": raw_user.get("description"),
            }
            all_details.append(detail)

    if not csr_values:
        print("\n❌ Не удалось посчитать ни одного CSR (возможно, все блюда отсутствуют в основной базе).")
        return

    avg_csr = sum(csr_values) / len(csr_values)

    # Сохраняем результаты
    results_detail = {
        "tests_count": len(all_details),
        "results": all_details,
    }
    with RESULTS_DETAIL_FILE.open("w", encoding="utf-8") as f:
        json.dump(results_detail, f, ensure_ascii=False, indent=2)

    results_summary = {
        "tests_count": len(all_details),
        "average_csr": avg_csr,
    }
    with RESULTS_SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("✅ Тестирование завершено")
    print(f"   Количество успешных тестов: {len(all_details)}")
    print(f"   Средний CSR по всем тестам: {avg_csr:.3f}")
    print()
    print(f"   Детальные результаты: {RESULTS_DETAIL_FILE}")
    print(f"   Сводка по CSR:        {RESULTS_SUMMARY_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    run_csr_tests()


