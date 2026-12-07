# BalanceOS Model API

FastAPI сервіс для тренування моделі та передбачень за даними з PostgreSQL.

## Структура

```text
app/
├── main.py                  # Запуск FastAPI
├── endpoints/
│   ├── training.py          # POST /train-model
│   └── inference.py         # POST /predict
├── services/
│   ├── model.py             # Тренування, збереження й передбачення
│   └── utils.py             # Підготовка даних
├── database/
│   ├── database.py          # Підключення до БД
│   ├── models.py            # SQLAlchemy-таблиці
│   ├── crud.py              # Запис результатів
│   └── init_db.py           # Створення таблиць і timestamp
└── schemas.py               # Pydantic-схеми запитів і відповідей
models/                      # Збережена модель
README.md
requirements.txt
```

`src/` містить матеріали попередньої лабораторної. Модель використовує таблицю ознак `public.digital_behavior_clean` за замовчуванням. Налаштуйте підключення й `FEATURES_TABLE` у `.env`.

## Запуск

```powershell
py -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Відкрийте документацію API за адресою <http://127.0.0.1:8000/docs>.

## Тренування

Викличте `POST /train-model` без тіла запиту. Ендпоінт читає ознаки, ділить записи у співвідношенні 90:10, тренує й зберігає модель у `models/`. Передбачення для train-записів додаються в `predictions` із `source="train"`. Відповідь містить `predict_request_example` для одиничного виклику `/predict`.

## Передбачення

Одиничний запит:

```json
{
  "source_id": "manual-001",
  "timestamp": "2026-12-01T12:00:00Z",
  "features": {
    "night_time_usage_hours": 2.4,
    "sleep_hours": 6.5,
    "outdoor_time_hours": 1.2
  }
}
```

`features` має містити всі ознаки, використані під час тренування. Скопіюйте повний приклад із відповіді `/train-model`, щоб отримати коректний набір полів.

Щоб передбачити одразу для всіх 10% `new_input`, передайте:

```json
{"mode": "new_input"}
```

Цей набір зберігається разом із поточною моделлю під час `/train-model`. Пакетна відповідь містить кількість записів і передбачення для кожного з них. Обидва режими додають результати до `predictions` із `source="inference"`, а вхідні параметри — до `inference_inputs`.

## Таблиці

- `predictions`: джерело (`train` або `inference`), модель і запуск, ID та timestamp запису, істинна мітка за наявності, передбачена мітка, категорія й імовірність.
- `inference_inputs`: ID передбачення, ID джерела, час отримання та повні параметри запиту у JSONB.
- Таблиця ознак повинна мати `timestamp`. Під час запуску сервіс додає його, заповнює відсутні значення та встановлює поточний час за замовчуванням.
