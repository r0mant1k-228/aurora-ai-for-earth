# Aurora — ИИ-система раннего прогнозирования засухи и точного полива для Казахстана

Веб-прототип стартапа **Aurora** (направление **AI for Earth**, конкурс **YRYS AI Startup 2026–2027**).

> **Ключевое отличие от типовых решений:** вместо показа одной карты `NDVI` (когда урожай уже желтеет и теряется), **Aurora** объединяет несколько спутниковых и климатических индексов (**NDMI + NDVI + LST → VHI**), обучает ансамбль реальных ML-моделей на Python (`scikit-learn`), объясняет вклад факторов через **Explainable AI (XAI)** и даёт фермеру интерактивный **«What-If» симулятор полива** с расчётом потерь и экономии в тенге.

---

## Архитектура пайплайна

```mermaid
flowchart LR
    A["Copernicus Sentinel-2 L2A<br/>NDVI (B8/B4), NDMI (B8A/B11)"] --> D["Инженерия признаков<br/>NDMI Δ14д, LST аном., VCI/TCI → VHI"]
    B["Sentinel-3 SLSTR / Landsat 8–9<br/>LST (температура поверхности)"] --> D
    C["ERA5-Land / NASA POWER<br/>осадки, T воздуха, влага почвы, ET0"] --> D
    D --> E["ML-ядро (scikit-learn)<br/>GBC · RF · HistGB (monotonic)"]
    E --> F["FastAPI REST API<br/>/api/regions · /api/predict · /api/simulate"]
    F --> G["SpaceTech SaaS UI<br/>Leaflet · Chart.js · XAI · Симулятор"]
```

---

## Технологический стек

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, Jinja2
- **Machine Learning:** scikit-learn, NumPy, Pandas, Joblib (без заглушек и платных API-ключей)
- **Frontend:** HTML5 + Tailwind CSS (CDN) + Leaflet.js 1.9 + Chart.js 4.4 (dark aerospace UI, glassmorphism, адаптивная вёрстка)
- **Тесты:** pytest + FastAPI TestClient

---

## Открытые источники данных (для продакшн-интеграции)

| Источник | Назначение | Ссылка |
| --- | --- | --- |
| **Copernicus Sentinel-2 L2A** | NDVI (B8/B4) и ранний индекс влажности NDMI (B8A/B11), 10–20 м | https://dataspace.copernicus.eu/ |
| **Sentinel-3 SLSTR / Landsat 8–9 TIRS** | Температура земной поверхности (LST) для индекса TCI | https://earthexplorer.usgs.gov/ |
| **ERA5-Land (Copernicus CDS)** | Реанализ влажности почвы, осадков и температуры воздуха | https://cds.climate.copernicus.eu/ |
| **NASA POWER** | Агрометеорологические ряды, радиация и эвапотранспирация ET0 | https://power.larc.nasa.gov/ |

---

## Модели машинного обучения и фактические метрики

Временное разделение (out-of-time): обучение на **2020–2024 гг.**, проверка на **2025–2026 гг.**  
Датасет: **35 040** недельных спутниковых наблюдений (**12 628** вегетационных строк) по **6 областям** (Туркестанская, Кызылординская, Алматинская, Акмолинская, Костанайская, Жетысуская) и **96 полям** + **40 000** окон цифрового двойника.  
Доля засушливых окон (`VHI < 35` в горизонте 1–4 недель): **25.9%** (train: 20.8%, test: 38.5%).

| Модель | Задача | Метрики на тесте |
| --- | --- | --- |
| `GradientBoostingClassifier` (`n_estimators=250, max_depth=4, lr=0.06`) | Вероятность засухи на 14–30 дней (без `VHI` во входах) | **F1 = 0.7504**, **ROC-AUC = 0.8940**, **Accuracy = 0.8210** |
| `RandomForestRegressor` (`n_estimators=150, max_depth=12`) | Прогноз сезонных потерь урожая (FAO-33, %) | **R² = 0.8724**, **MAE = 6.90 п.п.** |
| `RandomForestRegressor` (multi-output, `n_estimators=80, max_depth=10`) | Прогноз `NDVI`, `NDMI`, `VHI` на `t+1…t+4` недели | **R² NDVI = 0.8536**, **R² NDMI = 0.8216**, **R² VHI = 0.6474** |
| `HistGradientBoostingRegressor` (с монотонными ограничениями) | Цифровой двойник поля (отклик потерь на полив и жару) | **R² = 0.9373**, **MAE = 2.52 п.п.** |

Размер сохранённого бандла `models/aurora_models.joblib`: **7.85 МБ**.  
Время полного обучения `train_model.py`: **~13–29 с** на CPU.

---

## Быстрый старт

### 1. Требования
- Python 3.11+ (проверено на Python 3.12.10)

### 2. Создание окружения и установка зависимостей
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Генерация данных и обучение ML-моделей
```powershell
.\.venv\Scripts\python.exe train_model.py
```
> Если модели ещё не обучены, сервер автоматически выполнит `train_all()` при первом запуске.

### 4. Запуск веб-сервера
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Откройте в браузере: **http://127.0.0.1:8000**

### 5. Запуск тестов
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## REST API эндпоинты

| Метод | Путь | Описание |
| --- | --- | --- |
| `GET` | `/` | Веб-интерфейс Aurora |
| `GET` | `/api/health` | Состояние сервиса и загруженных моделей |
| `GET` | `/api/regions?date=YYYY-MM-DD` | Снимок 6 областей, 96 полей и список доступных дат |
| `GET / POST` | `/api/predict` | Прогноз риска засухи, VHI, потери урожая, фин. риск, локальный/глобальный XAI, история и прогноз на 30 дней |
| `GET / POST` | `/api/simulate` | Симуляция полива («What-If»): спасённый урожай, экономия/перерасход воды, деньги в тенге, кривая отклика и ИИ-оптимум |
| `GET` | `/api/model-info` | Метрики ML-моделей, статистика датасета и открытые источники данных |

### Примеры запросов
```bash
# Прогноз по Туркестанской области
curl "http://127.0.0.1:8000/api/predict?region_id=turkestan"

# Симуляция полива (хлопок, 180 мм, +1.5 °C, 100 га)
curl -X POST "http://127.0.0.1:8000/api/simulate" \
  -H "Content-Type: application/json" \
  -d '{"region_id":"turkestan","crop":"cotton","irrigation_mm":180,"temp_anomaly":1.5,"area_ha":100}'
```

---

## Структура проекта

```text
YRYS AI Startup/
├── app/
│   ├── __init__.py
│   ├── data_generator.py   # Физико-математический генератор данных (2020–2026) и окон двойника
│   ├── ml_engine.py        # Обучение, XAI-окклюзия, прогноз 30 дн. и движок инференса
│   ├── schemas.py          # Pydantic-схемы запросов
│   └── main.py             # FastAPI приложение, роуты и автообучение при старте
├── templates/
│   └── index.html          # Единая страница SaaS-интерфейса Aurora
├── static/
│   ├── app.js              # Карта Leaflet, графики Chart.js, XAI, симулятор
│   ├── styles.css          # Dark aerospace UI, анимации, адаптивные стили
│   └── favicon.svg         # Векторная иконка
├── tests/
│   └── test_api.py         # Smoke- и контрактные тесты API
├── data/                   # Сгенерированные CSV (создаются train_model.py)
├── models/                 # aurora_models.joblib и metrics.json
├── train_model.py          # CLI-скрипт обучения и вывода метрик
├── requirements.txt
└── README.md
```

---

## Деплой в интернет (публичная ссылка для жюри)

Проект готов к деплою без платных API-ключей (через `Dockerfile` и `render.yaml` — модели обучаются на этапе сборки, поэтому сервис стартует мгновенно):

- **Render.com (проще всего):** загрузите проект в GitHub → `New +` → `Blueprint` (или `Web Service` с runtime `Docker`) → выберите репозиторий. Получите публичный URL без входа в аккаунт.
- **Hugging Face Spaces (Docker SDK):** создайте Space с SDK `Docker`, загрузите файлы проекта и добавьте в `README` Space параметр `app_port: 8000`.
- **Локально в Docker:**
  ```bash
  docker build -t aurora-ai .
  docker run -p 8000:8000 aurora-ai
  ```

---

## Открытые библиотеки и лицензии

- **Backend / ML:** FastAPI (MIT), Uvicorn (BSD-3), Pydantic (MIT), scikit-learn (BSD-3), Pandas / NumPy / Joblib (BSD-3)
- **Frontend:** Tailwind CSS (MIT), Leaflet.js (BSD-2), Chart.js (MIT), Esri Dark Gray Canvas & World Imagery
- **Каталоги ДЗЗ:** Copernicus Sentinel-2/3 и ERA5-Land (Copernicus Open Access / CC BY 4.0), USGS Landsat и NASA POWER (Public Domain)

---

## Отказ от ответственности по данным и дорожная карта

**Текущий прототип** обучен на **синтетическом, физически согласованном датасете**, откалиброванном по сезонной климатологии 6 областей Казахстана с использованием моделей **FAO-56 / Hargreaves ET0**, водного баланса почвы, композитного **VHI (VCI/TCI)** и формулы потерь урожая **FAO-33**. Это позволяет запускать проект «из коробки» без платных ключей и ограничений API.

**Следующие этапы (Roadmap):**
1. Подключение живого ETL-конвейера **Copernicus Data Space Ecosystem (Sentinel-2 L2A)**, **USGS Landsat Collection 2**, **ERA5-Land** и **NASA POWER**.
2. Валидация моделей на фактической областной урожайности Бюро национальной статистики РК.
3. Уведомления для агрономов в Telegram / WhatsApp и загрузка пользовательских GeoJSON-контуров полей.
