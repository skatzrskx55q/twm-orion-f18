# ORION F18 — Causal Preference Scoring

[English](README.md) · [Карточка модели](docs/MODEL_CARD_RU.md) · [Релиз](https://github.com/skatzrskx55q/twm-orion-f18/releases/tag/v0.1.0-research)

> Исследовательский предварительный релиз · 0.1.0-research · **Отрицательный диагностический эксперимент**

## Обзор

Обучаемое переключение причинных предпочтений по наблюдениям и действиям, скоринг 16 заданных масок; pair-swap против CE-контроля.

В релизе исследуются переходы под действием команд в структурированных синтетических мирах. Модель предсказывает изменение состояния по наблюдениям, заданным исходным протоколом. Пакет предназначен для контролируемых абляций и повторения экспериментов с переходами или траекториями.

## Архитектура

```mermaid
flowchart TD
    A["Наблюдения, действия и 16 масок"]
    B["Оценщик pair-swap или cross-entropy"]
    C["Выбранная маска"]
    D["Типизированная траектория"]
    A --> B --> C --> D
```

Исходный код и схема работы описаны в [ARCHITECTURE.md](ARCHITECTURE.md).

## Исторические результаты

Показатели взяты из исторического синтетического эксперимента. [Описание результатов](BENCHMARKS.md) содержит ссылки на исходные материалы.

| Эксперимент | Результат | Контроль |
|---|---:|---|
| Точные траектории H90 | 0/16 | — |
| Решение о продвижении | `REJECT_NO_SYSTEM_GAIN` | — |

## Быстрый старт

Linux x86-64 CPU, Python 3.13 и от 1 GiB рабочего места на диске плюс место для зависимостей. [Установка и запуск из ZIP](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-orion-f18.git
cd twm-orion-f18
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-orion-f18-demo demo
```

Исходная команда `tests` проверяет оценщик кандидатов на синтетических сценариях.

## Обучение и воспроизведение

Исторический оценщик обучается с замороженной родительской моделью и исходным протоколом парных данных.

```bash
python run.py --keep ../twm-orion-f18-training native -- code/orion_f18.py train --parent 821 --seed 1021
```

[Исходное руководство](research/TWM_ORION_F18/README_START_HERE_RU.md) · [Инструкция по воспроизведению](docs/REPRODUCTION_RU.md)

## Данные и структура репозитория

Включены веса pair-swap и cross-entropy для двух seed.

Исторические данные, код, веса и метрики лежат в `research/`. Перед запуском обёртка создаёт отдельную копию исходного дерева. В `research_manifest.json` записаны исходные SHA-256. В `validation/` хранятся архивные и новые проверки.

## Проверки и ограничения

`check` **PASS** · `demo` **PASS**. Выборочные проверки охватывают указанные исходные команды. [Журналы и окружение](validation/linux-cpu.md).

Информативные пары отобраны offline-учителем; runtime оценивает заданные кандидаты.

## TWM Research Series

[twm-hu1-f11](https://github.com/skatzrskx55q/twm-hu1-f11) · [twm-orion-f22-f23](https://github.com/skatzrskx55q/twm-orion-f22-f23) · [Каталог серии](SERIES.md)

## Лицензия и цитирование

Материалы TWM выпущены под [MIT](LICENSE). Исходное авторство указано в [лицензионных уведомлениях](LICENSE_NOTICE.md). Для цитирования релиза используйте [CITATION.cff](CITATION.cff) и указывайте исходный эксперимент и seed.
