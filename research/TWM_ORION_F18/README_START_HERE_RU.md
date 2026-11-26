# TWM ORION F18 — воспроизводимый отрицательный эксперимент

**Статус:** `REJECT_NO_SYSTEM_GAIN`. **Baseline:** TWM ORION NC3; не изменялся. **Родитель:** неизменённый архив F17 (`upstream_F17.zip`), содержащий всю предшествующую цепочку.

## Файлы

- `code/orion_f18.py`: построение информативных пар, обучение, нефильтрованный EXAM, диагностические пары, closed-loop rollout и отчёт.
- `code/posthoc_analysis.py`, `code/coverage.py`: постфактум анализ, который не участвует в обучении или выборе checkpoint.
- `configs/PROTOCOL_FROZEN.json` и SHA256: фиксированная постановка до обучения.
- `checkpoints/`: четыре новых checkpoint — CE Control и Pair Swap, два seed.
- `results/`: все журналы, TRAIN/DEV/EXAM, rollout, отдельные ограничения доступа к информативным парам и posthoc.
- `docs/TECHNICAL_REPORT_RU.md`: полный технический отчёт; `docs/PLAIN_LANGUAGE_RU.md`: объяснение простым языком; `docs/HISTORY_APPEND_RU.md`: история.
- `MANIFEST_SHA256.txt`: контрольные суммы файлов, кроме самого манифеста.

## Среда и команды

Из **чистой распаковки папки** `TWM_ORION_F18/`:

```bash
python code/orion_f18.py tests
python code/orion_f18.py report
python code/posthoc_analysis.py
python code/coverage.py
python code/repro_check.py
```

При первом запуске код автоматически раскрывает неизменённый `upstream_F17.zip` в `dependency/` (она не включается повторно в архив). Никакой сетевой доступ не требуется. Для повторного **обучения с нуля** используйте отдельную копию архива: архивный `results/EXAM_UNLOCKED` специально предотвращает дополнительную настройку checkpoint после раскрытия EXAM; удаление этого защитного файла допустимо только в отдельной репликационной копии, результаты оригинала переписывать нельзя.

Оригинальные команды до раскрытия EXAM: `train --parent 821 --seed 1021`, `train --parent 823 --seed 1023`, затем `exam`, `paired_exam`, `rollout` для обоих seed, потом `report`, posthoc и `repro_check`. Протокол нельзя менять после раскрытия EXAM.

**Главное ограничение:** это синтетическая задача на 24 заданных Python-учителем очередностях, а не способность открывать произвольные новые законы. Информативные пары отбирались с offline teacher-метками, но сам scorer их при inference не использует. Исторические H90 NC3 не сопоставимы напрямую с H90 этой отдельной задачи.
