# #55 TextCNN — выбор конфигурации по validation

Правило из протокола (#54): лучший validation macro-F1; внутри запуска — лучшая эпоха, остановка после двух эпох без роста, не больше 15.

| Конфигурация | Эпох пройдено | Выбрана эпоха | Остановка | Validation macro-F1 | Neutral F1 |
|---|---:|---:|---|---:|---:|
| `balanced_train` | 9 | 7 | две эпохи без роста | **0,6867** | 0,292 |
| `none` | 8 | 6 | две эпохи без роста | 0,6758 | 0,236 |

**Выбрана `balanced_train`.** Комплект — `models/textcnn_balanced/` (вне Git), контрольные суммы файлов — в `reports/textcnn_balanced/run_metadata.json`.

Код — `defense/train_textcnn.py`, запуск `python -m defense.train_textcnn --config configs/textcnn_balanced.json`. Файл перенесён из `src/` без изменений: оценщик T13 не допускает новых модулей в `src/` после фиксации T12. Сумма файла совпадает с `script_sha256` в `run_metadata.json`.

Обучение: Mac M1, процессор, 2 потока; 50 и 43 минуты. Предсказания после загрузки комплекта совпали с исходными, одиночные — с пакетными.

Test не читался. Прерванный медленный запуск — `reports/textcnn_aborted_slow_balanced/`, в выборе не участвует.
