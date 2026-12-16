"""Модули, добавленные к защите после фиксации T12.

Оценщик T13 (``src/evaluate.py::_check_frozen_files``) не допускает новых модулей в ``src/``
после фиксации T12, поэтому новый код лежит здесь — так же, как HTTP-сервис #58 лежит в ``app/``.
Модули из ``src/`` можно импортировать отсюда, замороженные файлы не меняются.

``train_textcnn.py`` (#55) перенесён из ``src/`` без изменений, чтобы ``script_sha256``
в ``reports/textcnn_*/run_metadata.json`` совпадал с файлом. Строка запуска в его
docstring осталась прежней; запускать так::

    python -m defense.train_textcnn --config configs/textcnn_balanced.json
"""
