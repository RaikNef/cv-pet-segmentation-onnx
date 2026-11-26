# Семантическая сегментация изображений (U-Net + ONNX)

Попиксельная 3-классовая сегментация (объект / фон / граница) на *Oxford-IIIT Pet* (7 349 фото, `224×224`): `U-Net` с `timm`-энкодерами на PyTorch (`AMP fp16`), аугментации `Albumentations`, гибридный лосс `CE + Dice`, экспорт в `ONNX Runtime` и автотесты эквивалентности.

![Примеры сегментации и метрики](segmentation_results.png)

## Что сделано

* Сплиты: `train = 3 128`, `val = 552`, официальный holdout `test = 3 669` изображений. Классы маски: `0` — объект, `1` — фон, `2` — граница.
* Обе модели обучены на равной дистанции в **8 эпох** (`AdamW`, `lr = 3e-4`, `CosineAnnealingLR`, RTX 4060):
  * Бейзлайн: `U-Net ResNet-18` (14.3M параметров), `CrossEntropyLoss`, без аугментаций.
  * Основная: `U-Net ResNet-34` (24.4M параметров), `0.5 * CE + 0.5 * Dice Loss`, `Albumentations` (`HorizontalFlip`, `Affine` с `fill_mask=1` под фон, `RandomBrightnessContrast`).
* Экспортировал лучшую модель в `ONNX FP32` (opset 17) и `Dynamic INT8`, замерил CPU latency отдельным скриптом `benchmark_onnx.py` и проверил совпадение выходов тестами `pytest` (`max |Δ| = 8.76e-6 < 1e-4`).

## Результаты (test `N = 3 669`, по 8 эпох)

| Модель | Парам. | mIoU | mDice | Boundary IoU | Pet FG IoU | Pet FG Dice | Pixel Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net ResNet-18 (CE) | 14.3M | 0.8002 | 0.8805 | 0.5867 | 0.9111 | 0.9535 | 93.08% |
| U-Net ResNet-34 (CE + Dice, Aug) | 24.4M | **0.8161** | **0.8916** | **0.6175** | **0.9220** | **0.9594** | **93.65%** |
| Прирост | — | **+1.59 п.п.** | **+1.11 п.п.** | **+3.08 п.п.** | **+1.09 п.п.** | **+0.59 п.п.** | **+0.57 п.п.** |

Сильнее всего вырос сложный класс границ (`Boundary IoU +3.08 п.п.`).

**In-process CPU-инференс `U-Net ResNet-34` (`batch = 1`, `224×224`, 4 потока):**

| Runtime | p50 | p95 | FPS | Ускорение | Размер |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 105.80 мс | 109.89 мс | 9.4 | 1.00× | 93.2 МБ |
| ONNX Runtime FP32 | **68.82 мс** | **70.17 мс** | **14.6** | **1.54×** | 93.2 МБ |
| ONNX Runtime Dynamic INT8 | 1 682.37 мс | 2 066.43 мс | 0.6 | 0.06× | **23.4 МБ (-74.9%)** |

На свертках (`Conv2d`) динамическое `INT8` без статической калибровки активаций (Static QDQ) сжимает файл на `74.9%`, но сильно замедляет CPU — для реального ускорения на CPU оптимален `ONNX Runtime FP32` (**1.54×**, `p95` со `109.9` до `70.2 мс`).

## Запуск

Файлы: `train.py`, `benchmark_onnx.py`, `tests/test_onnx_parity.py`, `segmentation_metrics.json`, `segmentation_results.png`.

```bash
pip install -r requirements.txt
python train.py
python benchmark_onnx.py
pytest -v
```
