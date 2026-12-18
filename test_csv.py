
from pathlib import Path

from ml.predict import AscochytaPredictor
from ml.data_loader import parse_sequences

predictor = AscochytaPredictor()

# Путь к твоему CSV-файлу
csv_path = Path("masked_sequences_ids.csv")

if not csv_path.exists():
    raise FileNotFoundError(
        f"Файл не найден: {csv_path.resolve()}"
    )

# Читаем CSV
content = csv_path.read_bytes()

# Преобразуем строки в последовательности токенов
sequences = parse_sequences(
    content=content,
    max_seq_len=predictor.max_seq_len,
    vocab_size=predictor.vocab_size,
)

print("CSV успешно прочитан!")
print("Количество образцов:", len(sequences))
print("Длина последовательности:", len(sequences[0]))

# Запускаем предсказание
results = predictor.predict(sequences)

print("\nРезультаты:")
for i, result in enumerate(results, start=1):
    print(
        f"Образец {i}: "
        f"класс {result['predicted_class']}, "
        f"вероятности {result['probabilities']}"
    )
