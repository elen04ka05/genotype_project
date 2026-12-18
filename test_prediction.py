
from ml.predict import AscochytaPredictor

predictor = AscochytaPredictor()

# Тестовая последовательность из 1107 токенов
test_sequence = [1] * predictor.max_seq_len

results = predictor.predict([test_sequence])

print("Результат предсказания:")
print(results)
