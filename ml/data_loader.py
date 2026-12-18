
def parse_sequences(content: bytes, max_seq_len: int, vocab_size: int):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Файл должен быть в формате UTF-8.")

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        raise ValueError("CSV-файл пуст.")

    sequences = []

    for line_number, line in enumerate(lines, start=1):
        parts = line.split(",")

        if len(parts) != max_seq_len:
            raise ValueError(
                f"Строка {line_number}: найдено {len(parts)} "
                f"токенов, ожидалось {max_seq_len}."
            )

        try:
            sequence = [int(token.strip()) for token in parts]
        except ValueError:
            raise ValueError(
                f"Строка {line_number}: обнаружен нецелый токен."
            )

        for token in sequence:
            if token < 0 or token >= vocab_size:
                raise ValueError(
                    f"Строка {line_number}: ID {token} "
                    f"вне диапазона 0–{vocab_size - 1}."
                )

        sequences.append(sequence)

    return sequences
