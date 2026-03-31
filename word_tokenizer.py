import re
from collections import Counter

class WordTokenizer:
    def __init__(self, min_freq=1):
        self._special_tokens = {"<PAD>": 0, "<UNK>": 1}
        self._vocab: dict[str, int] = self._special_tokens.copy()
        self._inverse_vocab: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._min_freq = min_freq

    def _preprocess(self, text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE)

    def train(self, corpus: list[str]):
        all_words = []
        for text in corpus:
            all_words.extend(self._preprocess(text))

        counts = Counter(all_words)
        print(f"counts:{counts}")
        for word, freq in counts.items():
            if freq >= self._min_freq:
                if word not in self._vocab:
                    idx = len(self._vocab)
                    self._vocab[word] = idx
                    self._inverse_vocab[idx] = word
        print(f"vocab size: {len(self._vocab)}")
        print(f"vocab:{self._vocab}")

    def encode(self, text: str) -> list[int]:
        tokens = self._preprocess(text)
        return [self._vocab.get(token, self._vocab["<UNK>"]) for token in tokens]

    def decode(self, ids: list[int]) -> str:
        tokens = [self._inverse_vocab.get(idx, "<UNK>") for idx in ids]
        return " ".join(tokens)

if __name__ == "__main__":
    corpus = [
        "Jangan jadi raja di kolam kecil",
        "Lebih baik jadi raja di lautan luas",
        "Diatas langit masih ada langit",
        "Dibawah langit ada gw",
        "Lo emang paling keren",
        "Gw sih biasa aja",
        "Karena gw masih makan nasi",
        "Gw mau makan",
        "Lo mau gw makan?"
    ]
    tokenizer = WordTokenizer(1)
    tokenizer.train(corpus)

    test_text = "jangan jadi raja di kolam kecil"
    ids = tokenizer.encode(test_text)
    print(f"teks: {test_text} -> ids: {ids}") # teks: jangan jadi raja di kolam kecil -> ids: [2, 3, 4, 5, 6, 7]
    print(f"decoded: {tokenizer.decode(ids)}") # decoded: jangan jadi raja di kolam kecil

    test_text = "aku arep mangan" # 'aku', 'arep', 'mangan' gaada di training -> UNK
    ids = tokenizer.encode(test_text)
    print(f"teks: {test_text} -> ids: {ids}") # teks: aku arep mangan -> ids: [1, 1, 1]
    print(f"decoded: {tokenizer.decode(ids)}") # decoded: <UNK> <UNK> <UNK>
