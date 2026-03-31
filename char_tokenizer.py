class CharTokenizer:
    def __init__(self):
        self._special_tokens = {"<PAD>": 0, "<UNK>": 1}
        self._vocab: dict[str, int] = self._special_tokens.copy()
        self._inverse_vocab: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _get_unique_chars(self, corpus: str) -> list[int]:
        unique_chars = set()
        for text in corpus:
            unique_chars.update(list(text))
        return sorted(list(unique_chars))

    def train(self, corpus: list[str]) -> None:
        for char in self._get_unique_chars(corpus):
            if char not in self._vocab:
                idx = len(self._vocab)
                self._vocab[char] = idx
                self._inverse_vocab[idx] = char
        print(f"vocab: {self._vocab}")
        print(f"vocab size: {len(self._vocab)}")

    def encode(self, text: str) -> list[int]:
        return [self._vocab.get(char, self._vocab["<UNK>"]) for char in list(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join([self._inverse_vocab.get(idx, "<UNK>") for idx in ids])

def main() -> None:
    texts = ["hello world"]
    tokenizer = CharTokenizer()
    tokenizer.train(texts)

    test_text = "hello"
    ids = tokenizer.encode(test_text)
    print(f"teks: {test_text} -> ids: {ids}") # teks: hello -> ids: [5, 4, 6, 6, 7]
    print(f"decoded: {tokenizer.decode(ids)}") # decoded: hello

    test_text = "hello jump boat"
    ids = tokenizer.encode(test_text)
    print(f"teks: {test_text} -> ids: {ids}") # teks: hello jump boat -> ids: [5, 4, 6, 6, 7, 2, 1, 1, 1, 1, 2, 1, 7, 1, 1]
    print(f"decoded: {tokenizer.decode(ids)}") # decoded: hello <UNK><UNK><UNK><UNK> <UNK>o<UNK><UNK>

if __name__ == "__main__":
    main()
