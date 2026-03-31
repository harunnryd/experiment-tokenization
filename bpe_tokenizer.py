import re
from collections import Counter

class BPETokenizer:

    def __init__(self):
        self._special_tokens = {"<PAD>": 0, "<UNK>": 1}
        self._vocab = self._special_tokens.copy()
        self._inverse_vocab = {v: k for k, v in self._vocab.items()}

        self._merges = []
        self._word_freqs = {}

    def _get_word_tokens(self, word: str):
        return tuple(word) + ("</w>",)

    def _count_pair_frequencies(self):
        pair_freqs = Counter()

        for word_tokens, freq in self._word_freqs.items():
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                pair_freqs[pair] += freq

        return pair_freqs

    def _merge_pair_in_vocab(self, pair, new_token):

        new_word_freqs = {}

        for word_tokens, freq in self._word_freqs.items():

            new_tokens = []
            i = 0

            while i < len(word_tokens):

                if (
                    i < len(word_tokens) - 1
                    and word_tokens[i] == pair[0]
                    and word_tokens[i + 1] == pair[1]
                ):
                    new_tokens.append(new_token)
                    i += 2
                else:
                    new_tokens.append(word_tokens[i])
                    i += 1

            new_word_freqs[tuple(new_tokens)] = freq

        self._word_freqs = new_word_freqs

    def train(self, corpus, vocab_size=100):

        words = []
        for text in corpus:
            words.extend(re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE))

        raw_freqs = Counter(words)

        self._word_freqs = {
            self._get_word_tokens(word): freq
            for word, freq in raw_freqs.items()
        }

        # initialize vocab with characters
        unique_chars = set()
        for word_tokens in self._word_freqs:
            unique_chars.update(word_tokens)

        for char in sorted(unique_chars):
            if char not in self._vocab:
                idx = len(self._vocab)
                self._vocab[char] = idx
                self._inverse_vocab[idx] = char

        initial_vocab_size = len(self._vocab)
        num_merges = vocab_size - initial_vocab_size

        print(f"initial vocab size: {initial_vocab_size}")

        for i in range(num_merges):

            pair_freqs = self._count_pair_frequencies()

            if not pair_freqs:
                break

            best_pair = pair_freqs.most_common(1)[0][0]
            new_token = best_pair[0] + best_pair[1]

            self._merges.append(best_pair)

            idx = len(self._vocab)
            self._vocab[new_token] = idx
            self._inverse_vocab[idx] = new_token

            self._merge_pair_in_vocab(best_pair, new_token)

            print(f"merge {i+1}: {best_pair} -> '{new_token}'")

        print(f"\nvocab size: {len(self._vocab)}")
        print(f"vocab: {self._vocab}")

    def tokenize(self, text):

        words = re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE)

        all_tokens = []

        for word in words:
            tokens = list(word) + ["</w>"]
            for pair in self._merges:
                new_token = pair[0] + pair[1]
                i = 0
                new_tokens = []
                while i < len(tokens):
                    if (
                        i < len(tokens) - 1
                        and tokens[i] == pair[0]
                        and tokens[i + 1] == pair[1]
                    ):
                        new_tokens.append(new_token)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens
            all_tokens.extend(tokens)
        return all_tokens

    def encode(self, text):
        tokens = self.tokenize(text)
        return [
            self._vocab.get(token, self._vocab["<UNK>"])
            for token in tokens
        ]

    def decode(self, ids):
        tokens = [
            self._inverse_vocab.get(i, "<UNK>")
            for i in ids
        ]
        text = "".join(tokens)
        text = text.replace("</w>", " ")
        return " ".join(text.split())


if __name__ == "__main__":

    corpus = [
        "menyapu",
        "memasak",
        "berjalan",
        "berlari",
        "bermain",
        "mencuci",
        "menjemur"
    ]

    tokenizer = BPETokenizer()

    tokenizer.train(corpus, vocab_size=25)

    print("\nTop learned merges:")
    for m in tokenizer._merges[:10]:
        print(m)

    print("\n" + "="*40)
    print("TEST TOKENIZATION")
    print("="*40)

    test_word = "memasak"

    tokens = tokenizer.tokenize(test_word)
    encoded = tokenizer.encode(test_word)

    print(f"tokens : {tokens}")
    print(f"ids    : {encoded}")
    print(f"decoded: '{tokenizer.decode(encoded)}'")

    print("\n" + "="*40)
    print("OOV DEMO")
    print("="*40)

    test_word = "mencari"

    tokens = tokenizer.tokenize(test_word)
    encoded = tokenizer.encode(test_word)

    print(f"tokens : {tokens}")
    print(f"ids    : {encoded}")
    print(f"decoded: '{tokenizer.decode(encoded)}'")
