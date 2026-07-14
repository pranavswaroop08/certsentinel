"""
Character-level tokenizer for domain strings.

Vocab: a-z, 0-9, hyphen, dot = 38 characters
Special tokens:
    [PAD] = 0  → actual padding (empty positions)
    [CLS] = 1  → classification token, prepended to every input
    [UNK] = 2  → unknown ASCII character (rare but possible)
    [UNI] = 3  → any non-ASCII / Unicode character (homoglyph signal)

Total vocab size: 42

Why [UNI] matters:
    раурal.com → [UNI][UNI][UNI][UNI]a l . c o m
    The model explicitly learns that Unicode chars inside a domain = suspicious.
    Without this, Cyrillic homoglyph attacks are invisible to the model.
"""

# --- Special tokens ---
PAD_ID = 0
CLS_ID = 1
UNK_ID = 2
UNI_ID = 3  # any non-ASCII character

# --- Character vocab (starts at index 4) ---
CHARS = list("abcdefghijklmnopqrstuvwxyz0123456789-.")
CHAR_TO_IDX = {ch: i + 4 for i, ch in enumerate(CHARS)}  # 4, 5, 6, ...

VOCAB_SIZE = 4 + len(CHARS)  # 42
MAX_LENGTH = 128


def tokenize(domain: str) -> list[int]:
    """
    Convert a domain string to a list of token IDs.

    Steps:
      1. Lowercase (ASCII chars only — unicode lowercasing handled by [UNI])
      2. Prepend [CLS], append [SEP] ... actually we skip [SEP] here
         and just let padding fill the tail (common in lightweight transformers)
      3. Each character maps to:
            - its vocab ID        if it's in a-z, 0-9, -, .
            - [UNI]               if it's non-ASCII (ord > 127)  ← homoglyph signal
            - [UNK]               if it's ASCII but not in vocab  ← unusual but possible
      4. Truncate or pad to MAX_LENGTH

    Example:
      "paypa1.com"   → [CLS, p, a, y, p, a, 1, ., c, o, m, PAD, PAD, ...]
      "раурal.com"   → [CLS, UNI, UNI, UNI, UNI, a, l, ., c, o, m, PAD, ...]
    """
    tokens = [CLS_ID]

    # NOTE: classify ASCII vs non-ASCII BEFORE lowercasing. str.lower() folds
    # some Unicode chars into ASCII (U+212A KELVIN SIGN -> 'k', U+017F -> 's'),
    # which would erase the [UNI] homoglyph signal for exactly the confusable
    # characters this token exists to catch. ASCII-only .lower() per char is
    # byte-identical to the old behavior for all-ASCII domains, so existing
    # checkpoints see an unchanged input distribution.
    for ch in domain:
        if ord(ch) > 127:
            # Non-ASCII → explicit Unicode homoglyph signal
            tokens.append(UNI_ID)
        else:
            # ASCII → lowercase, look up in vocab, fall back to UNK (not PAD)
            tokens.append(CHAR_TO_IDX.get(ch.lower(), UNK_ID))

    # Truncate if too long (preserve CLS at start)
    if len(tokens) > MAX_LENGTH:
        tokens = tokens[:MAX_LENGTH]

    # Pad to MAX_LENGTH with PAD_ID
    tokens += [PAD_ID] * (MAX_LENGTH - len(tokens))

    return tokens  # always exactly MAX_LENGTH


if __name__ == "__main__":
    tests = [
        "paypal.com",       # clean benign
        "paypa1.com",       # digit substitution
        "раурal.com",       # Cyrillic homoglyphs
        "email.mg3.maildrip.io",  # your real example
    ]
    for domain in tests:
        ids = tokenize(domain)
        print(f"{domain:<30} → {ids[:15]}...")