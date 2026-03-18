"""Vocabulary manager for constrained decoding.

Loads the model's vocabulary and provides efficient lookup methods
for determining which tokens are valid at each generation step.
"""

import json
from pathlib import Path


# Byte-to-unicode mapping used by GPT-2 / Qwen style tokenizers.
# Whitespace and control characters are replaced with printable
# Unicode characters so they can be stored cleanly in JSON.
# We need to reverse this to get the real text each token produces.
BYTE_TO_UNICODE_OVERRIDES: dict[str, str] = {
    "\u0120": " ",    # Ġ → space
    "\u010a": "\n",   # Ċ → newline
    "\u010d": "\r",   # č → carriage return
    "\u0109": "\t",   # ĉ → tab
}


def _decode_vocab_text(raw_text: str) -> str:
    """Decode a vocabulary entry's raw text to its actual output text.

    Replaces the special Unicode characters that the tokenizer uses
    to represent whitespace and control characters.

    Args:
        raw_text: The token text as stored in vocab.json.

    Returns:
        The actual text this token produces when decoded.
    """
    result = raw_text
    for encoded_char, real_char in BYTE_TO_UNICODE_OVERRIDES.items():
        result = result.replace(encoded_char, real_char)
    return result


class VocabManager:
    """Manages the model's vocabulary for constrained decoding.

    Loads the vocabulary file once at startup and provides fast
    lookup methods used during token-by-token generation.

    Attributes:
        id_to_text: Maps each token ID to the text it produces.
        text_to_id: Maps exact text to its token ID.
        vocab_size: Total number of tokens in the vocabulary.
    """

    def __init__(self, vocab_path: str) -> None:
        """Load and index the vocabulary.

        Args:
            vocab_path: Path to the vocab.json file from the SDK.
        """
        with open(vocab_path, encoding="utf-8") as f:
            raw_vocab: dict[str, int] = json.load(f)

        self.vocab_size: int = len(raw_vocab)

        # Build bidirectional mappings with decoded text
        self.id_to_text: dict[int, str] = {}
        self.text_to_id: dict[str, int] = {}

        for raw_text, token_id in raw_vocab.items():
            decoded = _decode_vocab_text(raw_text)
            self.id_to_text[token_id] = decoded
            # If multiple raw texts decode to the same string,
            # keep the first one (rare edge case)
            if decoded not in self.text_to_id:
                self.text_to_id[decoded] = token_id

        # Pre-compute commonly needed token sets for speed.
        # These are called at every generation step, so caching
        # them avoids scanning 151k tokens each time.
        self._digit_tokens: set[int] = set()
        self._number_tokens: set[int] = set()

        for tid, text in self.id_to_text.items():
            if text and all(c in "0123456789" for c in text):
                self._digit_tokens.add(tid)
            if text and all(c in "0123456789.-" for c in text):
                self._number_tokens.add(tid)

    def get_token_id(self, text: str) -> int | None:
        """Get the token ID for an exact text match.

        Used for forced tokens where you know the exact text.

        Args:
            text: The exact text to look up.

        Returns:
            The token ID, or None if no exact match exists.
        """
        return self.text_to_id.get(text)

    def get_token_text(self, token_id: int) -> str:
        """Get the text for a token ID.

        Args:
            token_id: The token ID to look up.

        Returns:
            The decoded text, or empty string if not found.
        """
        return self.id_to_text.get(token_id, "")

    def get_prefix_matching_tokens(
        self,
        generated_so_far: str,
        valid_targets: list[str],
    ) -> set[int]:
        """Find all tokens that continue toward at least one valid target.

        This is the core method for constrained decoding. Given what
        has been generated so far and a list of valid complete strings,
        returns all token IDs whose text, when appended to generated_so_far,
        produces a string that is still a prefix of at least one target.

        Also includes tokens that would exactly complete a target.

        Example:
            generated_so_far = "fn"
            valid_targets = ["fn_add_numbers", "fn_greet", "fn_reverse_string"]
            → returns tokens for "_add", "_g", "_reverse", "_get", "_sub"
              (and any other token that is a prefix of the remaining part)

        Args:
            generated_so_far: The text generated so far for this segment.
            valid_targets: List of complete strings that are valid endings.

        Returns:
            Set of token IDs that are valid next tokens.
        """
        valid_ids: set[int] = set()

        for tid, text in self.id_to_text.items():
            if not text:
                continue
            # What the output would look like if we picked this token
            candidate = generated_so_far + text

            for target in valid_targets:
                # Case 1: candidate is a prefix of a target
                # (we're still building toward it)
                if target.startswith(candidate):
                    valid_ids.add(tid)
                    break
                # Case 2: candidate exactly matches a target
                # (we've completed it — same as case 1 but explicit)
                # Case 3: candidate overshoots but starts correctly
                # e.g., token "umbers}" when we only need "umbers"
                # → skip this, it would break the structure
                if candidate == target:
                    valid_ids.add(tid)
                    break

        return valid_ids

    def get_number_tokens(self) -> set[int]:
        """Get all token IDs that are valid inside a number.

        Returns tokens containing only digits, decimal point,
        and minus sign.

        Returns:
            Set of valid token IDs for number generation.
        """
        return self._number_tokens.copy()

    def get_digit_tokens(self) -> set[int]:
        """Get all token IDs that contain only digit characters.

        Returns:
            Set of token IDs containing only 0-9.
        """
        return self._digit_tokens.copy()

    def get_all_token_ids(self) -> set[int]:
        """Get the complete set of token IDs.

        Returns:
            Set of all valid token IDs in the vocabulary.
        """
        return set(self.id_to_text.keys())
