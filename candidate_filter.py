BLOCKED = ('<think>', '</think>', '<|im_start|>', '<|im_end|>')


def allowed(prefix, word):
    if not word.strip() or not word.isprintable() or word.startswith('<|'):
        return False
    # Reject only matches that use at least one character of the suggestion.
    tail = prefix[-12:]
    combined = tail + word
    return all(combined.find(tag, max(0, len(tail) - len(tag) + 1)) < 0
               for tag in BLOCKED)
