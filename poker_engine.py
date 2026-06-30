"""Standalone deterministic poker evaluation module.

No Gradio, no agent.py. Pure Python + treys.
Install: pip install treys
"""
import re
from treys import Card, Evaluator

# ---------------------------------------------------------------------------
# STEP 1 — Card normalization: parse_cards(text)
# ---------------------------------------------------------------------------

_RANK_NORM = {
    'ace': 'A', 'king': 'K', 'queen': 'Q', 'jack': 'J', 'ten': 'T',
    'nine': '9', 'eight': '8', 'seven': '7', 'six': '6', 'five': '5',
    'four': '4', 'three': '3', 'two': '2',
    'a': 'A', 'k': 'K', 'q': 'Q', 'j': 'J', 't': 'T',
    '10': 'T',
    '9': '9', '8': '8', '7': '7', '6': '6', '5': '5',
    '4': '4', '3': '3', '2': '2',
}
_SUIT_NORM = {
    'spade': 's', 'spades': 's',
    'heart': 'h', 'hearts': 'h',
    'club':  'c', 'clubs':  'c',
    'diamond': 'd', 'diamonds': 'd',
    's': 's', 'h': 'h', 'c': 'c', 'd': 'd',
}

# Long form: "ace spade", "king of hearts", "T clubs", "9 of diamonds"
# Rank can be a word OR a single char (A K Q J T) OR a digit (2-9) OR "10".
_LONG_RE = re.compile(
    r'\b(ace|king|queen|jack|ten|nine|eight|seven|six|five|four|three|two'
    r'|10|[akqjt2-9])\b'
    r'(?:\s+of)?\s+'
    r'\b(spades?|hearts?|clubs?|diamonds?)\b',
    re.IGNORECASE,
)

# Short form: "As", "Tc", "9c", "Kh" — rank char immediately followed by suit char.
_SHORT_RE = re.compile(
    r'\b(10|[akqjt2-9])([shcd])\b',
    re.IGNORECASE,
)


def parse_cards(text):
    """Scan *text* for card mentions; return them as treys-format strings.

    Handles both long form ('ace spade', 'king of hearts', 'T clubs')
    and short form ('As', 'Tc', '9c').  Long-form matches take priority
    to prevent double-counting.
    """
    cards = []
    long_spans = []

    for m in _LONG_RE.finditer(text):
        rank = _RANK_NORM.get(m.group(1).lower())
        suit = _SUIT_NORM.get(m.group(2).lower())
        if rank and suit:
            cards.append((m.start(), rank + suit))
            long_spans.append(m.span())

    for m in _SHORT_RE.finditer(text):
        # Skip if this position is already covered by a long-form match.
        if any(s <= m.start() < e for s, e in long_spans):
            continue
        rank = _RANK_NORM.get(m.group(1).lower())
        suit = _SUIT_NORM.get(m.group(2).lower())
        if rank and suit:
            cards.append((m.start(), rank + suit))

    cards.sort(key=lambda x: x[0])
    return [c for _, c in cards]


# ---------------------------------------------------------------------------
# STEP 2 — State manager: HandState
# ---------------------------------------------------------------------------

class HandState:
    def __init__(self):
        self.hole_cards  = []   # list of 2 treys-format card strings
        self.board_cards = []   # list of 0–5 treys-format card strings

    def reset(self):
        self.hole_cards  = []
        self.board_cards = []

    def all_cards(self):
        return self.hole_cards + self.board_cards

    def check_duplicates(self):
        """Return (True, card) if any card appears twice; (False, None) otherwise."""
        seen = {}
        for card in self.all_cards():
            if card in seen:
                return (True, card)
            seen[card] = True
        return (False, None)

    def street(self):
        n = len(self.board_cards)
        return {0: 'preflop', 3: 'flop', 4: 'turn', 5: 'river'}.get(n, f'unknown ({n} board cards)')


# ---------------------------------------------------------------------------
# STEP 3 — Hand evaluator: evaluate_hand(state)
# ---------------------------------------------------------------------------

_EVALUATOR = Evaluator()

# treys rank_int → plural name (index 0 = rank_int 0 = '2')
_RANK_PLURAL = [
    'Twos', 'Threes', 'Fours', 'Fives', 'Sixes', 'Sevens', 'Eights',
    'Nines', 'Tens', 'Jacks', 'Queens', 'Kings', 'Aces',
]
# treys rank_int → singular name for straight-flush high card
_RANK_SINGULAR = {
    4: 'Six', 5: 'Seven', 6: 'Eight', 7: 'Nine', 8: 'Ten',
    9: 'Jack', 10: 'Queen', 11: 'King', 12: 'Ace',
}


def _describe_hand(all_card_ints, class_str):
    """Return a detailed human-readable hand description.

    Handles Straight Flush, Two Pair, and Pair specialisations;
    everything else returns the treys class string unchanged.
    """
    rank_counts = {}
    for c in all_card_ints:
        r = Card.get_rank_int(c)
        rank_counts[r] = rank_counts.get(r, 0) + 1

    if class_str == 'Straight Flush':
        # Group cards by suit, then find best straight in that suit.
        by_suit = {}
        for c in all_card_ints:
            s = Card.get_suit_int(c)
            by_suit.setdefault(s, set()).add(Card.get_rank_int(c))

        best_high = -1
        for suit_ranks in by_suit.values():
            for high in sorted(suit_ranks, reverse=True):
                if all((high - i) in suit_ranks for i in range(5)):
                    if high > best_high:
                        best_high = high
                    break  # highest SF in this suit found
        high_name = _RANK_SINGULAR.get(best_high, str(best_high + 2))
        return f'{high_name}-High Straight Flush'

    if class_str == 'Two Pair':
        pairs = sorted([r for r, cnt in rank_counts.items() if cnt >= 2], reverse=True)[:2]
        if len(pairs) >= 2:
            return f'Two Pair, {_RANK_PLURAL[pairs[0]]} and {_RANK_PLURAL[pairs[1]]}'
        return 'Two Pair'

    if class_str == 'Pair':
        pairs = [r for r, cnt in rank_counts.items() if cnt >= 2]
        if pairs:
            return f'One Pair of {_RANK_PLURAL[max(pairs)]}'
        return 'One Pair'

    return class_str


def _check_counterfeit(hole_cards, board_cards):
    """Detect whether the lower hole-card pair has been counterfeited.

    Condition: both hole card ranks appear on the board (forming two pair),
    AND the board contains a pair of a rank strictly higher than both hole cards.
    Returns (is_counterfeited: bool, counterfeited_rank_name: str | None).
    """
    hole_ints  = [Card.new(c) for c in hole_cards]
    board_ints = [Card.new(c) for c in board_cards]
    hole_ranks  = [Card.get_rank_int(c) for c in hole_ints]
    board_ranks = [Card.get_rank_int(c) for c in board_ints]

    # Needs two different hole-card ranks, both pairing the board.
    if hole_ranks[0] == hole_ranks[1]:
        return False, None
    if hole_ranks[0] not in board_ranks or hole_ranks[1] not in board_ranks:
        return False, None

    board_rank_counts = {}
    for r in board_ranks:
        board_rank_counts[r] = board_rank_counts.get(r, 0) + 1

    board_pairs = [r for r, cnt in board_rank_counts.items() if cnt >= 2]
    max_hole    = max(hole_ranks)

    if any(bp > max_hole for bp in board_pairs):
        return True, _RANK_PLURAL[min(hole_ranks)]
    return False, None


def evaluate_hand(state):
    """Evaluate the best 5-card hand for *state* using treys.

    Returns a dict with keys:
      hand_name        – treys class string ('Two Pair', 'Pair', …)
      hand_rank_class  – detailed description ('Two Pair, Kings and Jacks (Tens counterfeited)')
      is_nuts          – None (not yet implemented)
      is_counterfeited – bool
      error            – None or error message string
    """
    if len(state.board_cards) < 3:
        return dict(hand_name=None, hand_rank_class=None,
                    is_nuts=None, is_counterfeited=False,
                    error='Need at least a flop to evaluate')

    has_dup, dup_card = state.check_duplicates()
    if has_dup:
        return dict(hand_name=None, hand_rank_class=None,
                    is_nuts=None, is_counterfeited=False,
                    error=f'Duplicate card detected: {dup_card}')

    try:
        hole_ints  = [Card.new(c) for c in state.hole_cards]
        board_ints = [Card.new(c) for c in state.board_cards]

        score      = _EVALUATOR.evaluate(board_ints, hole_ints)
        rank_class = _EVALUATOR.get_rank_class(score)
        class_str  = _EVALUATOR.class_to_string(rank_class)

        all_ints        = hole_ints + board_ints
        hand_rank_class = _describe_hand(all_ints, class_str)

        is_cf, cf_name = _check_counterfeit(state.hole_cards, state.board_cards)
        if is_cf and cf_name:
            hand_rank_class += f' ({cf_name} counterfeited)'

        return dict(hand_name=class_str, hand_rank_class=hand_rank_class,
                    is_nuts=None, is_counterfeited=is_cf, error=None)

    except Exception as exc:
        return dict(hand_name=None, hand_rank_class=None,
                    is_nuts=None, is_counterfeited=False, error=str(exc))


# ---------------------------------------------------------------------------
# STEP 4 — Self-tests
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    passed = 0

    # --- parse_cards smoke tests -------------------------------------------
    assert parse_cards('ace spade and 3 hearts') == ['As', '3h'], \
        f"parse fail: {parse_cards('ace spade and 3 hearts')}"
    assert parse_cards('flop comes T clubs, J clubs, Q clubs') == ['Tc', 'Jc', 'Qc'], \
        f"parse fail: {parse_cards('flop comes T clubs, J clubs, Q clubs')}"
    assert parse_cards('king heart jack spade 3 diamond') == ['Kh', 'Js', '3d'], \
        f"parse fail: {parse_cards('king heart jack spade 3 diamond')}"

    s = HandState()

    # Test A — King-High Straight Flush ----------------------------------------
    s.hole_cards  = ['9c', '8c']
    s.board_cards = ['Tc', 'Jc', 'Qc', 'Kc']
    r = evaluate_hand(s)
    print(f'Test A: {r["hand_rank_class"]}')
    assert 'King' in r['hand_rank_class'] and 'Straight Flush' in r['hand_rank_class'], \
        f'FAIL A: {r}'
    passed += 1

    # Test B — One Pair (no set, no 7 on board) --------------------------------
    s.hole_cards  = ['7d', '7c']
    s.board_cards = ['6h', 'Js', '2h']
    r = evaluate_hand(s)
    print(f'Test B: {r["hand_rank_class"]}')
    assert 'Pair' in r['hand_rank_class'], f'FAIL B: {r}'
    assert 'set' not in r['hand_rank_class'].lower(), f'FAIL B set hallucinated: {r}'
    passed += 1

    # Test C — Two Pair, Jacks and Tens ----------------------------------------
    s.hole_cards  = ['Jc', 'Th']
    s.board_cards = ['Jd', 'Ts', '4s']
    r = evaluate_hand(s)
    print(f'Test C: {r["hand_rank_class"]}')
    assert 'Jacks' in r['hand_rank_class'] and 'Tens' in r['hand_rank_class'], \
        f'FAIL C: {r}'
    passed += 1

    # Test D — Counterfeited Two Pair ------------------------------------------
    s.hole_cards  = ['Jc', 'Th']
    s.board_cards = ['Jd', 'Ts', '4s', 'Kc', 'Kh']
    r = evaluate_hand(s)
    print(f'Test D: {r["hand_rank_class"]}  counterfeited={r["is_counterfeited"]}')
    assert r['is_counterfeited'], f'FAIL D counterfeit not detected: {r}'
    assert 'Kings' in r['hand_rank_class'], f'FAIL D missing Kings: {r}'
    assert 'Jacks' in r['hand_rank_class'], f'FAIL D missing Jacks: {r}'
    assert 'Tens'  in r['hand_rank_class'], f'FAIL D missing Tens annotation: {r}'
    passed += 1

    # Test E — Duplicate card detection ----------------------------------------
    s.hole_cards  = ['As', 'Kc']
    s.board_cards = ['As', '7h', '2d']
    has_dup, dup_card = s.check_duplicates()
    print(f'Test E: has_dup={has_dup}  dup_card={dup_card}')
    assert has_dup and dup_card == 'As', \
        f'FAIL E: has_dup={has_dup}, dup_card={dup_card}'
    passed += 1

    print(f'\nAll {passed}/5 tests passed.')
