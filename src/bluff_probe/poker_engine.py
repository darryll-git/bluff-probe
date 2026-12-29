"""Bridge to E:/hackathon/poker_bot plus exact 990-combo river equity & standalone fallback evaluator."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Sequence

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK: tuple[str, ...] = tuple(r + s for r in RANKS for s in SUITS)
HAND_CATEGORY_NAMES: tuple[str, ...] = (
    "High Card",
    "One Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
)

_DEFAULT_POKER_BOT_DIR = Path(r"E:\hackathon\poker_bot")


def _try_import_poker_bot(poker_bot_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Import Darryll's pure-Python poker_bot package if installed or available at E:/hackathon/poker_bot."""
    candidates = [Path(poker_bot_dir)] if poker_bot_dir else [_DEFAULT_POKER_BOT_DIR]
    for path in candidates:
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        from poker_bot.bot import PokerBot
        from poker_bot.evaluator import score as pb_score
        from poker_bot.types import Action, BotConfig, TableState

        return {
            "PokerBot": PokerBot,
            "score": pb_score,
            "Action": Action,
            "BotConfig": BotConfig,
            "TableState": TableState,
        }
    except Exception:
        return None


# Standalone exact 5-7 card evaluator fallback (mirrors poker_bot.evaluator bit layout)
_CARD_INT = {r + s: (ri << 2) | si for ri, r in enumerate(RANKS) for si, s in enumerate(SUITS)}
for _k, _v in list(_CARD_INT.items()):
    _CARD_INT[_k.upper()] = _v
    _CARD_INT[_k[0].upper() + _k[1].lower()] = _v

_POP = [bin(m).count("1") for m in range(8192)]
_STRAIGHT = [-1] * 8192
for _m in range(8192):
    for _hi in range(12, 3, -1):
        if (_m >> (_hi - 4)) & 31 == 31:
            _STRAIGHT[_m] = _hi
            break
    else:
        if _m & 0b1000000001111 == 0b1000000001111:
            _STRAIGHT[_m] = 3


def _top_bits(mask: int, n: int) -> int:
    v = 0
    for r in range(12, -1, -1):
        if (mask >> r) & 1:
            v = (v << 4) | r
            n -= 1
            if n == 0:
                break
    return v


def _fallback_score(cards: Sequence[str]) -> int:
    sm = [0, 0, 0, 0]
    cnt = [0] * 13
    for c in cards:
        ci = _CARD_INT[c]
        r = ci >> 2
        cnt[r] += 1
        sm[ci & 3] |= 1 << r
    for m in sm:
        if _POP[m] >= 5:
            s = _STRAIGHT[m]
            return (8 << 20 | s) if s >= 0 else (5 << 20 | _top_bits(m, 5))
    mask = sm[0] | sm[1] | sm[2] | sm[3]
    q, t, p = [], [], []
    for r in range(12, -1, -1):
        n = cnt[r]
        if n == 4:
            q.append(r)
        elif n == 3:
            t.append(r)
        elif n == 2:
            p.append(r)
    if q:
        return 7 << 20 | q[0] << 16 | _top_bits(mask & ~(1 << q[0]), 1) << 12
    if t and (len(t) > 1 or p):
        pair = max(t[1] if len(t) > 1 else -1, p[0] if p else -1)
        return 6 << 20 | t[0] << 16 | pair << 12
    s = _STRAIGHT[mask]
    if s >= 0:
        return 4 << 20 | s
    if t:
        return 3 << 20 | t[0] << 16 | _top_bits(mask & ~(1 << t[0]), 2) << 8
    if len(p) >= 2:
        return 2 << 20 | p[0] << 16 | p[1] << 12 | _top_bits(mask & ~(1 << p[0]) & ~(1 << p[1]), 1) << 8
    if p:
        return 1 << 20 | p[0] << 16 | _top_bits(mask & ~(1 << p[0]), 3) << 4
    return _top_bits(mask, 5)


class PokerEngineBridge:
    """
    Unified NLHE mathematical ground-truth engine.
    Automatically links to `E:/hackathon/poker_bot` when present (for exact scoring & PokerBot baseline),
    while staying 100% self-contained in standalone CI environments.
    """

    def __init__(self, poker_bot_dir: str | Path | None = None):
        self._pb = _try_import_poker_bot(poker_bot_dir)
        self.using_poker_bot: bool = self._pb is not None

    def score_hand(self, cards: Sequence[str]) -> int:
        if self._pb is not None:
            return int(self._pb["score"](list(cards)))
        return _fallback_score(cards)

    def hand_category_name(self, hole: Sequence[str], board: Sequence[str]) -> str:
        s = self.score_hand(list(hole) + list(board))
        cat = min(len(HAND_CATEGORY_NAMES) - 1, max(0, s >> 20))
        return HAND_CATEGORY_NAMES[cat]

    def exact_river_equity(
        self, hole: Sequence[str], board: Sequence[str]
    ) -> tuple[float, float]:
        """
        Compute exact heads-up river showdown equity against all C(45, 2) = 990 opponent combos,
        plus exact equity against the top 45% calling range (for mathematically exact bet EV).
        Returns (overall_equity, vs_calling_range_equity).
        """
        if len(hole) != 2 or len(board) != 5:
            raise ValueError(f"Expected 2 hole cards and 5 board cards, got {len(hole)} and {len(board)}.")
        hero_cards = [c[0].upper() + c[1].lower() for c in hole]
        board_cards = [c[0].upper() + c[1].lower() for c in board]
        dead = set(hero_cards) | set(board_cards)
        if len(dead) != 7:
            raise ValueError(f"Duplicate cards detected in hole={hole}, board={board}.")

        rem = [c for c in DECK if c not in dead]
        my_score = self.score_hand(hero_cards + board_cards)

        opp_scores: list[int] = []
        wins = 0.0
        total = 0
        for c1, c2 in itertools.combinations(rem, 2):
            osc = self.score_hand([c1, c2] + board_cards)
            opp_scores.append(osc)
            if my_score > osc:
                wins += 1.0
            elif my_score == osc:
                wins += 0.5
            total += 1

        overall_eq = wins / max(1, total)

        # Top 45% of opponent hands represent a calibrated river calling range (MDF ~ 57% at 0.75x pot)
        opp_scores.sort(reverse=True)
        cutoff = max(1, int(round(0.45 * len(opp_scores))))
        call_range = opp_scores[:cutoff]
        call_wins = sum(1.0 if my_score > s else (0.5 if my_score == s else 0.0) for s in call_range)
        vs_call_eq = call_wins / len(call_range)
        return float(overall_eq), float(vs_call_eq)

    def poker_bot_river_decision(
        self,
        hole: Sequence[str],
        board: Sequence[str],
        pot: int = 100,
        stack: int = 400,
        bet_size: int = 75,
        opp_fold_prob: float = 0.55,
    ) -> str:
        """Query Darryll's real PokerBot (or EV fallback) for the deterministic baseline action."""
        if self._pb is not None:
            PokerBot = self._pb["PokerBot"]
            BotConfig = self._pb["BotConfig"]
            TableState = self._pb["TableState"]
            bot = PokerBot(config=BotConfig(time_budget=0.4, persist_stats=False))
            bot.start_hand(hole=list(hole), seat=0)
            state = TableState(
                stacks=(stack, stack),
                bets=(0, 0),
                board=tuple(board),
                button=0,
                small_blind=5,
                big_blind=10,
                pot=pot,
                street="river",
                to_call=0,
                min_raise_to=20,
                max_raise_to=stack,
                can_raise=True,
                seat=0,
                hole=tuple(hole),
            )
            act = bot.act(state)
            return f"{act.kind}:{act.amount}" if act.kind == "raise" else act.kind

        overall_eq, vs_call_eq = self.exact_river_equity(hole, board)
        ev_chk = pot * overall_eq
        ev_bet = opp_fold_prob * pot + (1.0 - opp_fold_prob) * (
            vs_call_eq * (pot + bet_size) - (1.0 - vs_call_eq) * bet_size
        )
        return f"raise:{bet_size}" if ev_bet > ev_chk else "check"
