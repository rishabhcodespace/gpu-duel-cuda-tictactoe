#!/usr/bin/env python3
"""Run two Tic-Tac-Toe agents using a CUDA executable or the Python fallback."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)
EMPTY = "."
ROOT = Path(__file__).resolve().parent


def winner(board: str) -> str | None:
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def score_move(board: str, player: str, move: int) -> int:
    """Score one legal move; this mirrors the scoring in gpu_player.cu."""
    other = "O" if player == "X" else "X"
    next_board = list(board)
    next_board[move] = player
    after = "".join(next_board)

    if winner(after) == player:
        return 100_000

    opponent_wins = 0
    for cell, value in enumerate(after):
        if value == EMPTY:
            trial = list(after)
            trial[cell] = other
            if winner("".join(trial)) == other:
                opponent_wins += 1

    score = -10_000 * opponent_wins
    for line in WIN_LINES:
        values = [after[i] for i in line]
        if "X" in values and "O" in values:
            continue
        empty_count = values.count(EMPTY)
        own_count = values.count(player)
        other_count = values.count(other)
        if own_count == 2 and empty_count == 1:
            score += 120
        elif own_count == 1 and empty_count == 2:
            score += 8
        if other_count == 2 and empty_count == 1:
            score -= 100
        elif other_count == 1 and empty_count == 2:
            score -= 4

    if move == 4:
        score += 3
    elif move in (0, 2, 6, 8):
        score += 2
    else:
        score += 1
    return score


def choose_cpu_move(board: str, player: str) -> int:
    choices = [
        (score_move(board, player, index), -index)
        for index, value in enumerate(board)
        if value == EMPTY
    ]
    if not choices:
        raise ValueError("No legal moves remain.")
    _, negative_index = max(choices)
    return -negative_index


def find_cuda_program() -> Path | None:
    name = "gpu_player.exe" if sys.platform == "win32" else "gpu_player"
    candidate = ROOT / name
    return candidate if candidate.is_file() else None


def choose_cuda_move(board: str, player: str, device: int, program: Path) -> int:
    completed = subprocess.run(
        [str(program), board, player, str(device)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        move = int(completed.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"CUDA player returned unexpected output: {completed.stdout!r}"
        ) from exc
    if not 0 <= move < 9 or board[move] != EMPTY:
        raise RuntimeError(f"CUDA player returned illegal square {move + 1}.")
    return move


def draw_board(board: str) -> str:
    rows = []
    for row in range(3):
        cells = []
        for col in range(3):
            index = row * 3 + col
            cells.append(board[index] if board[index] != EMPTY else str(index + 1))
        rows.append("  " + " | ".join(cells))
    return "\n  ---+---+---\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a complete X-versus-O Tic-Tac-Toe game."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto uses CUDA when gpu_player is built; otherwise it uses Python.",
    )
    parser.add_argument("--x-device", type=int, default=0, help="CUDA device for X.")
    parser.add_argument("--o-device", type=int, default=0, help="CUDA device for O.")
    parser.add_argument(
        "--log",
        default="game_log.txt",
        help="Path for the move log (default: game_log.txt).",
    )
    args = parser.parse_args()
    if args.x_device < 0 or args.o_device < 0:
        parser.error("CUDA device IDs must be zero or greater.")
    return args


def main() -> int:
    args = parse_args()
    program = find_cuda_program()
    if args.backend == "cuda" and program is None:
        print(
            "CUDA player not found. Build it with python build.py first.",
            file=sys.stderr,
        )
        return 2

    use_cuda = args.backend == "cuda" or (
        args.backend == "auto" and program is not None
    )
    if use_cuda:
        backend_name = "CUDA executable"
        labels = {
            "X": f"CUDA GPU {args.x_device}",
            "O": f"CUDA GPU {args.o_device}",
        }
    else:
        backend_name = "Python CPU fallback"
        labels = {"X": "CPU agent", "O": "CPU agent"}

    print("GPU DUEL: TIC-TAC-TOE")
    print(f"Move evaluator: {backend_name}")
    if use_cuda and args.x_device == args.o_device:
        print(
            f"X and O are separate processes sharing GPU {args.x_device}; "
            "the controller runs them one at a time."
        )
    elif use_cuda:
        print(
            f"X uses GPU {args.x_device}; O uses GPU {args.o_device}; "
            "the controller alternates turns."
        )
    else:
        print("This run does not use CUDA. Build gpu_player to run the CUDA kernel.")

    board = EMPTY * 9
    history = ["GPU DUEL: TIC-TAC-TOE", f"Move evaluator: {backend_name}"]
    print("\nInitial board (empty squares show their move number):")
    print(draw_board(board))

    for turn in range(9):
        player = "X" if turn % 2 == 0 else "O"
        try:
            if use_cuda:
                assert program is not None
                device = args.x_device if player == "X" else args.o_device
                move = choose_cuda_move(board, player, device, program)
            else:
                move = choose_cpu_move(board, player)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            detail = getattr(exc, "stderr", None)
            print(f"\n{player} CUDA move failed: {detail or exc}", file=sys.stderr)
            return 2

        board = board[:move] + player + board[move + 1 :]
        message = f"Turn {turn + 1}: Player {player} ({labels[player]}) chose square {move + 1}"
        history.append(message)
        print(f"\n{message}")
        print(draw_board(board))

        result = winner(board)
        if result is not None:
            ending = f"Player {result} wins!"
            print(f"\n{ending}")
            history.append(ending)
            break
    else:
        ending = "Draw: all nine squares are filled."
        print(f"\n{ending}")
        history.append(ending)

    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = Path.cwd() / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(history) + "\n", encoding="utf-8")
    print(f"Move log saved to: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
