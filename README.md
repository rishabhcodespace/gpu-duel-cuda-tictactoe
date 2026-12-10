# GPU Duel: CUDA Tic-Tac-Toe

Two independent player processes compete in ordinary 3 × 3 Tic-Tac-Toe. The controller owns the board, calls the active player's move program, checks the move, renders the updated board, and stops after a win or a draw.

## What runs

- gpu_player.cu is the CUDA move evaluator. Nine CUDA threads score the legal squares in parallel. The score favors a win, blocking an opponent's immediate win, useful open lines, the center, and corners. atomicMax() selects a move, with a stable square-number tie-break.
- play_game.py alternates X and O and displays every board state. In CUDA mode it starts a separate gpu_player process for each turn and passes that player's board and CUDA device ID.
- If the compiled CUDA executable is absent, --backend auto selects a Python CPU fallback so the game can still be played. The program labels this mode clearly; it does not claim that a CPU run used CUDA.

The two players may use one GPU sequentially or different GPUs. Device 0 is the default for both. For two installed GPUs, use --x-device 0 --o-device 1. The small game does not need two cards to run, and separate processes on one card are not simultaneous multi-GPU execution.

## Requirements

- Python 3.10 or newer for the controller and CPU fallback.
- To run the CUDA kernel: an NVIDIA GPU, a compatible NVIDIA driver, and the CUDA Toolkit with nvcc.
- No third-party Python packages are needed.

## Run the CPU version

From this folder:

~~~bash
python play_game.py --backend cpu
~~~

Or let the launcher select CUDA if a compiled executable exists:

~~~bash
python play_game.py
~~~

## Build and run CUDA

Linux/Coursera terminal:

~~~bash
python3 build.py
python3 play_game.py --backend cuda
~~~

The Makefile provides the same workflow:

~~~bash
make run
~~~

Windows PowerShell with the CUDA Toolkit on PATH:

~~~powershell
python .\build.py
python .\play_game.py --backend cuda
~~~

To assign different GPUs:

~~~bash
python3 play_game.py --backend cuda --x-device 0 --o-device 1
~~~

If only one GPU is available, omit those flags; both players use device 0 in alternating processes.

## Example display

~~~text
GPU DUEL: TIC-TAC-TOE
Move evaluator: Python CPU fallback
This run does not use CUDA. Build gpu_player to run the CUDA kernel.

Initial board (empty squares show their move number):
  1 | 2 | 3
  ---+---+---
  4 | 5 | 6
  ---+---+---
  7 | 8 | 9

Turn 1: Player X (CPU agent) chose square 5
  1 | 2 | 3
  ---+---+---
  4 | X | 6
  ---+---+---
  7 | 8 | 9
~~~

Each completed run writes game_log.txt by default. Pass --log path/to/file.txt to choose another location.

## Presentation notes

Explain the board, player alternation, the per-square scoring, the atomicMax selection, and the controller's win/draw check. Show the backend label on screen. If recording on the Coursera single-GPU instance, say that the two independent programs take turns on the same GPU. A two-GPU setup can assign one device to each process with the flags above.

Record and upload your own presentation to a public video host, then paste its URL into Coursera. This project does not contain a fabricated video link.

## Attribution

This project was prepared with AI assistance. Review the source, run the version required by your course, and follow your instructor's disclosure rules.
