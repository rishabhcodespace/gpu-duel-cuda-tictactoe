# Presentation outline

Use this as a checklist while preparing your own recording. Describe what you actually ran and show the backend printed in the terminal.

1. **Project and rules:** Introduce the 3 × 3 board, X/O turns, and row/column/diagonal win condition.
2. **Architecture:** Explain that Python holds the board and starts the active player's executable. X and O are separate processes and receive the current board plus a device ID.
3. **CUDA decision:** Walk through the nine-thread kernel. Each thread scores one legal square; winning and blocking moves are prioritized, and atomicMax() returns the highest-scoring candidate with a deterministic tie-break.
4. **Run:** Build with python3 build.py, launch with python3 play_game.py --backend cuda, and point out each move, the changing board, and the final result.
5. **Hardware statement:** State whether the run used one GPU sequentially or separate devices. If showing the Python fallback, call it the CPU fallback rather than a CUDA run.
