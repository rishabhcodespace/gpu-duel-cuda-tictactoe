#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

__device__ __constant__ int kLines[8][3] = {
    {0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6},
    {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6},
};

__device__ bool has_won(const char *board, char player) {
  for (int line = 0; line < 8; ++line) {
    const int a = kLines[line][0];
    const int b = kLines[line][1];
    const int c = kLines[line][2];
    if (board[a] == player && board[b] == player && board[c] == player) {
      return true;
    }
  }
  return false;
}

__device__ bool wins_if_played(const char *board, int square, char player) {
  char trial[9];
  for (int i = 0; i < 9; ++i) {
    trial[i] = board[i];
  }
  trial[square] = player;
  return has_won(trial, player);
}

__device__ int score_move(const char *board, int square, char player) {
  const char other = player == 'X' ? 'O' : 'X';
  char after[9];
  for (int i = 0; i < 9; ++i) {
    after[i] = board[i];
  }
  after[square] = player;

  if (has_won(after, player)) {
    return 100000;
  }

  int opponent_wins = 0;
  for (int i = 0; i < 9; ++i) {
    if (after[i] == '.') {
      opponent_wins += wins_if_played(after, i, other) ? 1 : 0;
    }
  }
  int score = -10000 * opponent_wins;

  for (int line = 0; line < 8; ++line) {
    int own_count = 0;
    int other_count = 0;
    int empty_count = 0;
    for (int pos = 0; pos < 3; ++pos) {
      const char value = after[kLines[line][pos]];
      own_count += value == player ? 1 : 0;
      other_count += value == other ? 1 : 0;
      empty_count += value == '.' ? 1 : 0;
    }
    if (own_count > 0 && other_count > 0) {
      continue;
    }
    if (own_count == 2 && empty_count == 1) {
      score += 120;
    } else if (own_count == 1 && empty_count == 2) {
      score += 8;
    }
    if (other_count == 2 && empty_count == 1) {
      score -= 100;
    } else if (other_count == 1 && empty_count == 2) {
      score -= 4;
    }
  }

  if (square == 4) {
    score += 3;
  } else if (square == 0 || square == 2 || square == 6 || square == 8) {
    score += 2;
  } else {
    score += 1;
  }
  return score;
}

__global__ void evaluate_moves(const char *board, char player,
                              unsigned int *best_move) {
  const int square = blockIdx.x * blockDim.x + threadIdx.x;
  if (square >= 9 || board[square] != '.') {
    return;
  }

  const int score = score_move(board, square, player);
  // Keep the score nonnegative for atomicMax and encode a stable tie-break:
  // when scores match, the lower-numbered square wins.
  const unsigned int packed =
      static_cast<unsigned int>((score + 100000) * 16 + (8 - square));
  atomicMax(best_move, packed);
}

static bool valid_board(const char *board) {
  if (std::strlen(board) != 9) {
    return false;
  }
  for (int i = 0; i < 9; ++i) {
    if (board[i] != '.' && board[i] != 'X' && board[i] != 'O') {
      return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "Usage: gpu_player <9-char-board> <X|O> <device-id>\n");
    return 2;
  }
  if (!valid_board(argv[1]) || std::strlen(argv[2]) != 1 ||
      (argv[2][0] != 'X' && argv[2][0] != 'O')) {
    std::fprintf(stderr, "Invalid board or player mark.\n");
    return 2;
  }

  char *end = nullptr;
  const long requested_device = std::strtol(argv[3], &end, 10);
  if (end == argv[3] || *end != '\0' || requested_device < 0 ||
      requested_device > 1024) {
    std::fprintf(stderr, "Device ID must be a nonnegative integer.\n");
    return 2;
  }

  cudaError_t error = cudaSetDevice(static_cast<int>(requested_device));
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(error));
    return 2;
  }

  char *device_board = nullptr;
  unsigned int *device_best = nullptr;
  error = cudaMalloc(reinterpret_cast<void **>(&device_board), 9 * sizeof(char));
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc(board) failed: %s\n", cudaGetErrorString(error));
    return 2;
  }
  error = cudaMalloc(reinterpret_cast<void **>(&device_best), sizeof(unsigned int));
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc(best move) failed: %s\n",
                 cudaGetErrorString(error));
    cudaFree(device_board);
    return 2;
  }

  error = cudaMemcpy(device_board, argv[1], 9 * sizeof(char),
                     cudaMemcpyHostToDevice);
  if (error == cudaSuccess) {
    error = cudaMemset(device_best, 0, sizeof(unsigned int));
  }
  if (error != cudaSuccess) {
    std::fprintf(stderr, "CUDA input setup failed: %s\n",
                 cudaGetErrorString(error));
    cudaFree(device_best);
    cudaFree(device_board);
    return 2;
  }

  evaluate_moves<<<1, 9>>>(device_board, argv[2][0], device_best);
  error = cudaGetLastError();
  if (error == cudaSuccess) {
    error = cudaDeviceSynchronize();
  }
  unsigned int packed = 0;
  if (error == cudaSuccess) {
    error = cudaMemcpy(&packed, device_best, sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
  }
  cudaFree(device_best);
  cudaFree(device_board);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "CUDA move evaluation failed: %s\n",
                 cudaGetErrorString(error));
    return 2;
  }
  if (packed == 0) {
    std::fprintf(stderr, "No legal move was found.\n");
    return 2;
  }

  const int square = 8 - static_cast<int>(packed & 0xFU);
  std::printf("%d\n", square);
  return 0;
}
