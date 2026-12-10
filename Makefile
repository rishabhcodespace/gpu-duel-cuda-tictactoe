.PHONY: build run clean

build:
	python3 build.py

run: build
	python3 play_game.py --backend cuda

clean:
	rm -f gpu_player gpu_player.exe game_log.txt
