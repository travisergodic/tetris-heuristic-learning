.PHONY: test eval search report replay gif atari atari-video

PYTHON ?= python3
POLICY ?= best
SPLIT ?= dev
SEED ?= 0
TYPE ?= probe
NOTES ?= $(error set NOTES="what this trial checks")

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) -m tetris_hl.evaluate --policy $(POLICY) --split $(SPLIT) --change-type $(TYPE) --notes "$(NOTES)"

search:
	$(PYTHON) -m tetris_hl.search --seed $(SEED)

report:
	$(PYTHON) -m tetris_hl.report

replay:
	$(PYTHON) -m tetris_hl.replay --policy $(POLICY) --seed $(SEED)

gif:
	$(PYTHON) -m tetris_hl.replay --policy $(POLICY) --seed $(SEED) --gif results/$(POLICY)_seed$(SEED).gif

atari:
	$(PYTHON) -m tetris_hl.atari.evaluate --notes "$(NOTES)"

atari-video:
	$(PYTHON) -m tetris_hl.atari.record results/atari_best.mp4 --start 3000
