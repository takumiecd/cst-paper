PYTHON ?= python3
.PHONY: all pdf check

all: pdf check

pdf:
	mkdir -p output/build output/pdf
	cd paper && latexmk -lualatex -halt-on-error -outdir=../output/build main.tex main-ja.tex
	cp output/build/main.pdf output/pdf/cst.pdf
	cp output/build/main-ja.pdf output/pdf/cst-ja.pdf

check:
	CUDA_VISIBLE_DEVICES='' $(PYTHON) proofs/check_theory.py
