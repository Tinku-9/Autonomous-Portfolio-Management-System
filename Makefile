.PHONY: run test serve docker-build docker-run

run:
	python -m src.main --accounts 50 --days 504 --seed 42

test:
	pytest -v

serve:
	python -m src.main --serve --host 0.0.0.0 --port 7860

docker-build:
	docker build -t yubi-p5-portfolio .

docker-run: docker-build
	docker run --rm yubi-p5-portfolio
