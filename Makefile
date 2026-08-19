.PHONY: install smoke preprocess train synth app api test clean

install:
	pip install -r requirements.txt

# offline CPU smoke: text -> tokens -> tiny Tacotron2 -> mel, no downloads/GPU
smoke:
	python scripts/smoke.py

preprocess:
	python -m src.preprocess --config configs/default.yaml

train:
	python -m src.train --config configs/default.yaml

synth:
	python -m src.synthesize --config configs/default.yaml --text "Hello world."

app:
	python gradio_app.py

api:
	uvicorn src.api.main:app --reload --port 8000

test:
	pytest -q

clean:
	rm -rf __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
