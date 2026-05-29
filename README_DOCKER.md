# Docker README


## Project entry points

From the `two_hand_note_wheel` folder, these are the main scripts:

- `python main_ml.py` → final real-time landmark-based webcam demo
- `python collect_data.py` → data collection and labeling tool
- `python main.py` → keyboard MVP
- `python scripts/train_model.py` → CNN training pipeline

## Build the Docker image

Run this from the `two_hand_note_wheel` folder:

```bash
docker build -t two-hand-note-wheel .
```

## Run locally without Docker

If someone prefers to run the project directly in Python instead of Docker:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python main_ml.py
```

## Run the live webcam demo in Docker 

```bash
xhost +local:docker

docker run --rm -it \
  --device /dev/video0 \
  --device /dev/snd \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$(pwd)":/app \
  two-hand-note-wheel
```

## Run with Docker Compose

### Live demo

```bash
xhost +local:docker
docker compose --profile demo up --build
```

### Data collection

```bash
docker compose --profile collect up --build
```

### Training

```bash
docker compose --profile train up --build
```

