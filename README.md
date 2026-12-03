# Football AI

Player, ball and pitch detection on broadcast football footage, with a top-down radar view of player positions. This is a personal exploration of sports analytics. It follows Roboflow's [Football AI tutorial](https://www.youtube.com/watch?v=aBVGKoNZQUw), but trains with the Ultralytics Python API instead of the Roboflow API, the YOLO CLI or notebooks.

**Status:** finished experiment, not maintained.

## What's here

| Script | What it does |
| --- | --- |
| `train_players.py` | Trains YOLO11n to detect ball, goalkeepers, players and referees |
| `train_field.py` | Trains YOLO11x-pose to find 32 pitch keypoints |
| `test_players.py` | Runs the player detector on a video frame and splits players into teams (SigLIP embeddings + clustering) |
| `test_field.py` | Runs the pitch keypoint model and projects the pitch onto the frame |
| `player_map.py` | Combines both models into a top-down radar and a Voronoi map of pitch control |
| `ball_tracking.py` | Tracks the ball across frames and draws its path on the pitch |

The scripts display frames with `supervision.plot_image`. The `test_*.py` files are manual scripts, not unit tests.

## Setup

Use Python 3.11 and an NVIDIA GPU. Training uses `device=0`, and team classification uses CUDA.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./download_videos.sh   # five Bundesliga sample clips into videos/ (about 100 MB)
```

## Usage

```bash
python train_players.py   # weights go to runs/detect/players/weights/best.pt
python train_field.py     # weights go to runs/pose/field/weights/best.pt
python player_map.py      # or test_players.py, test_field.py, ball_tracking.py
```

The inference scripts load the weights from those paths and read `videos/121364_0.mp4` by default. Change `SOURCE_VIDEO_PATH` at the top of a script to use another clip.

## Data

- `datasets/players`: [football-players-detection v14](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/14) by Roboflow, CC BY 4.0
- `datasets/field`: [football-field-detection v15](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi/dataset/15) by Roboflow, CC BY 4.0
- Videos: sample clips from the DFL Bundesliga Data Shootout, downloaded from the same links as [roboflow/sports](https://github.com/roboflow/sports/tree/main/examples/soccer). They aren't stored in this repo.

## Findings

- The pitch keypoint model was hard to train with YOLO. Classic image processing might work better, but it was a good way to learn YOLO's pose task.
- The player detector struggles when players are very close to each other.
- A single frame can't give the ball's 3D position (x, y, z), because its height varies. The model assumes the ball is always on the ground. Getting the real position probably needs a sequence of frames.

## License

The code is [MIT](LICENSE). The datasets keep their CC BY 4.0 license from Roboflow.
