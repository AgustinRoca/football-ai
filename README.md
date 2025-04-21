# Football AI

Just fooling around with football player location data. Following this [tutorial](https://www.youtube.com/watch?v=aBVGKoNZQUwd) but not going through Roboflow API, YOLO CLI and not using Jupyter Notebooks. Looks fun :)

## Insights

- Is not trivial for the field keypoints model to learn for some reason (at least with YOLO). Probably some classic image processing techniques would work better, but it was fun to learn about Pose Estimation task with YOLO.
- The player detection model mess ups when the players are too close to each other.
- There is no way to predict ball location (x,y,z) from a single frame because of variant altitude. Currently the model thinks the ball is always on the ground. It probably needs to use a sequence of frames to predict the correct ball location.