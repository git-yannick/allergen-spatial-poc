Place your overhead recording at `data/test_meal.mp4` or use `--video` with another path. For image sequences, place same-size PNG/JPEG files in a directory and configure `sequence_fps`; filenames are naturally sorted.

Generate an included synthetic fixture with `python -m scripts.make_demo --images`. It writes `data/demo/meal.mp4` and `data/demo/frames/`. These are synthetic shapes and are not evidence of food-recognition performance. The interactive `--demo` source generates the same frames in memory and requires no external video or model weights.
