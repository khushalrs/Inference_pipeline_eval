# Data

Video files are not tracked in git.

## Primary Benchmark Video

- **Source:** 4K dashcam clip (`car_clip.mp4` on Google Drive)
- **Resolution:** 3840x2160
- **Duration:** 2,516 frames @ 30 FPS (~84 seconds)
- **Expected path:** `data/clip.mp4`

## Setup in Colab

Mount Google Drive and copy the video:

```python
from google.colab import drive
drive.mount('/content/drive')

import shutil
shutil.copy('/content/drive/MyDrive/Colab Notebooks/car_clip.mp4', 'data/clip.mp4')
```
