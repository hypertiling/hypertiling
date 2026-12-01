import gc

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt

from hypertiling import HyperbolicTiling
from hypertiling.graphics.animation import AnimatorList, AnimatorPath
from hypertiling.graphics.plot import convert_polygons_to_patches

# the animations are built but never shown or saved; each test collects them while the filter applies
pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")


def test_animator_path_frames_is_a_python_int():
    # matplotlib >= 3.7 uses frames as the maxlen of a deque, which rejects numpy integers
    T = HyperbolicTiling(4, 5, 3)
    fig, ax = plt.subplots()
    ani = AnimatorPath(np.random.rand(len(T)), fig, ax, T, [0, 1, 2], path_frames=4)
    assert type(ani.frames) is int
    assert ani.frames == len(ani.s_coords)
    ani.anim._func(1)  # one frame draws without error
    plt.close(fig)
    gc.collect()


def test_animator_list_caps_frames_at_the_data():
    T = HyperbolicTiling(3, 7, 3)
    data = np.random.rand(5, len(T))
    fig, ax = plt.subplots()
    pgons = convert_polygons_to_patches(T, data[0])
    ax.add_collection(pgons)
    animargs = {"frames": 10}
    AnimatorList(data, fig, pgons, animargs)
    assert animargs["frames"] == 5
    plt.close(fig)
    gc.collect()
