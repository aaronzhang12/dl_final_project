import json

import numpy as np
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def video_features(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    frames = manifest["frames"]
    images = []
    selected = [frames[0]]
    for phase in ("hold", manifest["mode"]):
        selected.append(next(frame for frame in reversed(frames) if frame["phase"] == phase))
    selected.append(frames[-1])
    for frame in selected:
        with Image.open(folder / frame["path"]) as image:
            small = image.convert("L").resize((16, 16), Image.Resampling.BOX)
            images.append(np.asarray(small, dtype=np.float64).ravel() / 255.0)
    return np.concatenate(images)


def policy_input(video, source_bend, target_bend):
    return np.r_[video, np.log([source_bend, target_bend])]


def make_policy(with_materials, seed):
    video = make_pipeline(PCA(n_components=6, svd_solver="full"), StandardScaler())
    inputs = [("frames", video, slice(0, -2))]
    if with_materials:
        inputs.append(("bend", StandardScaler(), slice(-2, None)))
    network = MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", solver="lbfgs",
                           alpha=0.1, random_state=seed, max_iter=1500)
    return make_pipeline(ColumnTransformer(inputs), network)
