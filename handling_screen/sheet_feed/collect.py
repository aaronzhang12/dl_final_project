from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from sheet import blanks, menu, execute, camera, BANK


def collect_object(args):
    p, identity, actions = args
    group = identity // 4
    clips = []
    for i, protocol in enumerate(("sag", "flick")):
        _, nodes = execute(
            p, [0, 0, 0.65], 45007 + group * 3 + i, probe=protocol, capture=True
        )
        clips.append([camera(frame) for frame in nodes])
    poses = []
    feed = []
    for r in (0, 1):
        seed = 7801 + group * 3 + r
        poses.append([execute(p, a, seed)[0] for a in actions])
        feed.append(execute(p, [0, 0.16, 0.65], seed, feedback=True)[0])
    return clips, poses, feed


def main(split):
    source = split == "source"
    props, ids = blanks(range(36) if source else range(701, 721))
    if source:
        props, ids = props[ids % 4 != 3], ids[ids % 4 != 3]
    act = menu(178 if source else 369)
    with ProcessPoolExecutor(max_workers=4) as pool:
        allrows = list(
            pool.map(collect_object, [(p, i, act) for p, i in zip(props, ids)])
        )
    clips, poses, feedback = zip(*allrows)
    BANK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        BANK / f"{split}.npz",
        clips=clips,
        poses=poses,
        feedback=feedback,
        props=props,
        ids=ids,
        actions=act,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["source", "transfer"])
    main(parser.parse_args().split)
