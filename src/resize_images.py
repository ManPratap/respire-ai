"""Shrink the X-rays to 224x224 once, so training does not decode 1024x1024
PNGs every epoch. Uses the same resize as the app, so the model sees the same
pixels in training and in use.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from tqdm import tqdm

from dataset_loader import find_images
from transforms import IMAGE_SIZE


def resize_one(job):
    source, target = job
    if os.path.exists(target):
        return
    with Image.open(source) as f:
        small = f.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    # Write then rename, so an interrupted run never leaves half a file behind.
    small.convert("L").save(target + ".tmp", format="PNG")
    os.replace(target + ".tmp", target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="../archive")
    parser.add_argument("--out", default="../archive_224")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = [(path, os.path.join(args.out, name))
            for name, path in find_images(args.images).items()]
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in tqdm(pool.map(resize_one, jobs, chunksize=64), total=len(jobs)):
            pass


if __name__ == "__main__":
    main()
