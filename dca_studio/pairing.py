"""Shortlist image pairs using existing COLMAP SIFT descriptors."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import sqlite3

import cv2
import numpy as np


def candidate_pairs(images, descriptors):
    """Return names in capture order, independent of SQLite row IDs."""
    pairs = list(combinations(range(len(images)), 2))
    if len(images) <= 7 or any(len(descriptors.get(i, ())) < 2 for i, _ in images):
        return [(images[i][1], images[j][1]) for i, j in pairs]

    def keep(pair):
        i, j = pair
        if min(j - i, len(images) - j + i) <= 3:
            return True
        a, b = descriptors[images[i][0]], descriptors[images[j][0]]
        distances, _ = cv2.batchDistance(a, b, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=2)
        first, second = distances.T
        return np.count_nonzero((first < 0.55 * second) & (first < 90000)) >= 6

    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=6) as pool:
            return [(images[i][1], images[j][1])
                    for (i, j), selected in zip(pairs, pool.map(keep, pairs)) if selected]
    finally:
        cv2.setNumThreads(threads)


def shortlist(db, output):
    connection = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    try:
        images = connection.execute("SELECT image_id, name FROM images ORDER BY name").fetchall()
        descriptors = {}
        for key, cols, blob in connection.execute("SELECT image_id, cols, data FROM descriptors"):
            if blob and cols == 128 and len(blob) % cols == 0:
                descriptors[key] = np.frombuffer(blob, np.uint8).reshape(-1, cols)[-320:].astype('f')
    finally:
        connection.close()
    pairs = candidate_pairs(images, descriptors)
    output.write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="utf8")
    return len(pairs)
