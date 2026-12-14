"""A toy 'Allen' atlas matching the synthetic sections: an ellipse of grey matter with a band of
fiber tracts and a spot, at 25 um. Used to test MS07's atlas path without downloading the real atlas."""
from __future__ import annotations

import json

import numpy as np

STRUCTURES = [
    (997, "root", "root", [997]),
    (8, "grey", "Basic cell groups and regions", [997, 8]),
    (315, "Isocortex", "Isocortex", [997, 8, 315]),
    (549, "TH", "Thalamus", [997, 8, 549]),
    (1009, "fiber tracts", "fiber tracts", [997, 1009]),
    (776, "cc", "corpus callosum", [997, 1009, 776]),
]


def make(path, n_ap: int = 12):
    dv, ml = 70, 80
    yy, xx = np.mgrid[0:dv, 0:ml].astype(float)
    cy, cx, ry, rx = dv / 2, ml / 2, 25.0, 30.0
    r = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    sl = np.zeros((dv, ml), np.uint32)
    sl[r <= 1] = 315
    sl[(r <= 1) & (yy > cy + 0.2 * ry)] = 549
    band = (r <= 1) & (np.abs(yy - cy + 0.15 * ry) < 0.16 * ry) & (np.abs(xx - cx) < 0.75 * rx)
    sl[band] = 776
    ann = np.stack([sl] * n_ap)
    np.savez_compressed(path, annotation=ann, resolution_um=25.0,
                        structures=json.dumps([{"id": i, "acronym": a, "name": n, "structure_id_path": p}
                                               for i, a, n, p in STRUCTURES]))
    return path
