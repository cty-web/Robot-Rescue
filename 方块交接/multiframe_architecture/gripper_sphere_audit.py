"""Create an isolated experimental sphere model and estimate mesh coverage.

The candidate is intentionally not installed into RoboTwin's planner config.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml


ASSETS = Path(__file__).resolve().parents[2] / 'RoboTwin/assets/embodiments/aloha-agilex'
MESHES = ASSETS / 'urdf/aloha_maniskill_sim/meshes'
BUFFER = 0.004


def distances(points, spheres):
    centers = np.asarray([s['center'] for s in spheres])
    radii = np.asarray([s['radius'] + BUFFER for s in spheres])
    # Bound temporary arrays even if a candidate contains many spheres.
    return np.concatenate([np.min(np.linalg.norm(part[:, None] - centers[None, :], axis=2)
                                  - radii[None, :], axis=1)
                           for part in np.array_split(points, 20)])


def metrics(distance):
    return {'uncovered_percent': float(100 * np.mean(distance > 0)),
            'p95_gap_mm': float(1000 * np.quantile(distance, .95)),
            'max_gap_mm': float(1000 * np.max(distance))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'method': 'independent random collision-mesh surface samples versus sphere unions',
              'assumed_sphere_buffer_m': BUFFER, 'nominal_added_sphere_radius_m': 0.01,
              'warning': 'Surface coverage does not validate collision safety or execution; candidate is not active.',
              'links': {}}
    for side, prefix in [('left', 'fl'), ('right', 'fr')]:
        config = yaml.safe_load((ASSETS / f'collision_aloha_{side}.yml').read_text())
        for link in (6, 7, 8):
            np.random.seed(100 + link)
            mesh = trimesh.load(str(MESHES / f'link{link}.STL'), force='mesh')
            train = mesh.sample(12000)
            heldout = mesh.sample(15000)
            spheres = config['collision_spheres'][f'{prefix}_link{link}']
            before = metrics(distances(heldout, spheres))
            train_distance = distances(train, spheres)
            original_count = len(spheres)
            while float(np.max(train_distance)) > .001 and len(spheres) - original_count < 300:
                center = train[np.argmax(train_distance)]
                spheres.append({'center': [float(v) for v in center], 'radius': 0.01})
                train_distance = np.minimum(train_distance, np.linalg.norm(train - center, axis=1) - .014)
            report['links'][f'{prefix}_link{link}'] = {
                'original_spheres': original_count, 'added_spheres': len(spheres) - original_count,
                'before': before, 'candidate': metrics(distances(heldout, spheres))}
        with (args.output / f'collision_aloha_{side}_candidate.yml').open('x') as out:
            yaml.safe_dump(config, out, sort_keys=False)
    with (args.output / 'surface_coverage.json').open('x') as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
