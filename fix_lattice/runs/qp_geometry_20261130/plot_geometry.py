#!/usr/bin/env python3
"""Visualize exact reconstructed frozen bond states, not schematic samples."""
from pathlib import Path
import json
import os

BASE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(BASE / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np

STEMS = ('full', 'p038', 'p050', 'p070')
PALETTE = ('#286B95', '#BD7730', '#4B8663')
OTHER, ISOLATED = '#A4A9AD', '#BEC3C6'


def load(stem):
    with (BASE / 'snapshots' / (stem + '.qp')).open() as f:
        n, e = map(int, f.readline().split())
        xy = np.array([list(map(float, f.readline().split())) for _ in range(n)])
        edges = np.array([list(map(int, f.readline().split())) for _ in range(e)], dtype=int)
    labels = np.loadtxt(BASE / 'snapshots' / (stem + '_components.txt'), dtype=int)
    assert np.array_equal(labels[:, 0], np.arange(n))
    rank = labels[:, 1]
    assert np.all(rank[edges[:, 0]] == rank[edges[:, 1]])
    degree = np.bincount(edges.ravel(), minlength=n)
    return {'xy': xy, 'edges': edges, 'rank': rank, 'degree': degree}


def style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.labelsize': 13,
        'axes.labelweight': 'bold', 'axes.titlesize': 11, 'xtick.labelsize': 11,
        'ytick.labelsize': 11, 'legend.fontsize': 8, 'legend.frameon': False,
        'axes.linewidth': 1.8, 'axes.grid': False, 'xtick.direction': 'out',
        'ytick.direction': 'out', 'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
        'xtick.major.width': 1, 'ytick.major.width': 1, 'figure.facecolor': 'white',
    })


def edge_colors(graph):
    ranks = graph['rank'][graph['edges'][:, 0]]
    return [PALETTE[int(r)] if r < 3 else OTHER for r in ranks]


def make_figure(graphs, stats, zoom=False):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 10.7))
    full_edges = {tuple(sorted(map(int, edge))) for edge in graphs['full']['edges']}
    limit = 8 if zoom else 38.5
    for i, (stem, ax) in enumerate(zip(STEMS, axes.ravel())):
        g, st = graphs[stem], stats[stem]
        xy, edges = g['xy'], g['edges']
        if zoom and stem != 'full':
            opened = {tuple(sorted(map(int, edge))) for edge in edges}
            closed = np.array(sorted(full_edges - opened), dtype=int)
            ax.add_collection(LineCollection(xy[closed], colors='#D8DCDF',
                                             linewidths=0.65, linestyles='dotted', zorder=0))
        color = '#454B50' if stem == 'full' else edge_colors(g)
        ax.add_collection(LineCollection(xy[edges], colors=color,
                                         linewidths=1.35 if zoom else 0.55, zorder=2))
        visible = (np.abs(xy[:, 0]) <= limit) & (np.abs(xy[:, 1]) <= limit)
        nonisolated = visible & (g['degree'] > 0)
        if zoom:
            node_colors = ['#454B50' if stem == 'full' else PALETTE[int(r)] if r < 3 else OTHER
                           for r in g['rank'][nonisolated]]
            ax.scatter(xy[nonisolated, 0], xy[nonisolated, 1], s=5, c=node_colors, linewidths=0, zorder=3)
        isolated = visible & (g['degree'] == 0)
        ax.scatter(xy[isolated, 0], xy[isolated, 1], s=9 if zoom else 1.9,
                   color=ISOLATED, linewidths=0, zorder=1)
        if not zoom:
            ax.add_patch(Rectangle((-8, -8), 16, 16, fill=False, edgecolor='#333333',
                                   linewidth=0.85, linestyle='--', zorder=4))
        p = st['p']
        title = f'({chr(97+i)}) Undiluted geometry' if stem == 'full' else f'({chr(97+i)}) $p={p:g}$: frozen bonds'
        if zoom:
            detail = 'Same central crop: $-8 \\leq x,y \\leq 8$'
        else:
            largest = st['largest_component']
            detail = f"Open edges: {st['open_edges']}; largest cluster: {largest}/{st['sites']} ({100*largest/st['sites']:.1f}%)"
        ax.set_title(title + '\n' + detail, loc='left', fontsize=10, pad=10)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.set_xticks([-8, -4, 0, 4, 8] if zoom else [-30, 0, 30])
        ax.set_yticks([-8, -4, 0, 4, 8] if zoom else [-30, 0, 30])
        ax.set_xlabel(r'$x$ (unit edge length)')
        ax.set_ylabel(r'$y$ (unit edge length)')
    handles = [Line2D([], [], color=c, lw=1.8, label=l) for c, l in
               zip(PALETTE + (OTHER,), ('Largest cluster', 'Second largest', 'Third largest', 'Other clusters'))]
    handles.append(Line2D([], [], linestyle='', marker='o', markersize=3, color=ISOLATED, label='Isolated sites'))
    if zoom:
        handles.append(Line2D([], [], color='#BFC5C9', lw=0.8, linestyle=':', label='Removed bonds'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.053),
               ncol=3 if zoom else 5, handlelength=1.5, columnspacing=1.4)
    title = 'Central detail of the same quasiperiodic graph' if zoom else 'Actual circular quasiperiodic graph and frozen bond realizations'
    fig.suptitle(title, y=0.987, fontsize=13)
    foot = ('Colors rank connected components within each diluted panel; they do not track the same cluster across p.\n'
            'Exact static-run reconstruction: seed_seq{7} / mt19937. No periodic wrapping; no added boundary bonds.')
    if not zoom:
        foot += '\nDashed squares mark the central crop shown in the detail figure.'
    fig.text(0.5, 0.012, foot, ha='center', va='bottom', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.145, top=0.91, wspace=0.20, hspace=0.34)
    filename = 'qp_bond_fragments_zoom.png' if zoom else 'qp_bond_fragments.png'
    path = BASE / 'figures' / filename
    fig.savefig(path, dpi=600, facecolor='white')
    preview = path.with_name(path.stem + '_preview.png')
    fig.savefig(preview, dpi=150, facecolor='white')
    plt.close(fig)
    with Image.open(path) as im:
        metadata = {'path': str(path), 'pixels': list(im.size), 'dpi': list(im.info['dpi']), 'width_compensation_s': 1,
                    'open_edge_width_pt': 1.35 if zoom else 0.55, 'axis_frame_width_pt': 1.8,
                    'preview_path': str(preview), 'preview_dpi': 150}
    return metadata


def main():
    stats = json.loads((BASE / 'component_stats.json').read_text())
    graphs = {stem: load(stem) for stem in STEMS}
    for g in graphs.values():
        assert np.array_equal(g['xy'], graphs['full']['xy'])
    style()
    meta = [make_figure(graphs, stats), make_figure(graphs, stats, zoom=True)]
    (BASE / 'figure_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
