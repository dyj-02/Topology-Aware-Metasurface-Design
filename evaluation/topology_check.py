"""Recompute the established 11 geometric inputs. Sources: train_raster_set_spectral_surrogate.py and prepare_unique_r5_benchmark.py."""
import sys,math,numpy as np
import geometry_graph11 as pt

def strip_tokens(
    gene: np.ndarray,
    design_window_mm: float = 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode each bidirectionally extended strip by its physical line.

    The two stored points are construction references, not finite endpoints.
    A strip is therefore represented by a canonical line normal, its signed
    offset, and the two intersections with the 9 mm design window.  This makes
    the token invariant to swapping or sliding the two references along the
    same line while retaining the exact physical geometry.
    """
    refs = gene.reshape(-1, 5, 2, 2).astype(np.float32)
    delta = refs[:, :, 1] - refs[:, :, 0]
    length = np.linalg.norm(delta, axis=-1)
    active = length > 1e-6
    unit = delta / np.maximum(length[..., None], 1e-6)
    flip = (unit[..., 0] < 0) | ((np.abs(unit[..., 0]) < 1e-7) & (unit[..., 1] < 0))
    unit = np.where(flip[..., None], -unit, unit)
    normal = np.stack((-unit[..., 1], unit[..., 0]), axis=-1)
    offset = np.sum(normal * refs[:, :, 0], axis=-1)

    half_window = design_window_mm / 2.0
    if not np.isfinite(half_window) or half_window <= 0.0:
        raise ValueError("design_window_mm must be finite and positive")

    # Intersections of n.x = offset with the square design window. Select the two
    # in-window points in deterministic lexicographic order.
    intersections = np.full((*offset.shape, 4, 2), np.nan, dtype=np.float32)
    nx, ny = normal[..., 0], normal[..., 1]
    for slot, x in enumerate((-half_window, half_window)):
        y = (offset - nx * x) / np.where(np.abs(ny) > 1e-7, ny, np.nan)
        intersections[..., slot, 0] = x
        intersections[..., slot, 1] = y
    for slot, y in enumerate((-half_window, half_window), start=2):
        x = (offset - ny * y) / np.where(np.abs(nx) > 1e-7, nx, np.nan)
        intersections[..., slot, 0] = x
        intersections[..., slot, 1] = y
    valid_point = np.all(np.isfinite(intersections), axis=-1) & np.all(
        np.abs(intersections) <= half_window + 1e-5,
        axis=-1,
    )
    clipped = np.zeros((*offset.shape, 2, 2), dtype=np.float32)
    for row in range(len(refs)):
        for strip in range(5):
            points = intersections[row, strip, valid_point[row, strip]]
            if active[row, strip] and len(points) >= 2:
                points = np.unique(np.round(points, 6), axis=0)
                order = np.lexsort((points[:, 1], points[:, 0]))
                clipped[row, strip] = points[order[[0, -1]]]

    orientation = np.stack((unit[..., 0] ** 2 - unit[..., 1] ** 2, 2 * unit[..., 0] * unit[..., 1]), -1)
    tokens = np.concatenate(
        ((offset / (half_window * math.sqrt(2.0)))[..., None], orientation,
         clipped.reshape(len(refs), 5, 4) / half_window,
         active[..., None]),
        axis=-1,
    ).astype(np.float32)
    return tokens, active

def derive(gene):
    gene=np.asarray(gene,dtype=np.float32)
    if gene.ndim!=2 or gene.shape[1]!=20 or not np.isfinite(gene).all():raise ValueError('Input gene must be finite and have shape N x 20')
    pt.node_type=lambda segment:'II'
    tokens,mask=strip_tokens(gene,9)
    clipped=(tokens[:,:,3:7]*4.5).copy();clipped[~mask]=0
    fields=['active_count','internal_edge_count','periodic_edge_count','component_count','cycle_count','periodic_rank',
        'touches_lr','touches_bt','proper_crossing_count','minimum_clearance_mm','boundary_sensitive']
    topo={name:[] for name in fields}
    for i,ref in enumerate(clipped.reshape(-1,20)):
        graph=pt.build_graph(ref)
        graph['node_masks']=tuple(sum(bit for axis,edge,bit in ((0,-4.5,1),(0,4.5,2),(1,-4.5,4),(1,4.5,8))
            if np.any(np.abs(segment[:,axis]-edge)<=1e-6)) for segment in graph['segments'])
        components,rank=pt.component_summaries(graph)
        value=dict(active_count=len(graph['node_types']),internal_edge_count=len(graph['internal_edges']),
            periodic_edge_count=len(graph['periodic_edges']),component_count=len(components),
            cycle_count=sum(c['cycle_count'] for c in components),periodic_rank=rank,
            touches_lr=any(c['touches_lr'] for c in components),touches_bt=any(c['touches_bt'] for c in components),
            proper_crossing_count=graph['proper_crossing_count'],minimum_clearance_mm=graph['minimum_clearance_mm'],
            boundary_sensitive=graph['sensitive_pair_count']>0)
        for name in fields:topo[name].append(value[name])

    values=np.stack([topo[k] for k in fields],axis=1).astype(np.float32)
    assert np.isfinite(values).all()
    return values,fields

if __name__=='__main__':
    if len(sys.argv)==3:
        gene=np.load(sys.argv[1],allow_pickle=False)['gene']
        topology,names=derive(gene)
        np.savez(sys.argv[2],gene=gene,topology=topology)
    else:
        from pathlib import Path
        import json,hashlib
        work=Path(__file__).resolve().parent
        db=work.parent/'data'
        def read(path):return json.loads(path.read_text(encoding='utf8'))
        def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
        z=np.load(db/'canonical_all.npz')
        t=np.load(db/'topology_all.npz')
        np.testing.assert_array_equal(z['gene'],t['gene'])
        y,names=derive(z['gene'])
        assert names==read(work/'topology_keys.json')
        expected=np.stack([t[k] for k in names],axis=1).astype(np.float32)
        delta=abs(y-expected)
        record=dict(rows=len(y),fields=names,max_difference=float(delta.max()),mismatch_by_column=(delta!=0.).sum(0).tolist(),source=digest(db/'topology_all.npz'))
        print(record)
        np.testing.assert_array_equal(y,expected)
