#!/usr/bin/env python3
"""
Port Nimaxo's "F1 2026 Car 3D Model" (FetchCFD project 4846, CC BY 4.0) into the LC26 rig layout that
src/lib/lc26-car-model.ts reads (the same contract as scripts/cars/port_qvist_f1.mjs):

  LC26 (extras: wheelCentres, tyreRadius, steerBase, cameras, helmet, liveryMask, source)
    BODY          EXT_PAINT_PRIMARY / EXT_carbon / INT_cockpit (no UVs: the livery shader projects in object space)
      RAIN_LIGHT  EXT_clearled_security
      STEER_BASE  copied from scripts/cars/sources/am26-steering-wheel.glb (CC BY 4.0, DeX)
    WHEEL_LF / WHEEL_RF / WHEEL_LR / WHEEL_RR
      WHEEL_xx_RIM   EXT_RIM  (wheel covers + wheel-internal discs split out of the body mesh)
      WHEEL_xx_TYRE  EXT_TYRE (torus + sidewall discs + tread patches)

Output frame: metres, +X left, +Y up, +Z forward, tyres on y = 0, front axle at z = 1.5045, wheelbase 3.4 m.

Source mapping (measured):
  model axes: X length (front = -X, rear = +X), Y up, Z width (+Z = car's left); 7.290411 units = 3.4 m wheelbase
  scale s = 3.4 / 7.290411 = 0.466362...,  rig = (z*s, y*s + ty, -x*s + tz), tz chosen so the front axle sits at 1.5045

Usage:
  python3 scripts/cars/port_nimaxo_f1.py path/to/nimaxo_f1_2026.glb public/cars/f12026/model/f12026.glb
  node scripts/cars/compress-car-glb.mjs public/cars/f12026/model/f12026.glb   # meshopt (positions stay float)

The source GLB (Nimaxo's "F1 2026 Car 3D Model", FetchCFD project 4846) is not in the repository. The steering
wheel comes from scripts/cars/sources/am26-steering-wheel.glb (DeX, CC BY 4.0), or --steer-from <file>.
"""
import json, struct, sys, math, os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STEER = os.path.join(ROOT, "sources", "am26-steering-wheel.glb")
FRONT_AXLE_Z = 1.5045
WHEELBASE = 3.4

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load_glb(path):
    data = open(path, 'rb').read()
    magic, ver, total = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF', 'not a GLB'
    off = 12
    js = None
    binc = b''
    while off < total:
        clen, ctype = struct.unpack_from('<II', data, off)
        off += 8
        chunk = data[off:off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode('utf8'))
        elif ctype == 0x004E4942:
            binc = chunk
    return js, binc


def acc(j, buf, i):
    a = j['accessors'][i]
    bv = j['bufferViews'][a['bufferView']]
    dt = COMP[a['componentType']]
    n = NCOMP[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    arr = np.frombuffer(buf, dtype=dt, count=a['count'] * n, offset=off)
    return np.array(arr.reshape(a['count'], n) if n > 1 else arr)


def read_prims(j, buf, mesh_index):
    """All primitives of a mesh merged into one (pos, nrm, uv, idx)"""
    pos, nrm, uv, idx = [], [], [], []
    base = 0
    for p in j['meshes'][mesh_index]['primitives']:
        P = acc(j, buf, p['attributes']['POSITION']).astype(np.float64)
        N = acc(j, buf, p['attributes']['NORMAL']).astype(np.float64)
        U = acc(j, buf, p['attributes']['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in p['attributes'] else np.zeros((len(P), 2))
        I = acc(j, buf, p['indices']).astype(np.int64).reshape(-1, 3)
        pos.append(P); nrm.append(N); uv.append(U); idx.append(I + base)
        base += len(P)
    return (np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.vstack(idx))


def components(nv, idx):
    par = list(range(nv))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b, c in idx.tolist():
        ra = f(a); rb = f(b); rc = f(c)
        if ra != rb:
            par[rb] = ra
        rc = f(c)
        if rc != ra:
            par[rc] = ra
    return np.array([f(i) for i in range(nv)])


def comp_groups(roots, idx):
    """Group triangle indices by component root. Returns dict root -> np.array of tri indices"""
    tr = roots[idx[:, 0]]
    order = np.argsort(tr, kind='stable')
    ts = tr[order]
    uniq, starts = np.unique(ts, return_index=True)
    ends = np.append(starts[1:], len(ts))
    return {int(u): order[s:e] for u, s, e in zip(uniq, starts, ends)}


def build_geo(pos, nrm, idx, tri_ids, shift=None):
    """Compact (re-index) the triangles `tri_ids`; optional shift of positions (wheel-local)."""
    if len(tri_ids) == 0:
        return None
    tri = idx[tri_ids]
    used = np.unique(tri)
    remap = -np.ones(len(pos), dtype=np.int64)
    remap[used] = np.arange(len(used))
    P = pos[used].copy()
    if shift is not None:
        P -= shift
    N = nrm[used]
    I = remap[tri].reshape(-1)
    return (P.astype('<f4'), N.astype('<f4'), I)


def merge_geos(geos):
    geos = [g for g in geos if g is not None]
    P = []; N = []; I = []; base = 0
    for p, n, i in geos:
        P.append(p); N.append(n); I.append(i + base); base += len(p)
    return np.vstack(P), np.vstack(N), np.concatenate(I)


# ----------------------------------------------------------------------------------------------------------
# Source
# ----------------------------------------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:]]
    steer_from = DEFAULT_STEER
    if '--steer-from' in args:
        k = args.index('--steer-from')
        steer_from = args[k + 1]
        del args[k:k + 2]
    src = args[0] if args else os.path.join(ROOT, 'nimaxo_f1_2026.glb')
    out = args[1] if len(args) > 1 else os.path.join(ROOT, 'nimaxo_f12026_rig.glb')

    j, buf = load_glb(src)
    names = [m.get('name') for m in j['meshes']]
    print('source meshes:', [(i, names[i]) for i in range(len(names))])
    # The 5 source meshes: [Car_Livery_0 x2, Car_RearLight_0, Wheels_Wheels_0, WheelCovers_WheelCovers_0]
    body_a = read_prims(j, buf, 0)
    body_b = read_prims(j, buf, 1)
    light = read_prims(j, buf, 2)
    tyres = read_prims(j, buf, 3)
    covers = read_prims(j, buf, 4)
    livery_idx = j['materials'][j['meshes'][0]['primitives'][0]['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
    img_def = j['images'][j['textures'][livery_idx]['source']]
    bv = j['bufferViews'][img_def['bufferView']]
    from io import BytesIO
    tex = np.asarray(Image.open(BytesIO(buf[bv['byteOffset']:bv['byteOffset'] + bv['byteLength']])).convert('RGB')).astype(np.float32) / 255.0
    TH, TW, _ = tex.shape

    # ---- wheels: find the 4 tyre tori (largest connected pieces of the Wheels mesh) ----
    wpos, wnrm, wuv, widx = tyres
    wroots = components(len(wpos), widx)
    wgroups = comp_groups(wroots, widx)
    tori = []
    for r, tids in wgroups.items():
        if len(tids) < 300:
            continue
        v = np.unique(widx[tids].ravel())
        p = wpos[v]
        mn, mx = p.min(0), p.max(0)
        tori.append(dict(tris=tids, ctr=(mn + mx) / 2, r=(mx[1] - mn[1]) / 2, halfw=(mx[2] - mn[2]) / 2, mn=mn, mx=mx))
    assert len(tori) == 4, f'expected 4 tyre tori, got {len(tori)}'
    front = [t for t in tori if t['ctr'][0] < 0]
    rear = [t for t in tori if t['ctr'][0] > 0]
    fx = float(np.mean([t['ctr'][0] for t in front]))
    rx = float(np.mean([t['ctr'][0] for t in rear]))
    wheelbase_m = rx - fx
    S = WHEELBASE / wheelbase_m
    TZ = FRONT_AXLE_Z + fx * S       # z' = -x*S + TZ  -> front axle at FRONT_AXLE_Z
    min_y = float(wpos[:, 1].min())
    TY = -min_y * S
    print(f'wheelbase source {wheelbase_m:.5f} -> scale {S:.6f}; TZ {TZ:.5f}; TY {TY:.5f}')

    def tx_pos(p):
        q = np.empty_like(p)
        q[:, 0] = p[:, 2] * S
        q[:, 1] = p[:, 1] * S + TY
        q[:, 2] = -p[:, 0] * S + TZ
        return q

    def tx_nrm(n):
        q = np.empty_like(n)
        q[:, 0] = n[:, 2]
        q[:, 1] = n[:, 1]
        q[:, 2] = -n[:, 0]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        return q

    wpos_r = tx_pos(wpos); wnrm_r = tx_nrm(wnrm)
    cpos, cnrm, cuv, cidx = covers
    cpos_r = tx_pos(cpos); cnrm_r = tx_nrm(cnrm)

    # wheel centres in rig frame & corner keys
    corners = {}
    corner_torus = {}
    for t in tori:
        cx, cy, cz = tx_pos(np.array([t['ctr']]))[0]
        side = ('L' if cx > 0 else 'R')
        axle = 'F' if cz > 0 else 'R'
        corner = side + axle         # e.g. "LF": left-front (WHEEL_LF)
        corners[corner] = dict(centre=np.array([cx, cy, cz]), src_centre=t['ctr'], src_r=t['r'], src_halfw=t['halfw'], tyre_tris=[], rim_tris=[], rim_local=[])
        corner_torus[corner] = t
    print('wheel centres (rig):', {k: np.round(v['centre'], 4).tolist() for k, v in corners.items()})

    def corner_of_point(p):
        """nearest wheel centre in the source frame (p source coords)"""
        best = None; bd = 1e18
        for k, v in corners.items():
            d = float(np.linalg.norm(p - v['src_centre']))
            if d < bd:
                bd = d; best = k
        return best

    # ---- Wheels mesh: assign all components to nearest corner ----
    tyre_by_corner = {k: [] for k in corners}
    for r, tids in wgroups.items():
        v = np.unique(widx[tids].ravel())
        c = wpos[v].mean(0)
        # use bbox centre (more stable for arcs)
        mn, mx = wpos[v].min(0), wpos[v].max(0)
        k = corner_of_point((mn + mx) / 2)
        tyre_by_corner[k].append(tids)

    # ---- WheelCovers mesh: assign components to nearest corner ----
    croots = components(len(cpos), cidx)
    cgroups = comp_groups(croots, cidx)
    rim_by_corner = {k: [] for k in corners}
    for r, tids in cgroups.items():
        v = np.unique(cidx[tids].ravel())
        mn, mx = cpos[v].min(0), cpos[v].max(0)
        k = corner_of_point((mn + mx) / 2)
        rim_by_corner[k].append(tids)

    # ---- Body (mesh 0 + 1): cockpit / wheel-internal / paint vs carbon ----
    def tri_black(P_uv, tri):
        """4-sample test on the source livery texture: all 4 samples sum(rgb) < 0.25"""
        a, b, c = P_uv[tri[:, 0]], P_uv[tri[:, 1]], P_uv[tri[:, 2]]
        pts = [ (a + b + c) / 3, 0.6 * a + 0.2 * b + 0.2 * c, 0.2 * a + 0.6 * b + 0.2 * c, 0.2 * a + 0.2 * b + 0.6 * c ]
        ok = np.ones(len(tri), dtype=bool)
        for q in pts:
            x = np.clip((q[:, 0] % 1.0) * TW, 0, TW - 1).astype(int)
            y = np.clip((q[:, 1] % 1.0) * TH, 0, TH - 1).astype(int)
            rgb = tex[y, x]
            ok &= (rgb.sum(1) < 0.25)
        return ok

    body_parts = []
    for tag, (bpos, bnrm, buv, bidx) in {'a': body_a, 'b': body_b}.items():
        roots = components(len(bpos), bidx)
        groups = comp_groups(roots, bidx)
        paint_ids, carbon_ids, cockpit_ids = [], [], []
        for r, tids in groups.items():
            v = np.unique(bidx[tids].ravel())
            p = bpos[v]
            mn, mx = p.min(0), p.max(0)
            # cockpit tub: the recess walls + tray floor (blue panels inside the halo)
            if (mn[0] >= -1.60 and mx[0] <= 0.37 and mn[1] >= 1.00 and mx[1] <= 1.78 and mn[2] >= -0.51 and mx[2] <= 0.51 and len(tids) >= 500):
                cockpit_ids.append(tids); continue
            # wheel-internal discs/barrels: component bbox inside one wheel's bbox (+4 cm)
            inwheel = False
            for k in corners:
                t = corner_torus[k]
                tol = 0.04
                if (mn[0] >= t['mn'][0] - tol and mx[0] <= t['mx'][0] + tol and mn[1] >= t['mn'][1] - tol and mx[1] <= t['mx'][1] + tol and mn[2] >= t['mn'][2] - tol and mx[2] <= t['mx'][2] + tol):
                    # and actually inside the tyre's circle (drops a 2-triangle bracket outside the front wheels)
                    rad = float(np.hypot(p[:, 0] - t['ctr'][0], p[:, 1] - t['ctr'][1]).max())
                    if rad <= t['r'] * 1.01:
                        rim_by_corner[k + '_body'] = rim_by_corner.get(k + '_body', []) + [(tag, tids)]
                        inwheel = True
                    break
            if inwheel:
                continue
            # paint vs carbon by the source livery texture
            black = tri_black(buv, bidx[tids])
            if black.all():
                carbon_ids.append(tids)
            elif not black.any():
                paint_ids.append(tids)
            else:
                carbon_ids.append(tids[black]); paint_ids.append(tids[~black])
        body_parts.append(dict(tag=tag, pos=bpos, nrm=bnrm, idx=bidx, paint=np.concatenate(paint_ids) if paint_ids else np.array([], int),
                               carbon=np.concatenate(carbon_ids) if carbon_ids else np.array([], int),
                               cockpit=np.concatenate(cockpit_ids) if cockpit_ids else np.array([], int)))

    def collect(kind):
        geos = []
        for bp in body_parts:
            P = tx_pos(bp['pos']); N = tx_nrm(bp['nrm'])
            geos.append(build_geo(P, N, bp['idx'], bp[kind]))
        return merge_geos(geos)

    paint_geo = collect('paint')
    carbon_geo = collect('carbon')
    cockpit_geo = collect('cockpit')
    lpos, lnrm = tx_pos(light[0]), tx_nrm(light[1])
    light_geo = build_geo(lpos, lnrm, light[3], np.arange(len(light[3])))

    # tyres/rims per corner, local to the wheel centre
    ctr = {k: v['centre'] for k, v in corners.items()}
    tyre_geo = {}
    for k in corners:
        geos = [build_geo(wpos_r, wnrm_r, widx, np.concatenate(tyre_by_corner[k]), shift=ctr[k])]
        tyre_geo[k] = merge_geos(geos)
    rim_geo = {}
    for k in corners:
        geos = [build_geo(cpos_r, cnrm_r, cidx, np.concatenate(rim_by_corner[k]), shift=ctr[k])]
        for tag, tids in rim_by_corner.get(k + '_body', []):
            bp = next(b for b in body_parts if b['tag'] == tag)
            P = tx_pos(bp['pos']); N = tx_nrm(bp['nrm'])
            geos.append(build_geo(P, N, bp['idx'], tids, shift=ctr[k]))
        rim_geo[k] = merge_geos(geos)

    def tris(g):
        return len(g[2]) // 3
    print('triangles: paint', tris(paint_geo), 'carbon', tris(carbon_geo), 'cockpit', tris(cockpit_geo), 'light', tris(light_geo))
    for k in corners:
        r = tyre_geo[k][0][:, 1].max()
        print(f'  {k}: rim {tris(rim_geo[k])} tris, tyre {tris(tyre_geo[k])} tris, tyre radius {r:.4f} m, centre {np.round(ctr[k], 4)}')

    # ---------------------------------------------------------------------------------------------------
    # Output document
    # ---------------------------------------------------------------------------------------------------
    out_json = {
        'asset': {'version': '2.0', 'generator': 'project-apex1 port_nimaxo_f1.py'},
        'scene': 0,
        'scenes': [{'nodes': []}],
        'nodes': [], 'meshes': [], 'materials': [], 'accessors': [], 'bufferViews': [],
        'buffers': [{'byteLength': 0}],
    }
    bin_parts = []
    bin_len = [0]

    def add_bv(data, target=None, byte_stride=None):
        while bin_len[0] % 4:
            bin_parts.append(b'\0'); bin_len[0] += 1
        bv = {'buffer': 0, 'byteOffset': bin_len[0], 'byteLength': len(data)}
        if byte_stride: bv['byteStride'] = byte_stride
        if target: bv['target'] = target
        out_json['bufferViews'].append(bv)
        bin_parts.append(data); bin_len[0] += len(data)
        return len(out_json['bufferViews']) - 1

    def add_material(name, color, metallic=0.0, roughness=0.6, emissive=None, specular_factor=None):
        m = {'name': name, 'pbrMetallicRoughness': {'baseColorFactor': [color[0], color[1], color[2], 1.0], 'metallicFactor': metallic, 'roughnessFactor': roughness}, 'doubleSided': True}
        if emissive: m['emissiveFactor'] = emissive
        if specular_factor is not None:
            m['extensions'] = {'KHR_materials_specular': {'specularFactor': specular_factor}}
            if 'KHR_materials_specular' not in out_json.setdefault('extensionsUsed', []): out_json['extensionsUsed'].append('KHR_materials_specular')
        out_json['materials'].append(m)
        return len(out_json['materials']) - 1

    mats = {
        'paint': add_material('EXT_PAINT_PRIMARY', [0.0, 0.32, 0.72], 0.0, 0.5),
        'carbon': add_material('EXT_carbon', [0.012, 0.012, 0.013], 0.0, 0.35),
        'cockpit': add_material('INT_cockpit', [0.006, 0.006, 0.007], 0.0, 1.0, specular_factor=0.35),
        'light': add_material('EXT_clearled_security', [0.3, 0.02, 0.02], 0.0, 0.3),
        'rim': add_material('EXT_RIM', [0.05, 0.05, 0.055], 0.6, 0.4),
        'tyre': add_material('EXT_TYRE', [0.035, 0.035, 0.035], 0.0, 0.85),
    }

    def add_prim(geo, mat):
        P, N, I = geo
        p_acc = {'componentType': 5126, 'count': len(P), 'type': 'VEC3', 'min': [float(x) for x in P.min(0)], 'max': [float(x) for x in P.max(0)], 'bufferView': add_bv(P.astype('<f4').tobytes(), 34962)}
        out_json['accessors'].append(p_acc); p_i = len(out_json['accessors']) - 1
        n_acc = {'componentType': 5126, 'count': len(N), 'type': 'VEC3', 'bufferView': add_bv(N.astype('<f4').tobytes(), 34962)}
        out_json['accessors'].append(n_acc); n_i = len(out_json['accessors']) - 1
        if len(P) <= 65535:
            ib = I.astype('<u2').tobytes(); itype = 5123
        else:
            ib = I.astype('<u4').tobytes(); itype = 5125
        i_acc = {'componentType': itype, 'count': len(I), 'type': 'SCALAR', 'bufferView': add_bv(ib, 34963)}
        out_json['accessors'].append(i_acc); i_i = len(out_json['accessors']) - 1
        return {'attributes': {'POSITION': p_i, 'NORMAL': n_i}, 'indices': i_i, 'material': mat, 'mode': 4}

    def add_mesh(name, parts):
        prims = [add_prim(g, m) for g, m in parts if g is not None]
        out_json['meshes'].append({'name': name, 'primitives': prims})
        return len(out_json['meshes']) - 1

    body_mesh = add_mesh('BODY', [(paint_geo, mats['paint']), (carbon_geo, mats['carbon']), (cockpit_geo, mats['cockpit'])])
    light_mesh = add_mesh('RAIN_LIGHT', [(light_geo, mats['light'])])

    nodes = out_json['nodes']

    def add_node(name, **kw):
        n = {'name': name}
        n.update(kw)
        nodes.append(n)
        return len(nodes) - 1

    body_node = add_node('BODY', mesh=body_mesh)
    light_node = add_node('RAIN_LIGHT', mesh=light_mesh)
    nodes[body_node].setdefault('children', []).append(light_node)

    wheel_nodes = {}
    for k in ['LF', 'RF', 'LR', 'RR']:
        rim_mesh = add_mesh(f'WHEEL_{k}_RIM', [(rim_geo[k], mats['rim'])])
        tyre_mesh = add_mesh(f'WHEEL_{k}_TYRE', [(tyre_geo[k], mats['tyre'])])
        rim_node = add_node(f'WHEEL_{k}_RIM', mesh=rim_mesh)
        tyre_node = add_node(f'WHEEL_{k}_TYRE', mesh=tyre_mesh)
        wheel_nodes[k] = add_node(f'WHEEL_{k}', translation=[float(x) for x in ctr[k]], children=[rim_node, tyre_node])

    root_children = [body_node] + [wheel_nodes[k] for k in ['LF', 'RF', 'LR', 'RR']]

    # ---- copy the AM26 steering wheel subtree (STEER_BASE) from its source GLB ----
    steer_note = None
    if os.path.exists(steer_from):
        sj, sbuf = load_glb(steer_from)
        snodes = sj['nodes']
        steer_root = next(i for i, n in enumerate(snodes) if n.get('name') == 'STEER_BASE')
        am26_root = next(n for n in snodes if n.get('name') in ('VF26', 'LC26'))
        # textures/images/materials copy
        mat_map = {}
        for mi, m in enumerate(sj.get('materials', [])):
            mat_map[mi] = len(out_json['materials'])
            out_json['materials'].append(json.loads(json.dumps(m)))
        # samplers / textures / images
        if 'samplers' in sj:
            out_json.setdefault('samplers', []).extend(json.loads(json.dumps(sj['samplers'])))
        samp_base = 0
        img_map = {}
        for ii, im in enumerate(sj.get('images', [])):
            bv0 = sj['bufferViews'][im['bufferView']]
            data = sbuf[bv0.get('byteOffset', 0):bv0.get('byteOffset', 0) + bv0['byteLength']]
            nv = {'buffer': 0, 'byteOffset': 0, 'byteLength': len(data)}
            nv_idx = add_bv(data)
            img_map[ii] = len(out_json.setdefault('images', []))
            out_json['images'].append({'mimeType': im.get('mimeType', 'image/png'), 'bufferView': nv_idx})
        tex_map = {}
        for ti, t in enumerate(sj.get('textures', [])):
            tex_map[ti] = len(out_json.setdefault('textures', []))
            out_json['textures'].append({'source': img_map[t['source']], **({'sampler': t['sampler']} if 'sampler' in t else {})})
        # remap texture indices inside copied materials
        for mm in out_json['materials'][len(out_json['materials']) - len(mat_map):]:
            pbr = mm.get('pbrMetallicRoughness', {})
            for key in ('baseColorTexture', 'metallicRoughnessTexture'):
                if key in pbr and 'index' in pbr[key]:
                    pbr[key]['index'] = tex_map[pbr[key]['index']]
        # accessor / bufferView / mesh copy helpers
        acc_map = {}
        bv_map = {}

        def copy_acc(ai):
            if ai in acc_map: return acc_map[ai]
            a = json.loads(json.dumps(sj['accessors'][ai]))
            old_bv = a['bufferView']
            if old_bv not in bv_map:
                b = sj['bufferViews'][old_bv]
                data = sbuf[b.get('byteOffset', 0):b.get('byteOffset', 0) + b['byteLength']]
                bv_map[old_bv] = add_bv(data, b.get('target'), b.get('byteStride'))
            a['bufferView'] = bv_map[old_bv]
            out_json['accessors'].append(a)
            acc_map[ai] = len(out_json['accessors']) - 1
            return acc_map[ai]

        mesh_map = {}

        def copy_mesh(mi):
            if mi in mesh_map: return mesh_map[mi]
            m = json.loads(json.dumps(sj['meshes'][mi]))
            for p in m['primitives']:
                p['attributes'] = {k: copy_acc(v) for k, v in p['attributes'].items()}
                if 'indices' in p: p['indices'] = copy_acc(p['indices'])
                if 'material' in p: p['material'] = mat_map[p['material']]
            out_json['meshes'].append(m)
            mesh_map[mi] = len(out_json['meshes']) - 1
            return mesh_map[mi]

        node_map = {}

        def copy_node(si):
            if si in node_map: return node_map[si]
            s = snodes[si]
            n = {'name': s.get('name', f'steer_{si}')}
            for key in ('translation', 'rotation', 'scale', 'matrix', 'extras'):
                if key in s: n[key] = json.loads(json.dumps(s[key]))
            if 'mesh' in s: n['mesh'] = copy_mesh(s['mesh'])
            out_json['nodes'].append(n)
            node_map[si] = len(out_json['nodes']) - 1
            if 'children' in s:
                n['children'] = [copy_node(c) for c in s['children']]
            return node_map[si]

        steer_node = copy_node(steer_root)
        nodes[body_node].setdefault('children', []).append(steer_node)
        am_extras = am26_root.get('extras', {}) if am26_root else {}
        cameras = json.loads(json.dumps(am_extras.get('cameras', {})))
        steer_base_pos = am_extras.get('steerBase', [0, 0.596, 0.474])
        steer_note = am_extras.get('source')
    else:
        cameras = {}
        steer_base_pos = [0, 0.596, 0.474]
        print('WARNING: no steering wheel source at', steer_from)

    # ---- root node & extras ----
    radius = {f'WHEEL_{k}': float(tyre_geo[k][0][:, 1].max()) for k in ['LF', 'RF', 'LR', 'RR']}
    extras = {
        'wheelCentres': {f'WHEEL_{k}': [float(x) for x in ctr[k]] for k in ['LF', 'RF', 'LR', 'RR']},
        'tyreRadius': radius,
        'steerBase': steer_base_pos,
        'cameras': cameras,
        'helmet': {'pos': [0, 0.745, -0.055]},
        'liveryMask': False,
        'source': {
            'title': 'F1 2026 Car 3D Model',
            'author': 'Nimaxo (https://sketchfab.com/Nimaxo)',
            'url': 'https://fetchcfd.com/view-project/4846-f1-2026-car-3d-model',
            'license': 'CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)',
            'changes': 'Re-oriented to metres (+X left, +Y up, +Z forward, front axle z=1.5045, wheelbase 3.4 m); wheels split per corner; wheel covers and wheel-internal discs moved to the rims; the baked F1/FIA/Pirelli livery texture dropped and the body re-materialed into paint / carbon / cockpit zones; underbody rain light split; the AM26 steering wheel (CC BY 4.0, DeX) added.',
        },
    }
    root = add_node('LC26', children=root_children, extras=extras)
    out_json['scenes'][0]['nodes'] = [root]

    # finalize buffer
    while bin_len[0] % 4:
        bin_parts.append(b'\0'); bin_len[0] += 1
    out_json['buffers'][0]['byteLength'] = bin_len[0]
    binary = b''.join(bin_parts)

    jbytes = json.dumps(out_json, separators=(',', ':')).encode('utf8')
    while len(jbytes) % 4:
        jbytes += b' '
    total = 12 + 8 + len(jbytes) + 8 + len(binary)
    with open(out, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<II', len(jbytes), 0x4E4F534A)); f.write(jbytes)
        f.write(struct.pack('<II', len(binary), 0x004E4942)); f.write(binary)
    print('wrote', out, f'{total/1e6:.2f} MB', 'nodes', len(out_json['nodes']), 'meshes', len(out_json['meshes']), 'materials', len(out_json['materials']))
    ntr = 0
    for m in out_json['meshes']:
        for p in m['primitives']:
            ntr += out_json['accessors'][p['indices']]['count'] // 3
    print('total triangles', ntr)
    print('extras keys', list(extras.keys()))


if __name__ == '__main__':
    main()
