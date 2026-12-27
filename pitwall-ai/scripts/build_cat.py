"""Build the 3D cat that stands for the user ("你") from one photo.

    python -m scripts.build_cat 照片.png

Writes frontend/cat/cat.webp (fur colours cut out of the photo) and frontend/cat/cat.bin (3D shape),
which frontend/cat_3d.js loads. The outlines were traced by hand on a 406 x 520 photo: another photo
needs new outlines. The cap is a plain navy cap drawn here, without team or sponsor marks.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator, splev, splprep
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import splu

OUT = Path(__file__).resolve().parents[1] / "frontend" / "cat"

# ---------------------------------------------------------------- outlines (photo pixels)
BODY = [(150,200),(143,208),(137,219),(131,233),(121,246),(113,254),(105,268),(98,281),(92,293),(87,305),(82,317),(77,328),(69,337),(62,347),(58,360),(57,374),(58,388),(61,402),(66,415),(73,427),(80,436),(86,448),(95,459),(107,466),(117,475),(122,486),(127,497),(136,498),(147,494),(157,493),(163,501),(173,504),(185,502),(196,497),(205,491),(207,482),(203,470),(201,455),(205,444),(216,440),(232,439),(250,439),(261,441),(268,449),(277,459),(289,469),(301,476),(314,478),(326,476),(332,469),(329,460),(320,452),(312,443),(308,430),(306,415),(306,402),(310,388),(312,372),(311,356),(313,342),(317,328),(321,312),(326,296),(331,280),(334,262),(334,246),(331,230),(326,216),(318,204),(312,196),(240,185),(170,195)]
EAR_L = [(133,181),(141,176),(150,170),(160,164),(172,170),(172,202),(163,206),(153,203),(146,197),(141,188)]
EAR_R = [(312,160),(322,165),(334,172),(351,181),(348,188),(341,196),(330,202),(318,205),(306,200),(306,168)]
TAIL = [(0,340),(14,340),(28,342),(42,344),(56,347),(66,352),(66,380),(54,382),(40,379),(26,377),(12,374),(0,372)]
CAP = [(158,166),(158,152),(160,135),(164,120),(170,107),(179,95),(191,85),(205,78),(218,74),(223,71),(229,69),(235,71),(242,74),(256,75),(270,79),(283,86),(294,96),(302,108),(308,122),(313,138),(317,153),(315,160),(313,163),(314,178),(313,190),(307,197),(297,198),(280,195),(262,192),(244,193),(226,198),(208,204),(190,209),(177,208),(171,201),(167,188),(166,175)]

HEAD = [(153,196),(147,208),(146,226),(149,245),(153,261),(160,275),(172,285),(188,291),(205,294),(222,299),(238,304),(254,306),(268,304),(281,299),
        (293,292),(306,288),(319,284),(328,274),(333,262),(334,246),(331,230),(326,216),(318,204),(306,190),(240,180),(170,186)]
WHISK = [[(200,283),(184,288),(170,297),(159,308),(152,320),(148,334)], [(197,286),(182,294),(172,303),(163,315)], [(188,288),(172,292),(160,297),(150,300)],
         [(300,272),(314,272),(328,276),(342,284)], [(300,277),(315,279),(330,286),(346,297),(358,308)], [(296,283),(308,289),(318,298)], [(293,287),(302,294),(312,305)]]

HEAD_FULL = [(150,212),(146,226),(149,245),(153,261),(160,275),(172,285),(188,291),(205,294),(222,299),(238,304),(254,306),(268,304),(281,299),(293,292),
             (306,288),(319,284),(328,274),(333,262),(334,246),(331,230),(326,216),(318,200),(306,182),(288,168),(266,160),(242,157),(216,160),(192,169),(172,183),(158,198)]
BODY_FULL = [p for p in BODY if not (p[0] > 150 and p[1] < 325)]
BODY_FULL = BODY_FULL[1:] if BODY_FULL[0] == (150,200) else BODY_FULL
BODY_FULL = [(160,203)] + BODY_FULL + [(316,322),(311,298),(296,274),(268,252),(232,232),(194,213)]
LEG_L = [(152,398),(164,386),(186,384),(202,392),(207,410),(204,432),(202,455),(203,470),(207,482),(205,491),(196,497),(185,502),(173,504),(163,501),(157,493),(155,478),(153,455),(151,424)]
LEG_R = [(261,404),(270,388),(288,382),(303,388),(306,402),(306,415),(308,430),(312,443),(320,452),(329,460),(332,469),(326,476),(314,478),(301,476),(289,469),(277,459),(268,449),(263,428)]
HAUNCH = [(82,436),(90,420),(110,410),(134,412),(150,426),(155,450),(155,480),(157,493),(147,494),(136,498),(127,497),(122,486),(117,475),(107,466),(95,459),(86,448)]


def smooth(pts, n=600, s=0.0):
    p = np.array(pts + pts[:1], float)
    tck, _ = splprep(p.T, s=s, per=True, k=3)
    return np.stack(splev(np.linspace(0, 1, n), tck), 1)

def fill(poly, size=(406, 520), k=1):
    im = Image.new("L", (size[0]*k, size[1]*k), 0)
    ImageDraw.Draw(im).polygon([(x*k, y*k) for x, y in poly], fill=255)
    return np.array(im) > 0


# ---------------------------------------------------------------- fur colours: cut out the photo, fill what was hidden
K, PAD = 2, 40                                      # work at 2x, with a margin so parts may reach past the photo
W, H = 406 + 2*PAD, 520 + 2*PAD
BOX = {"head": (110,140,372,330), "body": (20,150,352,512), "ears": (120,148,364,216), "tail": (-6,330,74,392)}
FOLD = {"head": 15, "body": 30, "tail": 9, "ears": 7}


def mask(poly, sm=True):
    q = smooth(poly, s=0) if sm else np.array(poly, float)
    return fill([(x+PAD, y+PAD) for x, y in q], (W, H), K)

def whisker_mask(width=1.7):
    im = Image.new("L", (W*K, H*K), 0); d = ImageDraw.Draw(im)
    for w in WHISK:
        p = np.array(w, float); t, _ = splprep(p.T, s=0, k=min(3, len(p)-1))
        q = np.stack(splev(np.linspace(0,1,60), t), 1)
        d.line([((x+PAD)*K, (y+PAD)*K) for x, y in q], fill=255, width=int(width*2*K))
    return np.array(im) > 0

def mirror_fill(img, valid, box, fold):
    """Fill invalid pixels inside box by reflecting the nearest valid fur (folded, so texture never runs out)."""
    x0, y0, x1, y1 = [int((v+PAD)*K) for v in box]
    v, im = valid[y0:y1, x0:x1], img[y0:y1, x0:x1]
    dist, (iy, ix) = ndi.distance_transform_edt(~v, return_indices=True)
    yy, xx = np.mgrid[:v.shape[0], :v.shape[1]]
    n = np.maximum(dist, 1e-6); dy, dx = (iy-yy)/n, (ix-xx)/n
    f = fold*K; r = f - np.abs((dist % (2*f)) - f)
    for _ in range(9):   # shorten the reflection where the part is thin
        a = np.clip((iy+dy*r).round().astype(int), 0, v.shape[0]-1); b = np.clip((ix+dx*r).round().astype(int), 0, v.shape[1]-1)
        bad = ~v[a, b] & ~v
        if not bad.any(): break
        r = np.where(bad, r*0.62, r)
    out = np.stack([np.where(v, im[...,c], ndi.map_coordinates(im[...,c], [iy+dy*r, ix+dx*r], order=1, mode="nearest")) for c in range(3)], -1)
    soft = np.stack([ndi.gaussian_filter(out[...,c], 1.5*K) for c in range(3)], -1)
    w = np.clip((dist-K)/(8*K), 0, 1)[...,None]*0.5
    return out*(1-w) + soft*w

def shrink(m, px): return ndi.distance_transform_edt(m) > px*K
def grow(m, px): return ndi.distance_transform_edt(~m) < px*K
def tidy(m, px): return grow(shrink(m, px), px) & m      # drop slivers thinner than 2*px


def fur_layers(photo):
    src = Image.open(photo).convert("RGB")
    if src.size != (406, 520):
        raise SystemExit("The traced outlines only fit the 406 x 520 photo.")
    big = np.asarray(src.resize((406*K, 520*K), Image.LANCZOS)).astype(float)
    img = np.zeros((H*K, W*K, 3)); img[PAD*K:(PAD+520)*K, PAD*K:(PAD+406)*K] = big
    inside = np.zeros(img.shape[:2], bool); inside[PAD*K+2:(PAD+520)*K-2, PAD*K+2:(PAD+406)*K-2] = True
    yy, xx = np.mgrid[:H*K, :W*K]; px, py = xx/K-PAD, yy/K-PAD
    button = (px > 299) & (py > 443) & ((px > 326) | (py > 466) | (np.hypot(px-330, py-474) < 34))
    cap = grow(mask(CAP), 3)
    wh = whisker_mask(3.0)
    body, head, tail = mask(BODY), mask(HEAD), mask(TAIL)
    ears = mask(EAR_L, False) | mask(EAR_R, False)
    VALID = {
        "head": lambda: tidy(shrink(head & body, 4) & ~cap & ~wh, 3),
        "body": lambda: tidy(shrink(body, 4) & ~grow(head, 4) & ~cap & ~wh & ~button & (py > 238), 6),
        "tail": lambda: shrink(tail | body, 2.5) & (px < 58) & (px > 2),
        "ears": lambda: shrink(ears, 1.6) & ~cap,
    }
    with ThreadPoolExecutor(4) as ex:
        return dict(zip(BOX, ex.map(lambda k: np.clip(mirror_fill(img, VALID[k]() & inside, BOX[k], FOLD[k]), 0, 255).astype(np.uint8), BOX)))


# ---------------------------------------------------------------- shape: inflate each outline, place it in depth, join
E = np.radians(25); S = 1/184                      # photo camera elevation, world units per photo pixel
CX, GROUND, V0, ZC = 195, 503, 78, 40
def world(p):                                       # (px, py, v) -> world
    x, y, v = p[..., 0], GROUND - p[..., 1], p[..., 2]
    return np.stack([(x-CX)*S, np.maximum((y*np.cos(E) + (v-V0)*np.sin(E))*S, 0.004), (-y*np.sin(E) + v*np.cos(E) + ZC)*S], -1)
def wdir(d):
    x, y, v = d[..., 0], -d[..., 1], d[..., 2]
    return np.stack([x, y*np.cos(E)+v*np.sin(E), -y*np.sin(E)+v*np.cos(E)], -1)

X0, Y0, X1, Y1 = 30, 135, 370, 520                  # 2D working window (photo px), 1 px cells
def inflate(poly, slope, sm=True, gain=1.0):
    q = smooth(poly) if sm else np.array(poly, float)
    full = fill([(x-X0, y-Y0) for x, y in q], (X1-X0, Y1-Y0), 1)
    m = fill([((x-X0)/2, (y-Y0)/2) for x, y in q], ((X1-X0+1)//2, (Y1-Y0+1)//2), 1)
    idx = -np.ones(m.shape, int); idx[m] = np.arange(m.sum()); n = m.sum()
    ys, xs = np.nonzero(m); rows, cols = [], []
    for dy, dx in ((0,1),(1,0),(0,-1),(-1,0)):
        j = idx[np.clip(ys+dy,0,m.shape[0]-1), np.clip(xs+dx,0,m.shape[1]-1)]; ok = j >= 0
        rows.append(np.arange(n)[ok]); cols.append(j[ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = csr_matrix((-np.ones(len(r)), (r, c)), (n, n)) + identity(n)*4
    u = np.zeros(m.shape); u[m] = splu(A.tocsc()).solve(np.full(n, 16.0))
    u = ndi.zoom(u, 2, order=1)[:full.shape[0], :full.shape[1]]; u = np.pad(u, [(0, full.shape[i]-u.shape[i]) for i in (0, 1)], mode="edge")
    m = full; out = ndi.distance_transform_edt(~m)
    return ndi.gaussian_filter(np.where(m, u*gain, -slope*out), 1.2)

def depth(points):
    p = np.array(points, float)
    f = RBFInterpolator(p[:, :2]/100, p[:, 2], kernel="thin_plate_spline", smoothing=0.02)
    yy, xx = np.mgrid[Y0:Y1:8, X0:X1:8]
    g = f(np.stack([xx.ravel(), yy.ravel()], 1)/100).reshape(xx.shape)
    return ndi.zoom(g, 8, order=1, mode="nearest")[:Y1-Y0, :X1-X0]

def longer(ear, tip, by):       # smoothing rounds thin tips off, so aim a little past the traced tip
    return [(x+by, y) if (x, y) == tip else (x, y) for x, y in ear]
def gauss(x, y, cx, cy, sx, sy, a): return a*np.exp(-((x-cx)/sx)**2/2 - ((y-cy)/sy)**2/2)
def face_bump(x, y):
    return (gauss(x,y,256,284,25,14,17) + gauss(x,y,258,262,11,20,13) + gauss(x,y,196,268,24,20,5) + gauss(x,y,313,262,16,20,5)
            + gauss(x,y,228,243,17,11,-7) + gauss(x,y,289,237,15,11,-7) + gauss(x,y,228,243,9,7,5) + gauss(x,y,289,237,8,7,5))

def surface_nets(F, org, h):
    """Vertices and triangles of F=0 on a regular grid (F<0 inside)."""
    ins = F < 0; nx, ny, nz = F.shape
    acc = np.zeros((nx-1, ny-1, nz-1, 3), np.float32); cnt = np.zeros((nx-1, ny-1, nz-1), np.float32)
    quads = []
    corner = np.stack(np.meshgrid(*[np.arange(n) for n in F.shape], indexing="ij"), -1)
    crossings = []
    for ax in range(3):
        a = [slice(None)]*3; b = [slice(None)]*3; a[ax] = slice(None,-1); b[ax] = slice(1,None)
        fa, fb = F[tuple(a)], F[tuple(b)]; ch = ins[tuple(a)] != ins[tuple(b)]
        ijk = np.stack(np.nonzero(ch), 1); t = fa[ch]/(fa[ch]-fb[ch])
        pos = ijk.astype(np.float32); pos[:, ax] += t
        o1, o2 = (ax+1) % 3, (ax+2) % 3
        for d1 in (0, 1):
            for d2 in (0, 1):
                c = ijk.copy(); c[:, o1] -= d1; c[:, o2] -= d2
                ok = np.all((c >= 0) & (c < np.array(cnt.shape)), 1)
                np.add.at(acc, tuple(c[ok].T), pos[ok]); np.add.at(cnt, tuple(c[ok].T), 1)
        crossings.append((ax, o1, o2, ijk, ins[tuple(a)][ch]))
    has = cnt > 0; idx = -np.ones(cnt.shape, int); idx[has] = np.arange(has.sum())
    V = acc[has]/cnt[has][:, None]*h + org
    for ax, o1, o2, ijk, inside_first in crossings:
        def cell(d1, d2):
            c = ijk.copy(); c[:, o1] -= d1; c[:, o2] -= d2
            ok = np.all((c >= 0) & (c < np.array(cnt.shape)), 1); r = -np.ones(len(c), int); r[ok] = idx[tuple(c[ok].T)]; return r
        q = np.stack([cell(1,1), cell(0,1), cell(0,0), cell(1,0)], 1)
        q[~inside_first] = q[~inside_first][:, ::-1]
        quads.append(q[np.all(q >= 0, 1)])
    q = np.concatenate(quads)
    return V, np.concatenate([q[:, [0,1,2]], q[:, [0,2,3]]])

def relax(V, T, n=2, lam=0.5):
    e = np.concatenate([T[:, [0,1]], T[:, [1,2]], T[:, [2,0]]]); e = np.concatenate([e, e[:, ::-1]])
    M = csr_matrix((np.ones(len(e)), (e[:,0], e[:,1])), (len(V), len(V))); M.data[:] = 1
    d = np.asarray(M.sum(1)).ravel()
    for i in range(n):
        for l in (lam, -lam*1.03): V = V + l*((M @ V)/d[:, None] - V)     # Taubin: smooth without shrinking
    return V

def normals(V, T):
    fn = np.cross(V[T[:,1]]-V[T[:,0]], V[T[:,2]]-V[T[:,0]]); N = np.zeros_like(V)
    for i in range(3): np.add.at(N, T[:, i], fn)
    return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

def solid(parts, box, h, k):
    """Smooth union of inflated parts sampled on a grid; box = x0,y0,v0,x1,y1,v1 in photo space."""
    g = [np.arange(box[i], box[i+3]+h, h) for i in range(3)]
    XY = np.stack(np.meshgrid(g[1]-Y0, g[0]-X0, indexing="ij"), 0)
    D = None
    for u, c in parts:
        U = ndi.map_coordinates(u, XY, order=1, mode="nearest").T; C = ndi.map_coordinates(c, XY, order=1, mode="nearest").T
        f = (g[2][None, None]-C[..., None])**2 - U[..., None]
        gr = np.gradient(f, h); d = f/np.maximum(np.sqrt(sum(q*q for q in gr)), 6)
        d = np.clip(d, -60, 60)
        if D is None: D = d
        else:
            w = np.clip(0.5+0.5*(D-d)/k, 0, 1); D = D*(1-w)+d*w - k*w*(1-w)
    D = ndi.gaussian_filter(D, 0.7)
    V, T = surface_nets(D.astype(np.float32), np.array([a[0] for a in g]), h)
    return relax(V, T), T


def cat_shape():
    jobs = {"head": (HEAD_FULL, 150, True, 1.0), "body": (BODY_FULL, 170, True, 0.92), "legL": (LEG_L, 50, True, 0.95), "legR": (LEG_R, 50, True, 0.95),
            "haunch": (HAUNCH, 70, True, 1.0), "earL": (longer(EAR_L, (133,181), -9), 22, False, 0.26), "earR": (longer(EAR_R, (351,181), 9), 22, False, 0.26)}
    with ThreadPoolExecutor(7) as ex: U = dict(zip(jobs, ex.map(lambda j: inflate(*j), jobs.values())))
    flat = lambda v: np.full((Y1-Y0, X1-X0), float(v))
    cb = depth([(145,210,-30),(100,280,-70),(60,365,-118),(68,420,-88),(95,459,-14),(140,497,60),(172,503,70),(235,440,25),(310,478,38),(312,380,8),(317,325,5),
                (290,270,-5),(230,330,-8),(170,330,-35),(200,420,20),(130,400,-55)])
    cl = depth([(180,385,58),(180,440,66),(180,503,78),(150,440,64),(207,440,64)]); cr = depth([(285,385,24),(290,430,28),(300,478,40),(330,465,42),(262,440,28)])
    ch = depth([(110,412,-22),(90,440,-30),(140,440,10),(140,497,58),(115,470,20)])
    with ThreadPoolExecutor(2) as ex:
        b = ex.submit(solid, [(U["body"],cb),(U["haunch"],ch),(U["legL"],cl),(U["legR"],cr)], (44,190,-250,346,516,150), 4.0, 12)
        a = ex.submit(solid, [(U["head"],flat(34)),(U["earL"],flat(26)),(U["earR"],flat(20))], (122,142,-62,362,316,132), 3.0, 5)
        (Vb, Tb), (Vh, Th) = b.result(), a.result()
    Nh = normals(Vh, Th); sgn = np.sign(np.mean(np.sum((Vh-Vh.mean(0))*Nh, 1)))
    if sgn < 0: Th = Th[:, ::-1]; Tb = Tb[:, ::-1]
    Nh = normals(Vh, Th); Vh[:, 2] += face_bump(Vh[:,0], Vh[:,1])*np.clip(Nh[:,2]*2.2, 0, 1)
    pb = np.exp(-((Vb[:,0]-182)/19)**2/2-((Vb[:,1]-490)/9)**2/2)*12 + np.exp(-((Vb[:,0]-308)/17)**2/2-((Vb[:,1]-468)/8)**2/2)*9
    Nb = normals(Vb, Tb); Vb[:, 2] += pb*np.clip(Nb[:,2]*2, 0, 1)
    return Vb, Tb, Vh, Th


# ---------------------------------------------------------------- textures, cap, whiskers, output
def build(photo):
    OUT.mkdir(parents=True, exist_ok=True)
    L = fur_layers(photo); Vb, Tb, Vh, Th = cat_shape()
    # ---- atlas
    AT = {"body": (0, 0), "head": (668, 0), "ears": (668, 384), "tail": (668, 524)}
    AW, CAPY = 1192, 728
    CROWN, BRIM, WHITE = (0, CAPY, 1192, 240), (0, CAPY+244, 760, 300), (1100, 600)
    atlas = np.zeros((CAPY+548, AW, 3), np.uint8)
    def crisp(a, fine, broad):
        """Bring the tabby stripes and single hairs of the soft photo back out."""
        a = a.astype(float); y = a @ [0.3, 0.59, 0.11]           # work on brightness only: colour noise stays quiet
        calm = np.stack([ndi.gaussian_filter(a[..., c]-y, 3.5) for c in range(3)], -1)
        new = y + fine*(y-ndi.gaussian_filter(y, 3)) + broad*(y-ndi.gaussian_filter(y, 26))
        return np.clip(np.maximum(new, 0.35*y)[..., None] + calm*np.clip(new/np.maximum(y, 1), 0.5, 1.25)[..., None], 0, 255).astype(np.uint8)
    for k, (x, y) in AT.items(): a = crisp(L[k], *{"body": (0.7, 0.3), "head": (0.5, 0.1)}.get(k, (0.5, 0.1))); atlas[y:y+a.shape[0], x:x+a.shape[1]] = a
    atlas[590:612, 1088:1112] = 255
    EYES, LID_AT = ((228, 243, 19, 13.5), (289, 237.5, 16.5, 12.5)), ((840, 530), (960, 530))
    for (cx, cy, a, b), (ax, ay) in zip(EYES, LID_AT):              # closed eyes: grow the surrounding fur inwards, add a lash line
        hx, hy = AT["head"]; bx = BOX["head"]; w, h = int((a+9)*4), int((b+9)*4); x, y = int(hx+(cx-a-9-bx[0])*2), int(hy+(cy-b-9-bx[1])*2)
        c = atlas[y:y+h, x:x+w].astype(float); yy, xx = np.mgrid[:h, :w]; q = ((xx/2-a-9)/a)**2 + ((yy/2-b-9)/b)**2; hole = q < 1
        f = c.copy(); f[hole] = c[(q >= 1) & (q < 1.5)].mean(0)
        for _ in range(400):
            g = (np.roll(f,1,0)+np.roll(f,-1,0)+np.roll(f,1,1)+np.roll(f,-1,1))/4; f[hole] = g[hole]
        n = ndi.gaussian_filter(np.random.default_rng(5).normal(size=(h, w)), (2.2, 0.7)); f[hole] *= (1+0.10*n/n.std())[hole][:, None]
        line = Image.new("L", (w*4, h*4), 0); s_ = 1 if cx > 258 else -1
        pts = [((a+9+t*a*0.92)*8, (b+9+b*(0.62-0.62*t*t)+1.5*s_*t)*8) for t in np.linspace(-1, 1, 30)]
        ImageDraw.Draw(line).line(pts, fill=255, width=17, joint="curve"); m = np.asarray(line.resize((w, h), Image.LANCZOS)).astype(float)[..., None]/255*0.9
        atlas[ay:ay+h, ax:ax+w] = np.clip(f*(1-m) + np.array([34, 20, 14])*m, 0, 255)
    rng = np.random.default_rng(3)
    def cloth(w, h, c):
        """Woven navy fabric."""
        n = ndi.gaussian_filter(rng.normal(size=(h, w)), (0.4, 1.6)) + ndi.gaussian_filter(rng.normal(size=(h, w)), (1.6, 0.4))
        return np.clip(np.array(c)[None, None]*(1+0.09*n[..., None]/n.std()), 0, 255).astype(np.uint8)
    NAVY = (47, 49, 63)
    SS = 3
    def layer(rect, draw):
        x, y, w, h = rect; im = Image.fromarray(cloth(w, h, NAVY)).resize((w*SS, h*SS), Image.NEAREST); d = ImageDraw.Draw(im, "RGBA"); draw(im, d, w*SS, h*SS)
        atlas[y:y+h, x:x+w] = np.asarray(im.resize((w, h), Image.LANCZOS))
    def crown(im, d, w, h):
        for i in range(6):                                  # panel seams with a stitch line on both sides
            x = (i*60 % 360)/360*w
            for xx in (x, x+w): d.line([(xx, 0), (xx, h)], fill=(12, 14, 26, 230), width=9); [d.line([(xx+o, 0), (xx+o, h)], fill=(78, 86, 122, 120), width=3) for o in (-17, 17)]
            ex = ((i*60+30) % 360)/360*w
            if i not in (0, 5): d.ellipse([ex-13, h*0.34-10, ex+13, h*0.34+10], fill=(10, 12, 22), outline=(86, 94, 130), width=5)   # eyelets
        d.rectangle([0, h*0.965, w, h], fill=(16, 18, 32, 200))
    def brim(im, d, w, h):
        for i in range(1, 7): y = h*(0.05+i*0.125); d.line([(0, y), (w, y)], fill=(20, 23, 40, 90), width=4)
        e = h*0.955
        d.rectangle([0, e, w, h], fill=(238, 238, 240)); d.rectangle([0, e, w*0.2, h], fill=(206, 44, 52)); d.rectangle([w*0.8, e, w, h], fill=(38, 84, 176))
        f = ImageFont.truetype("C:/Windows/Fonts/ariblk.ttf", int(h*0.62))
        t = Image.new("L", (int(w*0.3), h), 0); ImageDraw.Draw(t).text((t.width/2, h*0.44), "1", font=f, fill=255, anchor="mm")
        t = t.transform(t.size, Image.AFFINE, (1, 0.16, -0.16*h*0.44, 0, 1, 0), Image.BICUBIC)
        im.paste((226, 62, 60), (int(w*0.10), 0), t)
    layer(CROWN, crown); layer(BRIM, brim)

    AH = atlas.shape[0]
    def uv(layer_name, px, py):
        b = BOX[layer_name]; ox, oy = AT[layer_name]; w, h = (b[2]-b[0])*2, (b[3]-b[1])*2
        return np.stack([(ox+np.clip((px-b[0])*2, 2, w-2))/AW, (oy+np.clip((py-b[1])*2, 2, h-2))/AH], -1)

    parts = {}
    def put(name, P, T, uvs, N, flow=None, length=None, shade=None, whole=False):
        parts[name] = dict(p=P.astype(np.float32), t=T[:, ::-1].astype(np.uint32), uv=uvs, n=N, f=np.zeros_like(P) if flow is None else flow,
                           l=np.zeros(len(P)) if length is None else length, s=np.ones(len(P)) if shade is None else shade)
    unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    # ---- body
    V, T = Vb, Tb; N = normals(V, T)
    d2 = unit(np.stack([V[:,0]-215, V[:,1]-235], 1))*0.45 + np.array([0, 0.85])
    fl = np.concatenate([d2, -0.25*np.ones((len(V), 1))], 1); fl = unit(fl - N*np.sum(fl*N, 1, keepdims=True))
    P = world(V); ln = np.interp(V[:,1], [300, 400, 440, 470, 500], [10.5, 10, 7, 4.5, 2.6]); ln[P[:,1] < 0.012] = 0
    sh = np.where(N[:,2] < -0.1, 0.8, 1.0)
    put("body", P, T, uv("body", V[:,0], V[:,1]), wdir(N), wdir(fl), ln, sh)

    # ---- head with ears
    V, T = Vh, Th; N = normals(V, T)
    inear = (fill(np.array(EAR_L)*1.0, (406,520), 1) | fill(np.array(EAR_R)*1.0, (406,520), 1)); inear = ndi.binary_dilation(inear, iterations=3)
    inhead = ndi.binary_erosion(fill(smooth(HEAD_FULL), (406,520), 1), iterations=1)
    at = lambda m, V: m[np.clip(V[:,1].round().astype(int),0,519), np.clip(V[:,0].round().astype(int),0,405)]
    C = V[T].mean(1); Nc = N[T].mean(1)
    lay = np.where(at(inear, C) & ~at(inhead, C), 2, np.where(Nc[:,2] > -0.12, 0, 1))
    key = T*3 + lay[:, None]; uniq, inv = np.unique(key, return_inverse=True); vi, li = uniq//3, uniq%3; T2 = inv.reshape(-1, 3)
    V, N = V[vi], N[vi]
    U = np.where((li==2)[:,None], uv("ears", V[:,0], V[:,1]), np.where((li==0)[:,None], uv("head", V[:,0], V[:,1]), uv("body", V[:,0], V[:,1])))
    nose = np.array([258, 264.]); r2 = V[:,:2]-nose; dist = np.hypot(*r2.T)
    fl = np.concatenate([unit(r2 + np.array([0, 6])), np.full((len(V),1), -0.55)], 1); fl = unit(fl - N*np.sum(fl*N, 1, keepdims=True))
    ln = np.interp(dist, [14, 30, 60, 90, 120], [0, 2, 4.2, 7.5, 9.5])
    ell = lambda cx, cy, a, b: ((V[:,0]-cx)/a)**2 + ((V[:,1]-cy)/b)**2
    for q in (ell(228,242,24,16), ell(289,236,21,15), ell(258,274,14,13)): ln *= np.clip((q-1)*1.5, 0, 1)
    ln = np.where(V[:,1] < 178, 0, ln); ln = np.where(li==2, 2.6, ln)
    sh = np.where(li==1, 0.8, 1.0)
    put("head", world(V), T2, U, wdir(N), wdir(fl), ln, sh)
    # blink: a thin copy of the skin around each eye that shows the eye closed; the page only toggles it
    lv, lt, lu, ln_, o = [], [], [], [], 0
    for (cx, cy, a, b), (ax, ay) in zip(EYES, LID_AT):
        ok = (np.abs(V[:,0]-cx) < a+7) & (np.abs(V[:,1]-cy) < b+7) & (li == 0) & (N[:,2] > 0)
        t = T2[ok[T2].all(1)]; u, inv = np.unique(t, return_inverse=True)
        lv.append(V[u] + N[u]*0.7); ln_.append(N[u]); lt.append(inv.reshape(-1,3)+o); o += len(u)
        lu.append(np.stack([(ax + (V[u,0]-(cx-a-9))*2)/AW, (ay + (V[u,1]-(cy-b-9))*2)/AH], -1))
    put("lids", world(np.concatenate(lv)), np.concatenate(lt), np.concatenate(lu), wdir(np.concatenate(ln_)))

    # ---- tubes: tail and whiskers
    def tube(path, rad, seg, sides):
        p = np.array(path, float); t, _ = splprep(p.T, s=0, k=min(3, len(p)-1)); s = np.linspace(0, 1, seg)
        c = np.stack(splev(s, t), 1); d = unit(np.stack(splev(s, t, der=1), 1)); a = unit(np.cross(d, [0.1, 1, 0.2])); b = np.cross(d, a)
        r = np.interp(s, np.linspace(0, 1, len(rad)), rad); th = np.linspace(0, 2*np.pi, sides, endpoint=False)
        n = np.cos(th)[None,:,None]*a[:,None] + np.sin(th)[None,:,None]*b[:,None]; v = c[:,None] + n*r[:,None,None]
        i, j = np.meshgrid(np.arange(seg-1), np.arange(sides), indexing="ij"); k = (j+1) % sides
        A, B, C2, D = i*sides+j, i*sides+k, (i+1)*sides+k, (i+1)*sides+j
        f = np.concatenate([np.stack([A, D, B], -1).reshape(-1,3), np.stack([B, D, C2], -1).reshape(-1,3)])
        return v.reshape(-1,3), f, n.reshape(-1,3), np.repeat(d, sides, 0), np.repeat(s, sides)
    V, T, N, D, s = tube([(92,366,-128),(60,363,-160),(30,360,-176),(2,357,-182),(-22,358,-172),(-38,364,-148)], [15,17,17.5,17,15.5,13,7,0.5], 48, 20)
    if np.mean(np.sum(normals(V, T)*N, 1)) < 0: T = T[:, ::-1]
    wx = V[:,0]; sx = np.where(wx < 4, 8-wx, wx)
    put("tail", world(V), T, uv("tail", np.clip(sx, 2, 57), V[:,1]), wdir(N), wdir(unit(D+0.1*N)), np.full(len(V), 7.0)*np.clip((1-s)*8+0.4, 0, 1), np.full(len(V), 0.95))
    W = [([(204,283,100),(184,288,112),(170,297,112),(159,308,106),(152,320,98),(147,335,88)], .5), ([(200,286,100),(182,294,112),(170,304,110),(160,318,102)], .42), ([(196,280,98),(172,287,104),(152,296,96),(134,308,82)], .42),
         ([(298,274,96),(314,273,96),(330,277,88),(346,285,76)], .48), ([(298,279,96),(316,281,98),(334,290,90),(350,301,78),(361,313,66)], .5), ([(294,284,98),(308,290,100),(322,301,94),(330,313,86)], .42), ([(202,279,98),(178,281,104),(154,286,94),(132,292,78)], .36)]
    vs, fs, ns, o = [], [], [], 0
    for path, r in W:
        v, f, n, _, _ = tube(path, [r, r, r*0.8, 0.1], 18, 4); vs.append(v); fs.append(f+o); ns.append(n); o += len(v)
    V, T, N = np.concatenate(vs), np.concatenate(fs), np.concatenate(ns)
    put("whiskers", world(V), T, np.tile(np.array([WHITE[0]/AW, WHITE[1]/AH]), (len(V), 1)), wdir(N))

    # ---- cap (upright towards the photo camera, like in the photo)
    CC = np.array([238., 165., 30.])
    prof = np.array([(79,0),(79.8,14),(78.5,29),(74.5,44),(68,57),(58.5,69),(46.5,79),(32,86.5),(17,90.5),(0,92)], float)
    def grid(P, uvs, flip=False):
        a, b = P.shape[:2]; i, j = np.meshgrid(np.arange(a-1), np.arange(b-1), indexing="ij"); A = i*b+j
        f = np.concatenate([np.stack([A, A+1, A+b], -1).reshape(-1,3), np.stack([A+1, A+b+1, A+b], -1).reshape(-1,3)])
        return P.reshape(-1,3), f[:, ::-1] if flip else f, uvs.reshape(-1,2)
    seam = lambda ph: 11*np.sin(np.clip(np.abs(ph), 0, np.pi/2))**2              # the rim sits lower at the sides
    nu, nv = 97, 29
    ph = np.linspace(-np.pi, np.pi, nu); tt = np.linspace(0, 1, nv); pt, _ = splprep(prof.T, s=0); r, h = splev(tt, pt)
    PH, R = np.meshgrid(ph, r); HH = np.meshgrid(ph, h)[1]; TT = np.meshgrid(ph, tt)[1]
    front = np.clip(np.cos(PH), 0, 1)**1.5
    Rz = R*(1.10+0.07*front*np.sin(np.pi*np.clip(TT*1.1,0,1)))
    crownP = np.stack([CC[0]+R*np.sin(PH), CC[1]-HH + seam(PH)*(1-TT)**2 - 3*front*(1-TT), CC[2]+Rz*np.cos(PH)], -1)
    panel = 0.012*np.abs(np.cos(3*PH))**0.35                                       # slightly pinched at the panel seams
    crownP[..., 0] = CC[0]+(crownP[...,0]-CC[0])*(1-0.012+panel); crownP[..., 2] = CC[2]+(crownP[...,2]-CC[2])*(1-0.012+panel)
    cu = np.stack([(CROWN[0]+np.mod(PH/(2*np.pi), 1.0)*0+((PH+np.pi)/(2*np.pi))*CROWN[2])/AW, (CROWN[1]+3+(1-TT)*(CROWN[3]-6))/AH], -1)
    s = np.linspace(-1, 1, 61); w = np.linspace(0, 1, 15); SI, WI = np.meshgrid(s, w)
    phi = np.radians(74)*SI
    inn = np.stack([CC[0]+79*np.sin(phi), CC[1]+seam(phi)-3*np.clip(np.cos(phi),0,1)**1.5, CC[2]+79*1.10*np.cos(phi)], -1)
    oa = np.radians(89)*SI
    out = np.stack([CC[0]+3+75*np.sin(oa), CC[1]+(36+13*SI**2 - 3*SI)*np.sqrt(np.clip(1-np.abs(SI)**14, 0, 1)) + 9*np.abs(SI)**14, CC[2]+62*np.cos(oa)**0.55+84*np.cos(phi)], -1)
    brimP = inn*(1-WI[...,None]) + out*WI[...,None]; brimP[..., 1] += -5*np.sin(np.pi*WI)*(1-0.4*SI**2)
    bu = np.stack([(BRIM[0]+4+(SI+1)/2*(BRIM[2]-8))/AW, (BRIM[1]+2+WI*(BRIM[3]-4))/AH], -1)
    vs, fs, us, ss, o = [], [], [], [], 0
    def addm(P, T, U, sh):
        nonlocal o
        vs.append(P); fs.append(T+o); us.append(U); ss.append(np.full(len(P), sh)); o += len(P)
    a = grid(crownP, cu, True); addm(*a, 1.0)
    a = grid(brimP, bu, False); addm(*a, 1.0)
    low = brimP.copy(); low[...,1] += 3.4; low[..., 2] -= 0.5; lu = np.full(bu.shape, 0.0); lu[...,0] = (CROWN[0]+260)/AW; lu[...,1] = (CROWN[1]+120)/AH
    a = grid(low, lu, True); addm(*a, 0.55)
    edge = np.stack([brimP[-1], low[-1]], 0); eu = np.stack([bu[-1], bu[-1]], 0); a = grid(edge, eu, False); addm(*a, 0.95)
    th = np.linspace(0, 2*np.pi, 25); rr = np.array([0, 4, 6.4, 7]); hh = np.array([95.2, 94.6, 92.6, 90.0])
    bt = np.stack([CC[0]+rr[:,None]*np.sin(th), CC[1]-np.repeat(hh[:,None], 25, 1), CC[2]+rr[:,None]*np.cos(th)], -1); bU = np.full(bt.shape[:2]+(2,), 0.0); bU[...,0] = (CROWN[0]+230)/AW; bU[...,1] = (CROWN[1]+100)/AH
    a = grid(bt, bU, False); addm(*a, 0.9)
    V, T, Uc, sh = np.concatenate(vs), np.concatenate(fs), np.concatenate(us), np.concatenate(ss)
    N = normals(V, T)
    # weld the crown's back seam so shading is continuous
    g = N[:nu*nv].reshape(nv, nu, 3); m = unit(g[:,0]+g[:,-1]); g[:,0] = m; g[:,-1] = m; N[:nu*nv] = g.reshape(-1,3)
    put("cap", world(V)*1.0, T, Uc, wdir(N), shade=sh)

    # ---- write
    Image.fromarray(atlas).save(OUT/"cat.webp", quality=90, method=6)
    head, blob = {"pivot": world(np.array([[236., 300., -5.]]))[0].round(4).tolist(), "px": S, "parts": {}}, []
    off = 0
    def push(a):
        nonlocal off
        b = a.tobytes(); b += b"\0"*(-len(b) % 4); blob.append(b); o = off; off += len(b); return o
    Q = 8000
    for k, m in parts.items():
        n = len(m["p"]); i8 = lambda v: np.clip(np.round(v*127), -127, 127).astype(np.int8)
        four = lambda v, w: np.concatenate([i8(v), np.clip(np.round(w), 0, 127).astype(np.int8)[:, None]], 1)
        head["parts"][k] = {"n": n, "i": int(m["t"].size), "pos": push(np.concatenate([np.round(m["p"]*Q), np.zeros((n,1))], 1).astype(np.int16)), "nor": push(four(m["n"], m["s"]*100)),
                            "flow": push(four(m["f"], m["l"]*6)), "uv": push(np.round(np.clip(m["uv"], 0, 1)*65535).astype(np.uint16)), "idx": push(m["t"].astype(np.uint16))}
        assert n < 65536
    h = json.dumps(head, separators=(",", ":")).encode(); h += b" "*(-(len(h)+4) % 4)
    (OUT/"cat.bin").write_bytes(np.uint32(len(h)).tobytes() + h + b"".join(blob))
    print(f"cat.bin {(OUT/'cat.bin').stat().st_size//1024} KB, cat.webp {(OUT/'cat.webp').stat().st_size//1024} KB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    build(sys.argv[1])
