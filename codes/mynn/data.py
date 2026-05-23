import gzip, os, struct, numpy as np

def _read_images(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path,'rb') as f:
        _, n, r, c = struct.unpack('>IIII', f.read(16)); x = np.frombuffer(f.read(), dtype=np.uint8).reshape(n,1,r,c)
    return x.astype(np.float32)/255.0

def _read_labels(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path,'rb') as f:
        _, n = struct.unpack('>II', f.read(8)); y = np.frombuffer(f.read(), dtype=np.uint8)
    return y.astype(np.int64)

def _find(d, names):
    for n in names:
        p = os.path.join(d,n)
        if os.path.exists(p): return p
    raise FileNotFoundError('MNIST file not found in '+d+': '+str(names))

def load_mnist(data_dir='dataset/MNIST', val_size=10000, seed=42):
    npz = os.path.join(data_dir, 'mnist.npz')
    if os.path.exists(npz):
        d=np.load(npz); xtr=d['x_train'].astype(np.float32)/255.; ytr=d['y_train'].astype(np.int64); xte=d['x_test'].astype(np.float32)/255.; yte=d['y_test'].astype(np.int64)
        xtr=xtr.reshape(-1,1,28,28); xte=xte.reshape(-1,1,28,28)
    else:
        xtr=_read_images(_find(data_dir,['train-images-idx3-ubyte.gz','train-images-idx3-ubyte']))
        ytr=_read_labels(_find(data_dir,['train-labels-idx1-ubyte.gz','train-labels-idx1-ubyte']))
        xte=_read_images(_find(data_dir,['t10k-images-idx3-ubyte.gz','t10k-images-idx3-ubyte']))
        yte=_read_labels(_find(data_dir,['t10k-labels-idx1-ubyte.gz','t10k-labels-idx1-ubyte']))
    rng=np.random.default_rng(seed); idx=rng.permutation(len(xtr)); vidx=idx[:val_size]; tidx=idx[val_size:]
    return (xtr[tidx],ytr[tidx]),(xtr[vidx],ytr[vidx]),(xte,yte)

def batches(x,y,batch_size=128,shuffle=True):
    idx=np.arange(len(x));
    if shuffle: np.random.shuffle(idx)
    for s in range(0,len(x),batch_size):
        j=idx[s:s+batch_size]; yield x[j], y[j]

def accuracy(logits,y): return float((logits.argmax(1)==y).mean())


def translate_batch(x, shift_x, shift_y):
    """
    Translate each image by integer pixels with zero padding.
    x: [N, C, H, W]
    shift_x, shift_y: arrays of shape [N]
    """
    out = np.zeros_like(x)
    n, _, h, w = x.shape
    for i in range(n):
        dx = int(shift_x[i])
        dy = int(shift_y[i])

        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx) if dx >= 0 else w
        dst_x0 = max(0, dx)
        dst_x1 = min(w, w + dx) if dx < 0 else w

        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy) if dy >= 0 else h
        dst_y0 = max(0, dy)
        dst_y1 = min(h, h + dy) if dy < 0 else h

        out[i, :, dst_y0:dst_y1, dst_x0:dst_x1] = x[i, :, src_y0:src_y1, src_x0:src_x1]
    return out


def random_translate_batch(x, max_shift=2, rng=None):
    if max_shift <= 0:
        return x
    rng = np.random.default_rng() if rng is None else rng
    n = x.shape[0]
    shift_x = rng.integers(-max_shift, max_shift + 1, size=n)
    shift_y = rng.integers(-max_shift, max_shift + 1, size=n)
    return translate_batch(x, shift_x, shift_y)


def add_gaussian_noise(x, sigma, rng=None):
    if sigma <= 0:
        return x
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x + noise, 0.0, 1.0)


def _sample_nearest(img, src_x, src_y):
    h, w = img.shape
    x_round = np.rint(src_x).astype(np.int64)
    y_round = np.rint(src_y).astype(np.int64)
    out = np.zeros_like(src_x, dtype=np.float32)
    valid = (x_round >= 0) & (x_round < w) & (y_round >= 0) & (y_round < h)
    out[valid] = img[y_round[valid], x_round[valid]]
    return out


def rotate_batch(x, angles_deg):
    """
    Rotate each image around its center using nearest-neighbor sampling.
    """
    n, c, h, w = x.shape
    out = np.zeros_like(x)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    x0 = xx - cx
    y0 = yy - cy
    for i in range(n):
        theta = np.deg2rad(float(angles_deg[i]))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        src_x = cos_t * x0 + sin_t * y0 + cx
        src_y = -sin_t * x0 + cos_t * y0 + cy
        for ch in range(c):
            out[i, ch] = _sample_nearest(x[i, ch], src_x, src_y)
    return out


def random_rotate_batch(x, max_angle=10.0, rng=None):
    if max_angle <= 0:
        return x
    rng = np.random.default_rng() if rng is None else rng
    angles = rng.uniform(-max_angle, max_angle, size=x.shape[0])
    return rotate_batch(x, angles)


def scale_batch(x, scales):
    """
    Isotropic resize around image center with nearest-neighbor sampling.
    """
    n, c, h, w = x.shape
    out = np.zeros_like(x)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    x0 = xx - cx
    y0 = yy - cy
    for i in range(n):
        s = float(scales[i])
        src_x = x0 / s + cx
        src_y = y0 / s + cy
        for ch in range(c):
            out[i, ch] = _sample_nearest(x[i, ch], src_x, src_y)
    return out


def random_scale_batch(x, min_scale=0.9, max_scale=1.1, rng=None):
    if min_scale == 1.0 and max_scale == 1.0:
        return x
    rng = np.random.default_rng() if rng is None else rng
    scales = rng.uniform(min_scale, max_scale, size=x.shape[0])
    return scale_batch(x, scales)
