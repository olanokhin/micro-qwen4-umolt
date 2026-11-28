# micro-qwen4 layouts for the ESP32-S3 board, context 512. Extends micro-qwen3/experiments/board-size/sizes38.py:
#   - GDN key heads separate from value heads (Qwen4 uses 16 key : 48 value heads; nk=1 here means one q/k head
#     shared by all value heads). The state is per value head, so nk changes weights, not memory.
#   - full attention every 4th layer (Qwen pattern) or a single full layer.
#   - looped variants: a block of B unique layers run k times (every pass has its own GDN state / KV cache).
# Speed: bytes of 4-bit weights read per token, scaled from the measured board (0.68 MB -> 85 tok/s). The GDN state
# update is NOT in it: the column "state ops" counts state elements touched per token (2 reads + 1 write each).
V, CTX = 4096 + 32, 512
MS_PER_MB = 11.8 / 0.68
def mat(i, o):
    assert i % 32 == 0, (i, o)
    return o * i // 2 + o * 4                       # nibbles + per-row scale (W4R)
def layer(d, full, nk_one):
    nv = d // 64; nk = 1 if nk_one else nv; inter = 3 * d
    w = 2 * mat(d, inter) + mat(inter, d); p = 3 * d * inter; kv = st = ops = 0
    if full:
        H = 4; w += mat(d, 2 * H * 64) + 2 * mat(d, 64) + mat(H * 64, d); p += d * (2 * H * 64 + 2 * 64) + H * 64 * d
        kv = 2 * 64 * CTX                            # int8 K and V of one KV head
    else:
        proj = 2 * nk * 64 + 2 * nv * 64             # q, k (key heads) + v, z (value heads)
        w += mat(d, proj) + mat(d, 2 * nv) + mat(nv * 64, d); p += d * (proj + 2 * nv) + nv * 64 * d
        st = nv * 64 * 64 * 2 + 3 * (2 * nk * 64 + nv * 64) * 2   # fp16 state + conv buffer
        ops = nv * 64 * 64
    return w, p, kv, st, ops
def model(d, L, nk_one=False, one_full=False, loop=1):
    types = [(l == L // 2) if one_full else (l % 4 == 3 or (L < 4 and l == L - 1)) for l in range(L)]
    w = mat(d, V); p = V * d; kv = st = ops = 0; uniq_w = w
    for f in types:
        lw, lp, lkv, lst, lops = layer(d, f, nk_one)
        w += lw * loop; uniq_w += lw; p += lp; kv += lkv * loop; st += lst * loop; ops += lops * loop
    return dict(params=p / 1e6, read=w / 1e6, stored=uniq_w / 1e6, tok=1000 / (MS_PER_MB * w / 1e6),
                fast=(kv + st) / 1024, kv=kv / 1024, ops=ops / 1000, full=sum(types) * loop, depth=L * loop)
rows = [(128, L) for L in (6, 7, 8, 9, 10, 12)] + [(192, L) for L in (4, 5, 6)] + [(256, L) for L in (3, 4)]
print(f"{'layout':14s} {'nk':>3s} {'full':>5s} {'params':>7s} {'read/tok':>9s} {'~tok/s':>7s} {'KV':>5s} {'fast mem':>9s} {'state ops':>10s}")
def show(name, m, nk):
    print(f"{name:14s} {nk:>3s} {m['full']:2d}/{m['depth']:<2d} {m['params']:6.2f}M {m['read']:7.2f}MB {m['tok']:7.0f} "
          f"{m['kv']:4.0f}K {m['fast']:7.0f}KB {m['ops']:8.0f}K")
for d, L in rows:
    for nk_one in (False, True):
        show(f"{L}x{d}", model(d, L, nk_one), "1" if nk_one else "=")
    if L >= 8: show(f"{L}x{d} 1 full", model(d, L, True, one_full=True), "1")
print("\nlooped d=256 (B unique layers x k passes; params and flash = unique, read and state = all passes):")
for B, k in ((2, 2), (2, 3), (3, 2), (4, 2)):
    m = model(256, B, True, one_full=True, loop=k)
    show(f"{B}x256 loop{k}", m, "1"); print(f"{'':14s}     stored {m['stored']:.2f} MB")
