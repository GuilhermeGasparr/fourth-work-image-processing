#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Atividade 1 - Processamento de Imagens (Prof. Matheus Araujo)

Q1) Morfologia matematica: erosao, dilatacao, abertura e fechamento (EE 3x3, 5x5, 15x15)
Q2) Canny (suavizacao gaussiana + gradiente Sobel) + HOG simplificado
Q3) Segmentacao por marcadores + Watershed (versao simples, priority-flood)

Regras: OpenCV/PIL SOMENTE para carregar/salvar imagens. Todo o processamento
(limiar de Otsu, convolucao, Sobel, morfologia, distance transform, componentes
conexas, watershed, HOG) e feito manualmente com numpy.
(matplotlib e reportlab sao usados apenas para montar figuras e o relatorio PDF.)

Uso:
    python atividade_pi.py --imgs imagens --out saida

Coloque 3 (ou mais) imagens do tema do trabalho final na pasta "imagens/":
  - imagens[0], imagens[1] -> Q1 e Q2
  - imagens[2]             -> Q3 (ideal: objetos proximos/sobrepostos)
Se a pasta estiver vazia, o script gera imagens SINTETICAS de demonstracao.
"""
import os
import glob
import heapq
import argparse
import datetime
from collections import deque

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALUNO = "Guilherme"
DISCIPLINA = "Processamento de Imagens"
PROFESSOR = "Prof. Matheus Araújo"
TEMA = "Distinção entre arte gerada por IA e arte feita por humanos"
EXTENSOES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


# ============================================================================
# E/S de imagens (unico uso permitido de PIL) e utilitarios basicos
# ============================================================================
def carregar_imagem(caminho):
    return np.asarray(Image.open(caminho).convert("RGB"), dtype=np.float64)


def salvar_imagem(caminho, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(caminho)


def para_cinza(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def reduzir(img, lado_max):
    """Reducao por media de blocos (manual) para manter o tempo de execucao baixo."""
    H, W = img.shape[:2]
    f = int(np.ceil(max(H, W) / lado_max))
    if f <= 1:
        return img
    h, w = (H // f) * f, (W // f) * f
    img = img[:h, :w]
    if img.ndim == 2:
        return img.reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return img.reshape(h // f, f, w // f, f, img.shape[2]).mean(axis=(1, 3))


def cores_rotulos(n, semente=3):
    rng = np.random.default_rng(semente)
    pal = rng.integers(70, 256, size=(n + 2, 3)).astype(np.float64)
    pal[0] = 0
    return pal


def colorir_rotulos(rot, pal):
    return pal[np.clip(rot, 0, len(pal) - 1)]


def engrossar_marcadores(rot, r=3):
    """Apenas para exibicao: pinta um quadrado (2r+1) em volta de cada pixel marcado."""
    H, W = rot.shape
    out = np.zeros_like(rot)
    for y, x in zip(*np.nonzero(rot)):
        out[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = rot[y, x]
    return out


# ============================================================================
# Limiarizacao de Otsu (manual) e componentes conexas (manual)
# ============================================================================
def otsu(gray):
    g = np.clip(gray, 0, 255).astype(np.int64).ravel()
    hist = np.bincount(g, minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mut = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mut * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb = np.nan_to_num(sb)
    return int(np.argmax(sb))


def binarizar(gray, inverter=False):
    """Otsu + heuristica de polaridade: a borda da imagem costuma ser fundo."""
    t = otsu(gray)
    fg = gray > t
    borda = np.concatenate([fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1]])
    if borda.mean() > 0.5:
        fg = ~fg
    if inverter:
        fg = ~fg
    return fg, t


def rotular_componentes(b, conectividade=8):
    H, W = b.shape
    rot = np.zeros((H, W), dtype=np.int32)
    if conectividade == 8:
        viz = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        viz = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    n = 0
    ys, xs = np.nonzero(b)
    for y0, x0 in zip(ys, xs):
        if rot[y0, x0]:
            continue
        n += 1
        rot[y0, x0] = n
        fila = deque([(y0, x0)])
        while fila:
            y, x = fila.popleft()
            for dy, dx in viz:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and b[ny, nx] and not rot[ny, nx]:
                    rot[ny, nx] = n
                    fila.append((ny, nx))
    return rot, n


def variacao(a, b):
    if b < a:
        return f"caiu de {a} para {b}"
    if b > a:
        return f"subiu de {a} para {b}"
    return f"permaneceu em {a}"


def estatisticas_binaria(b, limite_ruido=30):
    rot, n = rotular_componentes(b)
    areas = np.bincount(rot.ravel())[1:] if n else np.array([])
    return {
        "pixels": int(b.sum()),
        "componentes": int(n),
        "ruido": int((areas < limite_ruido).sum()) if n else 0,
        "maior": int(areas.max()) if n else 0,
    }


# ============================================================================
# Q1 - Morfologia matematica (manual)
# ============================================================================
def elemento_estruturante(k):
    return np.ones((k, k), dtype=bool)


def erosao(b, se):
    """Pixel = 1 somente se TODOS os pixels sob o EE forem 1 (AND dos deslocamentos)."""
    H, W = b.shape
    kh, kw = se.shape
    ph, pw = kh // 2, kw // 2
    p = np.pad(b, ((ph, ph), (pw, pw)), constant_values=True)  # borda neutra
    out = np.ones_like(b, dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                out &= p[i:i + H, j:j + W]
    return out


def dilatacao(b, se):
    """Pixel = 1 se ALGUM pixel sob o EE for 1 (OR dos deslocamentos)."""
    H, W = b.shape
    kh, kw = se.shape
    ph, pw = kh // 2, kw // 2
    p = np.pad(b, ((ph, ph), (pw, pw)), constant_values=False)
    out = np.zeros_like(b, dtype=bool)
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                out |= p[i:i + H, j:j + W]
    return out


def abertura(b, se):      # erosao seguida de dilatacao
    return dilatacao(erosao(b, se), se)


def fechamento(b, se):    # dilatacao seguida de erosao
    return erosao(dilatacao(b, se), se)


def executar_q1(bins, nomes, tamanhos, pasta_out):
    resultados = {}
    os.makedirs(os.path.join(pasta_out, "q1"), exist_ok=True)
    for b, nome in zip(bins, nomes):
        res = {"original": b}
        stats = {("original", 0): estatisticas_binaria(b)}
        for k in tamanhos:
            se = elemento_estruturante(k)
            ops = {
                "erosao": erosao(b, se),
                "dilatacao": dilatacao(b, se),
                "abertura": abertura(b, se),
                "fechamento": fechamento(b, se),
            }
            for op, r in ops.items():
                res[(op, k)] = r
                stats[(op, k)] = estatisticas_binaria(r)
                salvar_imagem(os.path.join(pasta_out, "q1", f"{nome}_{op}_{k}x{k}.png"),
                              r.astype(np.uint8) * 255)
        resultados[nome] = (res, stats)

        # figura: linhas = tamanhos de EE, colunas = operacoes
        cols = ["original", "erosao", "dilatacao", "abertura", "fechamento"]
        titulos = ["Original", "Erosão", "Dilatação", "Abertura", "Fechamento"]
        fig, axs = plt.subplots(len(tamanhos), 5, figsize=(14, 2.9 * len(tamanhos)))
        axs = np.atleast_2d(axs)
        for r_i, k in enumerate(tamanhos):
            for c_i, c in enumerate(cols):
                img = res["original"] if c == "original" else res[(c, k)]
                axs[r_i, c_i].imshow(img, cmap="gray", interpolation="nearest")
                axs[r_i, c_i].set_xticks([])
                axs[r_i, c_i].set_yticks([])
                if r_i == 0:
                    axs[r_i, c_i].set_title(titulos[c_i], fontsize=12)
            axs[r_i, 0].set_ylabel(f"EE {k}x{k}", fontsize=12)
        fig.suptitle(f"Q1 – Operações morfológicas – {nome}", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(pasta_out, f"q1_{nome}.png"), dpi=110)
        plt.close(fig)
    return resultados


# ============================================================================
# Q2 - Canny (passos 1 e 2) + HOG simplificado
# ============================================================================
def kernel_gaussiano(sigma):
    r = int(np.ceil(3 * sigma))
    ax = np.arange(-r, r + 1, dtype=np.float64)
    g1 = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = np.outer(g1, g1)
    return k / k.sum()


def correlacao2d(img, k):
    H, W = img.shape
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    p = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros((H, W), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * p[i:i + H, j:j + W]
    return out


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()


def gradiente_sobel(img):
    gx = correlacao2d(img, SOBEL_X)
    gy = correlacao2d(img, SOBEL_Y)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0   # orientacao nao-sinalizada [0,180)
    return gx, gy, mag, ang


def hog_celulas(mag, ang, cell=8, bins=9):
    """Histogramas de orientacao por celula, ponderados pela magnitude,
    com voto linear entre os dois bins mais proximos."""
    H, W = mag.shape
    ch, cw = H // cell, W // cell
    mag, ang = mag[:ch * cell, :cw * cell], ang[:ch * cell, :cw * cell]
    larg = 180.0 / bins
    pos = ang / larg - 0.5
    b0f = np.floor(pos)
    frac = pos - b0f
    b0 = b0f.astype(int) % bins
    b1 = (b0 + 1) % bins
    cy = np.repeat(np.arange(ch * cell) // cell, cw * cell).reshape(ch * cell, cw * cell)
    cx = np.tile(np.arange(cw * cell) // cell, (ch * cell, 1))
    hist = np.zeros((ch, cw, bins))
    np.add.at(hist, (cy, cx, b0), mag * (1 - frac))
    np.add.at(hist, (cy, cx, b1), mag * frac)
    return hist


def hog_vetor(hist, bloco=2, eps=1e-6):
    """Normalizacao L2 por blocos 2x2 de celulas -> vetor de caracteristicas."""
    ch, cw, bins = hist.shape
    blocos = []
    for by in range(ch - bloco + 1):
        for bx in range(cw - bloco + 1):
            v = hist[by:by + bloco, bx:bx + bloco].ravel()
            blocos.append(v / np.sqrt((v ** 2).sum() + eps ** 2))
    return np.array(blocos).reshape(ch - bloco + 1, cw - bloco + 1, -1)


def visualizar_hog(hist, cell=8):
    ch, cw, bins = hist.shape
    img = np.zeros((ch * cell, cw * cell))
    m = hist.max() + 1e-12
    for cy in range(ch):
        for cx in range(cw):
            y0, x0 = cy * cell + (cell - 1) / 2, cx * cell + (cell - 1) / 2
            for b in range(bins):
                v = hist[cy, cx, b] / m
                if v < 0.03:
                    continue
                phi = np.deg2rad((b + 0.5) * 180.0 / bins)   # direcao do gradiente
                dx, dy = -np.sin(phi), np.cos(phi)            # borda = perpendicular
                L = v * cell * 0.5
                for t in np.linspace(-L, L, int(4 * cell * 0.5) + 2):
                    py, px = int(round(y0 + t * dy)), int(round(x0 + t * dx))
                    if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
                        img[py, px] = max(img[py, px], v)
    return img


def executar_q2(grays, nomes, sigma, pasta_out, cell=8, bins=9):
    out = {}
    for g, nome in zip(grays, nomes):
        H, W = (g.shape[0] // cell) * cell, (g.shape[1] // cell) * cell
        g = g[:H, :W]
        liso = correlacao2d(g, kernel_gaussiano(sigma))
        gx, gy, mag, ang = gradiente_sobel(liso)
        _, _, mag_bruta, _ = gradiente_sobel(g)
        hist = hog_celulas(mag, ang, cell, bins)
        feats = hog_vetor(hist)
        vis = visualizar_hog(hist, cell)
        hist_global = hist.sum(axis=(0, 1))
        hist_global_n = hist_global / hist_global.sum()
        limiar = 0.2 * mag.max()
        out[nome] = {
            "gray": g, "liso": liso, "gx": gx, "gy": gy, "mag": mag, "ang": ang,
            "mag_bruta": mag_bruta, "hist": hist, "feats": feats.ravel(), "vis": vis,
            "hist_global": hist_global_n,
            "m": {
                "tamanho": f"{H}x{W}",
                "mag_max": float(mag.max()),
                "mag_media_bruta": float(mag_bruta.mean()),
                "mag_media_suave": float(mag.mean()),
                "pct_borda": float((mag > limiar).mean() * 100),
                "celulas": f"{hist.shape[0]}x{hist.shape[1]}",
                "dim_vetor": int(feats.size),
                "esparsidade": float((feats.ravel() < 0.05).mean() * 100),
                "bin_dominante": int(np.argmax(hist_global_n)),
            },
        }
        d = out[nome]
        fig, axs = plt.subplots(2, 4, figsize=(15, 7.6))
        orient = plt.cm.hsv(ang / 180.0)[..., :3] * (mag / (mag.max() + 1e-12))[..., None]
        painel = [
            (g, "Original (cinza)", "gray"), (liso, f"Gaussiano (σ={sigma})", "gray"),
            (gx, "Gradiente Gx (Sobel)", "gray"), (gy, "Gradiente Gy (Sobel)", "gray"),
            (mag_bruta, "Magnitude SEM suavização", "gray"),
            (mag, "Magnitude COM suavização", "gray"),
            (orient, "Orientação (cor) × magnitude (brilho)", None),
            (vis, f"HOG (células {cell}x{cell}, {bins} bins)", "gray"),
        ]
        for ax, (im, t, cm) in zip(axs.ravel(), painel):
            ax.imshow(im, cmap=cm, interpolation="nearest")
            ax.set_title(t, fontsize=10)
            ax.axis("off")
        fig.suptitle(f"Q2 – Canny (passos 1 e 2) + HOG – {nome}", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(pasta_out, f"q2_{nome}.png"), dpi=110)
        plt.close(fig)

    # figura de analise dos vetores de caracteristicas
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    largura = 0.8 / max(len(nomes), 1)
    centros = [f"{int(b * 180 / bins)}-{int((b + 1) * 180 / bins)}" for b in range(bins)]
    for i, nome in enumerate(nomes):
        axs[0].bar(np.arange(bins) + i * largura, out[nome]["hist_global"], largura, label=nome)
    axs[0].set_xticks(np.arange(bins) + 0.4 - largura / 2)
    axs[0].set_xticklabels(centros, rotation=45, fontsize=8)
    axs[0].set_xlabel("orientação do gradiente (graus)")
    axs[0].set_ylabel("fração da magnitude total")
    axs[0].set_title("Histograma global de orientações")
    axs[0].legend(fontsize=8)
    for ax, nome in zip(axs[1:], nomes[:2]):
        ax.plot(out[nome]["feats"], lw=0.4)
        ax.set_title(f"Vetor HOG – {nome} ({out[nome]['m']['dim_vetor']} dim.)", fontsize=10)
        ax.set_xlabel("índice da característica")
        ax.set_ylabel("valor normalizado")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_out, "q2_analise.png"), dpi=110)
    plt.close(fig)

    if len(nomes) >= 2:
        a, b = out[nomes[0]]["hist_global"], out[nomes[1]]["hist_global"]
        out["_similaridade"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return out


# ============================================================================
# Q3 - Marcadores + Watershed (versao simples)
# ============================================================================
def transformada_distancia(b):
    """Distance transform por chanfro 3-4 (duas varreduras), dividido por 3."""
    H, W = b.shape
    INF = 1e9
    d = np.where(b, INF, 0.0).tolist()
    for y in range(H):
        for x in range(W):
            v = d[y][x]
            if v == 0:
                continue
            if y > 0:
                v = min(v, d[y - 1][x] + 3)
                if x > 0:
                    v = min(v, d[y - 1][x - 1] + 4)
                if x < W - 1:
                    v = min(v, d[y - 1][x + 1] + 4)
            if x > 0:
                v = min(v, d[y][x - 1] + 3)
            d[y][x] = v
    for y in range(H - 1, -1, -1):
        for x in range(W - 1, -1, -1):
            v = d[y][x]
            if v == 0:
                continue
            if y < H - 1:
                v = min(v, d[y + 1][x] + 3)
                if x > 0:
                    v = min(v, d[y + 1][x - 1] + 4)
                if x < W - 1:
                    v = min(v, d[y + 1][x + 1] + 4)
            if x < W - 1:
                v = min(v, d[y][x + 1] + 3)
            d[y][x] = v
    d = np.array(d)
    d[d >= INF / 2] = d[d < INF / 2].max() if (d < INF / 2).any() else 0
    return d / 3.0


def maximos_locais(d, r):
    H, W = d.shape
    p = np.pad(d, r, constant_values=-1)
    m = np.ones((H, W), dtype=bool)
    for i in range(2 * r + 1):
        for j in range(2 * r + 1):
            m &= d >= p[i:i + H, j:j + W]
    return m & (d > 0)


def watershed(elev, marcadores):
    """Watershed por inundacao com fila de prioridade (Meyer, versao simples).
    Cada marcador cresce pelos pixels vizinhos em ordem crescente de altitude."""
    H, W = elev.shape
    rot = marcadores.copy()
    heap, cnt = [], 0
    ys, xs = np.nonzero(marcadores)
    for y, x in zip(ys, xs):
        heapq.heappush(heap, (elev[y, x], cnt, y, x))
        cnt += 1
    while heap:
        e, _, y, x = heapq.heappop(heap)
        lab = rot[y, x]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and rot[ny, nx] == 0:
                rot[ny, nx] = lab
                heapq.heappush(heap, (max(e, elev[ny, nx]), cnt, ny, nx))
                cnt += 1
    return rot


def linhas_de_separacao(rot, rot_fundo):
    """Pixels onde duas regioes de objetos diferentes se encontram."""
    L = np.zeros(rot.shape, dtype=bool)
    for a, b, sl_a, sl_b in (
        (rot[:, :-1], rot[:, 1:], (slice(None), slice(0, -1)), (slice(None), slice(1, None))),
        (rot[:-1, :], rot[1:, :], (slice(0, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        dif = (a != b) & (a != rot_fundo) & (b != rot_fundo) & (a > 0) & (b > 0)
        L[sl_a] |= dif
        L[sl_b] |= dif
    return L


def canal_segmentacao(rgb, modo="auto"):
    """Canal usado na limiarizacao do Q3. 'rg' = R-G (destaca objetos avermelhados/rosados)."""
    cinza = para_cinza(rgb)
    croma = rgb.max(axis=2) - rgb.min(axis=2)
    if modo == "auto":
        modo = "rg" if croma.mean() > 40 and (rgb[..., 0] - rgb[..., 1]).std() > 25 else "cinza"
    if modo == "rg":
        c = rgb[..., 0] - rgb[..., 1]
        c = (c - c.min()) / (c.max() - c.min() + 1e-9) * 255
        return c, "R-G"
    if modo == "croma":
        return croma, "croma"
    return cinza, "cinza"


def pipeline_watershed(rgb, gray, cfg, inverter=False):
    fg, t = binarizar(gray, inverter)
    pre = fg.copy()
    if cfg["morf"]:
        se = elemento_estruturante(cfg["k_morf"])
        pre = fechamento(abertura(pre, se), se)
    dist = transformada_distancia(pre)
    dist_s = correlacao2d(dist, kernel_gaussiano(cfg["sigma_dist"])) if cfg["sigma_dist"] > 0 else dist
    picos = maximos_locais(dist_s, cfg["raio"]) & (dist_s >= cfg["frac"] * dist_s.max())
    marc_obj, n = rotular_componentes(picos)
    fundo_label = n + 1
    marcadores = marc_obj.copy()
    fundo_seguro = ~dilatacao(pre, elemento_estruturante(7))        # marcador de fundo
    marcadores[fundo_seguro & (marcadores == 0)] = fundo_label
    rot = watershed(-dist_s, marcadores)
    rot[~pre] = 0                                                   # so objetos
    rot[rot == fundo_label] = 0                                     # objeto sem marcador
    linhas = linhas_de_separacao(rot, fundo_label)
    rot_sep = rot.copy()
    rot_sep[linhas] = 0
    comp_sem_ws, n_cc = rotular_componentes(pre)
    n_ws = len(np.unique(rot_sep[rot_sep > 0]))
    contorno = pre & ~erosao(pre, elemento_estruturante(3))
    overlay = rgb.copy()
    overlay[contorno] = [0, 200, 0]
    overlay[linhas] = [255, 0, 0]
    return {
        "limiar": t, "fg": fg, "pre": pre, "dist": dist_s, "picos": picos,
        "marc": marc_obj, "n_marc": n, "rot": rot_sep, "linhas": linhas,
        "overlay": overlay, "n_cc": n_cc, "n_ws": n_ws,
    }


CONFIGS = {
    "A": dict(nome="A) Sem pré-processamento morfológico", morf=False, k_morf=3,
              sigma_dist=1.0, raio=5, frac=0.5),
    "B": dict(nome="B) Abertura + fechamento (5x5)", morf=True, k_morf=5,
              sigma_dist=1.0, raio=5, frac=0.5),
    "C": dict(nome="C) B + marcadores restritivos (85% do máx.)", morf=True, k_morf=5,
              sigma_dist=1.0, raio=5, frac=0.85),
}


def executar_q3(rgb, nome, pasta_out, inverter=False, canal="auto"):
    gray, nome_canal = canal_segmentacao(rgb, canal)
    res = {k: pipeline_watershed(rgb, gray, c, inverter) for k, c in CONFIGS.items()}
    B = res["B"]
    pal = cores_rotulos(max(B["n_marc"], res["A"]["n_marc"], 1) + 5)

    fig, axs = plt.subplots(2, 4, figsize=(15, 7.4))
    painel = [
        (rgb / 255.0, "Imagem original", None),
        (B["fg"], f"Limiarização canal {nome_canal} (Otsu t={B['limiar']})", "gray"),
        (B["pre"], "Abertura + fechamento 5x5", "gray"),
        (B["dist"], "Transformada de distância", "magma"),
        (np.where(B["picos"][..., None], [255, 255, 0], (B["dist"] / (B["dist"].max() + 1e-9) * 120)[..., None] * np.ones(3)) / 255.0,
         "Máximos locais (picos)", None),
        (colorir_rotulos(engrossar_marcadores(B["marc"]), pal) / 255.0, f"Marcadores ({B['n_marc']})", None),
        (colorir_rotulos(B["rot"], pal) / 255.0, f"Watershed ({B['n_ws']} regiões)", None),
        (B["overlay"] / 255.0, "Resultado: linhas (vermelho) + contorno (verde)", None),
    ]
    for ax, (im, t, cm) in zip(axs.ravel(), painel):
        ax.imshow(im, cmap=cm, interpolation="nearest")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Q3 – Segmentação por marcadores + Watershed – {nome}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_out, "q3_pipeline.png"), dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, k in zip(axs, "ABC"):
        ax.imshow(res[k]["overlay"] / 255.0, interpolation="nearest")
        ax.set_title(f"{CONFIGS[k]['nome']}\nmarcadores={res[k]['n_marc']} | regiões={res[k]['n_ws']}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_out, "q3_comparacao.png"), dpi=110)
    plt.close(fig)

    salvar_imagem(os.path.join(pasta_out, "q3_resultado.png"), B["overlay"])
    res["canal"] = nome_canal
    return res


# ============================================================================
# Imagens de demonstracao (SINTETICAS) - usadas apenas se nao houver imagens
# ============================================================================
def gerar_demo(pasta):
    os.makedirs(pasta, exist_ok=True)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:200, 0:260]

    def ruido_suave(shape, sigma=6, amp=15):
        return correlacao2d(rng.normal(0, 1, shape), kernel_gaussiano(sigma)) * amp * 4

    def manchas(img, claro, escuro, dens=0.02):
        m = rng.random(img.shape)
        img = img.copy()
        img[m < dens] = escuro
        img[m > 1 - dens] = claro
        return img

    # demo 1: dois discos escuros proximos, com ruido tipo "sal e pimenta"
    g = 225 + ruido_suave(yy.shape)
    for cx, cy, r in ((95, 100, 55), (168, 100, 55)):
        g[(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2] = 45
    g = manchas(g + rng.normal(0, 4, g.shape), 235, 30, 0.025)
    salvar_imagem(os.path.join(pasta, "demo_01.png"), np.dstack([g, g, g]))

    # demo 2: retangulos + elipse, com ruido
    g = 220 + ruido_suave(yy.shape)
    g[40:110, 30:100] = 50
    g[120:175, 110:230] = 60
    g[((xx - 60) / 45.0) ** 2 + ((yy - 150) / 28.0) ** 2 < 1] = 55
    g = manchas(g + rng.normal(0, 4, g.shape), 240, 25, 0.03)
    salvar_imagem(os.path.join(pasta, "demo_02.png"), np.dstack([g, g, g]))

    # demo 3: 12 discos laranja que se tocam/sobrepoem (para o watershed)
    H, W = 208, 272
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3))
    img[:] = (22, 22, 34)
    for i in range(3):
        for j in range(4):
            cy = 40 + 64 * i + rng.integers(-5, 6)
            cx = 40 + 64 * j + rng.integers(-5, 6)
            r = 33 + rng.integers(-3, 4)
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            m = d < r
            sombra = 1.0 - 0.45 * (d / r) ** 2
            cor = np.array([235, 130, 30]) * sombra[..., None]
            img[m] = cor[m]
    img += rng.normal(0, 5, img.shape)
    m = rng.random((H, W))
    img[m < 0.02] = (20, 15, 25)       # pontos escuros (dentro dos objetos viram buracos)
    img[m > 0.985] = (240, 150, 60)    # pontos claros no fundo
    salvar_imagem(os.path.join(pasta, "demo_03.png"), img)


# ============================================================================
# Relatorio PDF (reportlab)
# ============================================================================
def gerar_relatorio(caminho_pdf, ctx):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
                                    Table, TableStyle, PageBreak, KeepTogether)

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    pasta_fontes = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    for nome_f, arq in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                        ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")):
        pdfmetrics.registerFont(TTFont(nome_f, os.path.join(pasta_fontes, arq)))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

    ss = getSampleStyleSheet()
    for estilo in ss.byName.values():
        if hasattr(estilo, "fontName"):
            estilo.fontName = "DV-B" if "Bold" in estilo.fontName else "DV"
    corpo = ParagraphStyle("corpo", parent=ss["BodyText"], fontName="DV", fontSize=9.5, leading=14, alignment=TA_JUSTIFY)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="DV-B", fontSize=16, spaceBefore=10, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="DV-B", fontSize=12.5, spaceBefore=8, spaceAfter=4)
    leg = ParagraphStyle("leg", parent=corpo, fontSize=8.5, leading=11, alignment=TA_CENTER,
                         textColor=colors.HexColor("#444444"))
    titulo = ParagraphStyle("tit", parent=ss["Title"], fontName="DV-B", fontSize=20, leading=24)
    centro = ParagraphStyle("cen", parent=corpo, alignment=TA_CENTER)
    aviso = ParagraphStyle("aviso", parent=corpo, backColor=colors.HexColor("#FFF3CD"),
                           borderColor=colors.HexColor("#E0A800"), borderWidth=0.8,
                           borderPadding=6, spaceBefore=6, spaceAfter=10)

    def P(t, s=corpo):
        return Paragraph(t, s)

    def figura(caminho, legenda, largura=17 * cm):
        w, h = Image.open(caminho).size
        return KeepTogether([RLImage(caminho, width=largura, height=largura * h / w),
                             P(legenda, leg), Spacer(1, 6)])

    def tabela(dados, larguras=None):
        t = Table(dados, colWidths=larguras, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4B7C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, -1), "DV"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F8")]),
        ]))
        return t

    S = []
    S += [Spacer(1, 2 * cm), P("Atividade 1 – Processamento de Imagens", titulo),
          P("Morfologia matemática, bordas (Canny/HOG) e segmentação (Watershed)", centro),
          Spacer(1, 12),
          P(f"{DISCIPLINA} – {PROFESSOR}", centro),
          P(f"Aluno: {ALUNO}", centro),
          P(f"Tema do trabalho final: {TEMA}", centro),
          P(datetime.date.today().strftime("%d/%m/%Y"), centro), Spacer(1, 16)]
    if ctx["demo"]:
        S.append(P("<b>Atenção:</b> este relatório foi gerado com imagens <b>sintéticas de demonstração</b> "
                   "(pasta <i>imagens_demo</i>), pois nenhuma imagem do tema foi encontrada em <i>imagens/</i>. "
                   "Para a entrega, coloque as imagens do tema do trabalho final (arte gerada por IA e arte "
                   "humana) em <i>imagens/</i> e execute o script novamente: todo o relatório é regenerado "
                   "com os números e figuras reais.", aviso))

    S += [P("1. Visão geral e regras cumpridas", h1),
          P("Todo o processamento foi implementado manualmente em Python com NumPy. As bibliotecas PIL/OpenCV "
            "foram usadas <b>somente</b> para carregar e salvar imagens. Foram implementados do zero: limiar de "
            "Otsu, componentes conexas, convolução/correlação 2D, filtro gaussiano, operadores de Sobel, "
            "erosão, dilatação, abertura, fechamento, transformada de distância, detecção de máximos locais, "
            "algoritmo Watershed e o descritor HOG. O matplotlib foi usado apenas para montar figuras e o "
            "reportlab para gerar este PDF. As imagens do enunciado não foram usadas."),
          P(f"Para acelerar a execução, as imagens são reduzidas por média de blocos (manual) para no máximo "
            f"{ctx['lado_max']} pixels no maior lado."),
          P("2. Imagens utilizadas", h1)]
    S.append(figura(os.path.join(ctx["out"], "imagens_usadas.png"),
                    "Figura 1 – Imagens usadas. Q1/Q2: duas primeiras; Q3: " + ctx["nome_q3"] + "."))

    # ---------------- Q1
    S += [PageBreak(), P("3. Questão 1 – Morfologia matemática", h1),
          P("<b>Implementação.</b> As imagens em níveis de cinza são binarizadas pelo limiar de Otsu "
            "(histograma + maximização da variância entre classes), com objetos em branco. O elemento "
            "estruturante (EE) é um quadrado k×k. A <b>erosão</b> mantém um pixel em 1 apenas se todos os pixels "
            "cobertos pelo EE forem 1 (AND de todas as versões deslocadas da imagem); a <b>dilatação</b> liga o "
            "pixel se algum pixel coberto for 1 (OR dos deslocamentos). A <b>abertura</b> é construída como "
            "erosão seguida de dilatação, e o <b>fechamento</b> como dilatação seguida de erosão. Foram usados "
            f"EEs de tamanhos {', '.join(f'{k}x{k}' for k in ctx['tamanhos'])} em duas imagens binárias.")]
    for nome, (res, st) in ctx["q1"].items():
        S.append(figura(os.path.join(ctx["out"], f"q1_{nome}.png"),
                        f"Figura – Q1, imagem {nome}: original, erosão, dilatação, abertura e fechamento "
                        f"para cada tamanho de EE."))
        dados = [["Operação", "EE", "Pixels brancos", "Componentes", "Componentes\n< 30 px (ruído)", "Maior\ncomponente (px)"]]
        s0 = st[("original", 0)]
        dados.append(["Original", "-", s0["pixels"], s0["componentes"], s0["ruido"], s0["maior"]])
        nomes_op = {"erosao": "Erosão", "dilatacao": "Dilatação", "abertura": "Abertura", "fechamento": "Fechamento"}
        for k in ctx["tamanhos"]:
            for op in ("erosao", "dilatacao", "abertura", "fechamento"):
                s = st[(op, k)]
                dados.append([nomes_op[op], f"{k}x{k}", s["pixels"], s["componentes"], s["ruido"], s["maior"]])
        S.append(tabela(dados, [3 * cm, 1.6 * cm, 2.8 * cm, 2.6 * cm, 4 * cm, 3.6 * cm]))
        k_min, k_max = ctx["tamanhos"][0], ctx["tamanhos"][-1]
        a_min, a_max = st[(("abertura"), k_min)], st[("abertura", k_max)]
        f_max = st[("fechamento", k_max)]
        S.append(Spacer(1, 4))
        S.append(P(f"<b>Análise ({nome}).</b> A imagem original tem {s0['componentes']} componentes, dos quais "
                   f"{s0['ruido']} são minúsculos (&lt; 30 px), isto é, ruído. Com a abertura, o número de "
                   f"componentes pequenos {variacao(s0['ruido'], a_min['ruido'])} (EE {k_min}x{k_min}) e "
                   f"{variacao(s0['ruido'], a_max['ruido'])} (EE {k_max}x{k_max}); a abertura remove estruturas "
                   f"menores que o EE, e o maior componente {variacao(s0['maior'], a_max['maior'])} pixels com o "
                   f"EE {k_max}x{k_max}, o que mostra o custo de usar um EE grande. No fechamento {k_max}x{k_max} "
                   f"restaram {f_max['ruido']} componentes pequenos e {f_max['componentes']} no total: ele "
                   f"preenche buracos e fendas, mas não elimina ruído branco isolado no fundo e pode fundir "
                   f"objetos próximos. A erosão e a dilatação isoladas alteram a área: com EE {k_max}x{k_max} o "
                   f"total de pixels brancos {variacao(s0['pixels'], st[('erosao', k_max)]['pixels'])} na erosão e "
                   f"{variacao(s0['pixels'], st[('dilatacao', k_max)]['pixels'])} na dilatação."))
    S.append(P("<b>Conclusões gerais.</b> (i) Quanto maior o EE, mais forte o efeito: com 3x3 só o ruído mais fino "
               "é afetado, enquanto com 15x15 detalhes legítimos dos objetos também são perdidos ou deformados "
               "(cantos arredondados, pontes e fendas finas desaparecem). (ii) Para limpar ruído <i>branco</i> "
               "sobre fundo preto, a abertura é a operação adequada; para fechar <i>buracos</i> dentro dos "
               "objetos, o fechamento. (iii) Abertura e fechamento são idempotentes e, diferentemente da erosão e "
               "da dilatação, preservam aproximadamente a área dos objetos. (iv) A escolha do EE deve ser "
               "compatível com o tamanho do ruído e com o menor detalhe que se deseja preservar."))

    # ---------------- Q2
    S += [PageBreak(), P("4. Questão 2 – Canny (suavização + gradiente) e HOG", h1),
          P(f"<b>Implementação.</b> (1) Suavização com filtro gaussiano gerado manualmente (σ = {ctx['sigma']}, "
            f"janela de 2·⌈3σ⌉+1 pixels, normalizado) e aplicado por correlação 2D implementada com somas de "
            f"imagens deslocadas (borda refletida). (2) Gradiente com operadores de Sobel 3x3 implementados "
            f"manualmente: Gx e Gy; magnitude = √(Gx²+Gy²); orientação = atan2(Gy, Gx) reduzida a [0°, 180°) "
            f"(orientação não sinalizada). (3) <b>HOG simplificado</b>: a imagem é dividida em células 8x8; em "
            f"cada célula constrói-se um histograma de 9 bins (20° cada), ponderado pela magnitude, com voto "
            f"linear entre os dois bins mais próximos; os histogramas são normalizados (L2) em blocos de 2x2 "
            f"células com passo de 1 célula, e concatenados no vetor de características.")]
    for nome in ctx["nomes_q12"]:
        S.append(figura(os.path.join(ctx["out"], f"q2_{nome}.png"),
                        f"Figura – Q2, imagem {nome}: etapas do Canny (suavização e gradiente) e visualização do HOG."))
    S.append(figura(os.path.join(ctx["out"], "q2_analise.png"),
                    "Figura – Histograma global de orientações e vetores HOG gerados."))
    dados = [["Imagem", "Tamanho", "Mag. média\nsem suav.", "Mag. média\ncom suav.", "% pixels\n> 20% máx.",
              "Células", "Dim. vetor\nHOG", "% valores\n< 0,05", "Bin\ndominante"]]
    for nome in ctx["nomes_q12"]:
        m = ctx["q2"][nome]["m"]
        b = m["bin_dominante"]
        dados.append([nome, m["tamanho"], f"{m['mag_media_bruta']:.1f}", f"{m['mag_media_suave']:.1f}",
                      f"{m['pct_borda']:.1f}", m["celulas"], m["dim_vetor"], f"{m['esparsidade']:.1f}",
                      f"{b * 20}°-{(b + 1) * 20}°"])
    S.append(tabela(dados, [4.0 * cm, 1.5 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.4 * cm, 1.5 * cm, 1.5 * cm, 2.1 * cm]))
    S.append(Spacer(1, 6))
    for nome in ctx["nomes_q12"]:
        m = ctx["q2"][nome]["m"]
        red = (1 - m["mag_media_suave"] / m["mag_media_bruta"]) * 100
        b = m["bin_dominante"]
        if b in (0, 8):
            dom = "gradientes horizontais (bordas predominantemente verticais)"
        elif b == 4:
            dom = "gradientes verticais (bordas predominantemente horizontais)"
        else:
            dom = "gradientes diagonais (bordas oblíquas)"
        S.append(P(f"<b>Análise ({nome}).</b> A suavização gaussiana reduziu a magnitude média do gradiente em "
                   f"{red:.1f}% (de {m['mag_media_bruta']:.1f} para {m['mag_media_suave']:.1f}), o que corresponde à "
                   f"atenuação de variações de alta frequência de origem de ruído e textura fina; no mapa de "
                   f"magnitude suavizado restam as bordas estruturais, e apenas {m['pct_borda']:.1f}% dos pixels "
                   f"ultrapassam 20% do valor máximo, ou seja, a informação de borda é esparsa e concentrada. "
                   f"O bin de orientação dominante foi {b * 20}°–{(b + 1) * 20}°, indicando {dom}. O vetor HOG tem "
                   f"{m['dim_vetor']} dimensões ({m['celulas']} células → blocos 2x2 com 36 valores) e "
                   f"{m['esparsidade']:.1f}% dos valores são menores que 0,05: regiões lisas geram histogramas "
                   f"quase vazios, enquanto células sobre bordas concentram energia em poucos bins."))
    if "_similaridade" in ctx["q2"]:
        S.append(P(f"<b>Comparação entre as imagens.</b> A similaridade de cosseno entre os histogramas globais de "
                   f"orientação das duas imagens foi {ctx['q2']['_similaridade']:.3f}. Esse tipo de medida é "
                   f"um exemplo de característica que poderá alimentar o trabalho final (diferenças de textura, "
                   f"pinceladas e coerência de bordas entre arte gerada por IA e arte humana), mas dois exemplos "
                   f"isolados não permitem concluir nada sobre a origem da imagem."))
    S.append(P("<b>Interpretação.</b> O HOG representa a imagem como a distribuição local da direção das bordas: "
               "cada célula resume <i>onde</i> há contornos e <i>com que orientação</i>. Por usar apenas "
               "gradientes (não intensidades) e normalização por blocos, é robusto a mudanças de iluminação e "
               "contraste, e preserva a estrutura geométrica da cena; a visualização com segmentos perpendiculares "
               "ao gradiente reproduz o esqueleto das bordas da imagem original."))

    # ---------------- Q3
    S += [PageBreak(), P("5. Questão 3 – Segmentação por marcadores + Watershed", h1),
          P(f"<b>Implementação.</b> <i>Pré-processamento:</i> limiar de Otsu sobre o canal <b>{ctx['q3']['canal']}</b> "
            "(cinza, ou R−G quando o objeto se destaca pela cor) e, na configuração principal, abertura e "
            "fechamento 5x5 para remover ruído e preencher buracos. <i>Transformada de distância:</i> chanfro 3-4 "
            "(duas varreduras), suavizada por gaussiana (σ=1). <i>Marcadores de primeiro plano:</i> máximos locais "
            "da distância (janela 11x11) com valor mínimo de 50% do máximo global; picos vizinhos são fundidos "
            "por rotulação de componentes conexas, gerando um marcador por objeto. <i>Marcador de fundo:</i> pixels "
            "a mais de ~3 px de qualquer objeto. <i>Watershed (versão simples):</i> inundação com fila de prioridade "
            "sobre a altitude −distância; cada marcador cresce pelos vizinhos (4-conectividade) em ordem crescente "
            "de altitude, e as <b>linhas de separação</b> são os pixels onde regiões de objetos distintos se "
            "encontram.")]
    S.append(figura(os.path.join(ctx["out"], "q3_pipeline.png"),
                    "Figura – Q3: etapas do pipeline (configuração B)."))
    S.append(figura(os.path.join(ctx["out"], "q3_comparacao.png"),
                    "Figura – Q3: influência do pré-processamento e da escolha dos marcadores."))
    dados = [["Configuração", "Marcadores", "Componentes sem watershed", "Regiões com watershed"]]
    for k in "ABC":
        r = ctx["q3"][k]
        dados.append([CONFIGS[k]["nome"], r["n_marc"], r["n_cc"], r["n_ws"]])
    S.append(tabela(dados, [8 * cm, 2.6 * cm, 3.6 * cm, 3.4 * cm]))
    A, B, C = ctx["q3"]["A"], ctx["q3"]["B"], ctx["q3"]["C"]
    S.append(Spacer(1, 4))
    partes = [f"<b>Análise.</b> Sem Watershed, a rotulação de componentes conexas enxerga {B['n_cc']} "
              f"componente(s) na imagem pré-processada (B), pois objetos encostados se fundem numa única região. "
              f"Com marcadores + Watershed o resultado passa a {B['n_ws']} regiões, separadas por linhas "
              f"posicionadas nos 'pescoços' entre os objetos, onde a transformada de distância forma vales."]
    if A["n_ws"] != B["n_ws"]:
        partes.append(f"O pré-processamento influenciou diretamente a contagem: sem morfologia (A) foram "
                      f"{A['n_marc']} marcadores e {A['n_ws']} regiões, contra {B['n_marc']} e {B['n_ws']} com "
                      f"abertura + fechamento (B); ruído e buracos criam mínimos falsos na distância e levam a "
                      f"<b>sobre-segmentação</b> (ou a divisões incorretas).")
    else:
        partes.append(f"Nesta imagem a contagem não mudou entre A e B ({A['n_ws']} regiões), mas o pré-processamento "
                      f"alterou a máscara: em A havia {A['n_cc']} componente(s) conexo(s) e em B {B['n_cc']}, pois "
                      f"o fechamento 5x5 preenche o ruído interno, porém também pode unir objetos pelas "
                      f"fendas estreitas entre eles; é um compromisso entre limpar a máscara e preservar a "
                      f"separação natural. Em imagens mais ruidosas, a ausência de morfologia tende a gerar "
                      f"mínimos falsos e <b>sobre-segmentação</b>.")
    if C["n_ws"] < B["n_ws"]:
        partes.append(f"Com marcadores muito restritivos (C) restaram {C['n_marc']} marcadores e {C['n_ws']} "
                      f"regiões: objetos cujo pico de distância é menor que o limiar ficam sem marcador e são "
                      f"perdidos ou absorvidos (<b>sub-segmentação</b>).")
    else:
        partes.append(f"Com marcadores mais restritivos (C) o resultado foi de {C['n_marc']} marcadores e "
                      f"{C['n_ws']} regiões; limiares altos demais tendem a descartar objetos menores "
                      f"(<b>sub-segmentação</b>), enquanto limiares baixos demais geram marcadores extras.")
    S.append(Spacer(1, 4))
    S.append(P(" ".join(partes)))
    S.append(P("<b>Limitações.</b> O método baseado em distância funciona bem para objetos convexos, de tamanho "
               "semelhante e com pescoço visível entre eles; objetos muito sobrepostos, alongados ou irregulares "
               "(comuns em pinceladas e texturas artísticas) podem exigir marcadores melhores (por exemplo, "
               "combinar cor/gradiente) ou outra altitude para a inundação, como o gradiente da imagem."))

    S += [P("6. Conclusão", h1),
          P("A atividade mostrou que (i) operações morfológicas são ferramentas simples e eficazes de limpeza de "
            "imagens binárias, mas seu efeito depende diretamente do tamanho do elemento estruturante; (ii) o "
            "gradiente computado após suavização gaussiana destaca bordas estruturais, e o HOG transforma essas "
            "bordas num vetor compacto e invariante a iluminação, útil para tarefas de classificação como a do "
            "trabalho final; e (iii) o Watershed controlado por marcadores separa objetos adjacentes, mas a qualidade "
            "do resultado é dominada pelo pré-processamento e pela definição dos marcadores."),
          P("<b>Como executar:</b> <i>python atividade_pi.py --imgs imagens --out saida</i> "
            "(dependências: numpy, pillow, matplotlib, reportlab).")]

    doc = SimpleDocTemplate(caminho_pdf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Atividade 1 - Processamento de Imagens", author=ALUNO)
    doc.build(S)


# ============================================================================
# main
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", default="imagens", help="pasta com as imagens do tema")
    ap.add_argument("--out", default="saida", help="pasta de saida")
    ap.add_argument("--max-side", type=int, default=256, help="maior lado apos reducao")
    ap.add_argument("--sigma", type=float, default=1.4, help="sigma do gaussiano (Q2)")
    ap.add_argument("--invert", action="store_true", help="inverte polaridade da binarizacao")
    ap.add_argument("--q3-canal", default="auto", choices=["auto", "cinza", "rg", "croma"],
                    help="canal usado na limiarizacao do Q3")
    ap.add_argument("--pdf", default="relatorio_atividade1_PI.pdf")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    arquivos = sorted(p for p in glob.glob(os.path.join(args.imgs, "*"))
                      if p.lower().endswith(EXTENSOES))
    demo = False
    if not arquivos:
        demo = True
        print("[aviso] Nenhuma imagem em '%s'. Gerando imagens SINTETICAS de demonstracao." % args.imgs)
        gerar_demo("imagens_demo")
        arquivos = sorted(glob.glob(os.path.join("imagens_demo", "*.png")))
    while len(arquivos) < 3:
        arquivos.append(arquivos[len(arquivos) % max(1, len(arquivos))])
    nomes = [os.path.splitext(os.path.basename(p))[0] for p in arquivos]
    rgbs = [reduzir(carregar_imagem(p), args.max_side) for p in arquivos]
    grays = [para_cinza(r) for r in rgbs]

    # figura com as imagens usadas
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, i in zip(axs, range(3)):
        ax.imshow(rgbs[i].astype(np.uint8))
        ax.set_title(nomes[i], fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "imagens_usadas.png"), dpi=110)
    plt.close(fig)

    tamanhos = [3, 5, 15]
    print("[Q1] morfologia...")
    bins = [binarizar(grays[i], args.invert)[0] for i in range(2)]
    q1 = executar_q1(bins, nomes[:2], tamanhos, args.out)
    print("[Q2] Canny + HOG...")
    q2 = executar_q2(grays[:2], nomes[:2], args.sigma, args.out)
    print("[Q3] marcadores + watershed...")
    q3 = executar_q3(rgbs[2], nomes[2], args.out, args.invert, args.q3_canal)

    print("[PDF] gerando relatorio...")
    ctx = dict(out=args.out, demo=demo, lado_max=args.max_side, tamanhos=tamanhos, sigma=args.sigma,
               q1=q1, q2=q2, q3=q3, nomes_q12=nomes[:2], nome_q3=nomes[2])
    gerar_relatorio(args.pdf, ctx)
    print("Pronto:", args.pdf, "| figuras em", args.out)
    for k in "ABC":
        print(f"  Q3 config {k}: marcadores={q3[k]['n_marc']} cc={q3[k]['n_cc']} watershed={q3[k]['n_ws']}")


if __name__ == "__main__":
    main()
