import csv
import math
import os
import random
import shutil
import subprocess

# Base directory and dataset path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(
    BASE_DIR,
    "forty+soybean+cultivars+from+subsequent+harvests",
    "data.csv",
)

# Feature columns (excluding target variable 'GY' and identifiers)
FEATURES = ["PH", "IFP", "NLP", "NGP", "NGL", "NS", "MHG"]
TARGET = "GY"


def read_dataset(path, feature_cols):
    rows = []
    seasons = []
    targets = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append([float(row[c]) for c in feature_cols])
            seasons.append(int(row["Season"]))
            targets.append(float(row[TARGET]))
    return rows, seasons, targets


def read_metadata(path):
    meta = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            meta.append({
                "obs": idx,
                "season": int(row["Season"]),
                "cultivar": row["Cultivar"],
                "rep": int(row["Repetition"]),
            })
    return meta


def calculate_matrices(rows, feature_cols):
    n = len(rows)
    p = len(feature_cols)
    means = [sum(rows[i][j] for i in range(n)) / n for j in range(p)]

    # Sample covariance matrix (n - 1)
    cov_matrix = [[0.0] * p for _ in range(p)]
    for j1 in range(p):
        for j2 in range(j1, p):
            cov = sum(
                (rows[i][j1] - means[j1]) * (rows[i][j2] - means[j2])
                for i in range(n)
            ) / (n - 1)
            cov_matrix[j1][j2] = cov
            cov_matrix[j2][j1] = cov

    stds = [math.sqrt(cov_matrix[j][j]) for j in range(p)]

    # Pearson correlation matrix
    corr_matrix = [[0.0] * p for _ in range(p)]
    for j1 in range(p):
        for j2 in range(p):
            denom = stds[j1] * stds[j2]
            corr_matrix[j1][j2] = cov_matrix[j1][j2] / denom if denom != 0 else 0.0

    # Centered data for Covariance PCA, Standardized data for Correlation PCA
    centered_data = [
        [rows[i][j] - means[j] for j in range(p)]
        for i in range(n)
    ]
    standardized_data = [
        [(rows[i][j] - means[j]) / stds[j] for j in range(p)]
        for i in range(n)
    ]

    return means, stds, cov_matrix, corr_matrix, centered_data, standardized_data


def eigen_decomposition(matrix, tol=1e-12, max_iter=1000):
    # Jacobi eigenvalue algorithm for symmetric matrices
    p = len(matrix)
    A = [row[:] for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]

    for _ in range(max_iter):
        max_val = 0.0
        k, l = 0, 1
        for i in range(p):
            for j in range(i + 1, p):
                if abs(A[i][j]) > max_val:
                    max_val = abs(A[i][j])
                    k, l = i, j
        if max_val < tol:
            break

        diff = A[l][l] - A[k][k]
        if abs(A[k][l]) < abs(diff) * 1e-36:
            t = A[k][l] / diff
        else:
            phi = diff / (2.0 * A[k][l])
            t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
            if phi < 0.0:
                t = -t

        c = 1.0 / math.sqrt(t * t + 1.0)
        s = t * c
        tau = s / (1.0 + c)
        h = t * A[k][l]

        A[k][k] -= h
        A[l][l] += h
        A[k][l] = 0.0
        A[l][k] = 0.0

        for i in range(k):
            g = A[i][k]
            h_val = A[i][l]
            A[i][k] = g - s * (h_val + g * tau)
            A[i][l] = h_val + s * (g - h_val * tau)
            A[k][i] = A[i][k]
            A[l][i] = A[i][l]

        for i in range(k + 1, l):
            g = A[k][i]
            h_val = A[i][l]
            A[k][i] = g - s * (h_val + g * tau)
            A[i][l] = h_val + s * (g - h_val * tau)
            A[i][k] = A[k][i]
            A[l][i] = A[i][l]

        for i in range(l + 1, p):
            g = A[k][i]
            h_val = A[l][i]
            A[k][i] = g - s * (h_val + g * tau)
            A[l][i] = h_val + s * (g - h_val * tau)
            A[i][k] = A[k][i]
            A[i][l] = A[l][i]

        for i in range(p):
            g = V[i][k]
            h_val = V[i][l]
            V[i][k] = g - s * (h_val + g * tau)
            V[i][l] = h_val + s * (g - h_val * tau)

    eigenvalues = [A[i][i] for i in range(p)]
    eigenvectors = [[V[row][col] for row in range(p)] for col in range(p)]

    # Sort eigenvalues and eigenvectors in descending order
    order = sorted(range(p), key=lambda idx: eigenvalues[idx], reverse=True)
    sorted_vals = [max(0.0, eigenvalues[idx]) for idx in order]
    sorted_vecs = []
    for idx in order:
        vec = eigenvectors[idx]
        max_comp = max(range(p), key=lambda r: abs(vec[r]))
        if vec[max_comp] < 0:
            vec = [-x for x in vec]
        sorted_vecs.append(vec)

    return sorted_vals, sorted_vecs


def run_pca(matrix, data_rows, stds, is_corr):
    p = len(matrix)
    eigenvalues, eigenvectors = eigen_decomposition(matrix)
    total_var = sum(eigenvalues)
    explained_pct = [(val / total_var) * 100.0 for val in eigenvalues]

    cum_pct = []
    acc = 0.0
    for pct in explained_pct:
        acc += pct
        cum_pct.append(acc)

    # Factor loadings (correlations between variables and PCs)
    factor_loadings = [[0.0] * p for _ in range(p)]
    for k in range(p):
        sqrt_lam = math.sqrt(eigenvalues[k])
        for i in range(p):
            if is_corr:
                factor_loadings[i][k] = eigenvectors[k][i] * sqrt_lam
            else:
                factor_loadings[i][k] = (eigenvectors[k][i] * sqrt_lam) / stds[i]

    # Principal component scores
    scores = []
    for row in data_rows:
        row_scores = [
            sum(row[j] * eigenvectors[k][j] for j in range(p))
            for k in range(p)
        ]
        scores.append(row_scores)

    return {
        "eigenvalues": eigenvalues,
        "explained_pct": explained_pct,
        "cumulative_pct": cum_pct,
        "eigenvectors": eigenvectors,
        "factor_loadings": factor_loadings,
        "scores": scores,
    }


def export_png(svg_lines, output_png, size_px=1200):
    svg_path = output_png.replace(".png", ".svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))

    out_dir = os.path.dirname(os.path.abspath(output_png))
    subprocess.run(
        ["qlmanage", "-t", "-s", str(size_px), "-o", out_dir, svg_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    ql_png = svg_path + ".png"
    if os.path.exists(ql_png):
        shutil.move(ql_png, output_png)
        os.remove(svg_path)


def interpolate_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def get_heatmap_color(val, vmin, vmax):
    blue = (43, 92, 170)
    light_blue = (158, 202, 225)
    white = (247, 247, 247)
    light_red = (252, 174, 145)
    red = (185, 29, 45)

    if val < 0 and vmin < 0:
        ratio = min(1.0, abs(val) / abs(vmin))
        rgb = interpolate_color(white, light_blue, ratio * 2.0) if ratio < 0.5 else interpolate_color(light_blue, blue, (ratio - 0.5) * 2.0)
    elif val > 0 and vmax > 0:
        ratio = min(1.0, val / vmax)
        rgb = interpolate_color(white, light_red, ratio * 2.0) if ratio < 0.5 else interpolate_color(light_red, red, (ratio - 0.5) * 2.0)
    else:
        rgb = white

    bg_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    text_hex = "#ffffff" if luminance < 145 else "#1e293b"
    return bg_hex, text_hex


def plot_matrix_heatmap(matrix, cols, title, subtitle, output_png, is_corr=True):
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        arr = np.array(matrix)
        fig, ax = plt.subplots(figsize=(8, 6.5), dpi=200)
        if is_corr:
            im = ax.imshow(arr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        else:
            max_abs = np.max(np.abs(arr))
            im = ax.imshow(arr, cmap="coolwarm", vmin=-max_abs, vmax=max_abs)

        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=11, fontweight="bold")
        ax.set_yticklabels(cols, fontsize=11, fontweight="bold")
        ax.set_title(f"{title}\n{subtitle}", fontsize=13, fontweight="bold", pad=15)

        for i in range(len(cols)):
            for j in range(len(cols)):
                val = arr[i, j]
                txt = f"{val:.2f}" if abs(val) < 100 else f"{val:.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=10)

        fig.colorbar(im, ax=ax, shrink=0.82)
        fig.tight_layout()
        fig.savefig(output_png, dpi=200)
        plt.close(fig)
        return
    except ImportError:
        pass

    size = 900
    n = len(cols)
    grid_x = 120
    grid_y = 140
    cell_size = 92
    grid_size = n * cell_size

    all_vals = [matrix[r][c] for r in range(n) for c in range(n)]
    if is_corr:
        vmin, vmax = -1.0, 1.0
    else:
        vmin = -math.log1p(max(abs(v) for v in all_vals))
        vmax = math.log1p(max(abs(v) for v in all_vals))

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        f'  <rect width="{size}" height="{size}" fill="#ffffff"/>',
        f'  <text x="{size // 2}" y="58" font-family="Helvetica, Arial, sans-serif" font-size="26" font-weight="bold" fill="#0f172a" text-anchor="middle">{title}</text>',
        f'  <text x="{size // 2}" y="88" font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#475569" text-anchor="middle">{subtitle}</text>',
    ]

    for idx, col in enumerate(cols):
        cx = grid_x + idx * cell_size + cell_size / 2
        cy = grid_y + idx * cell_size + cell_size / 2
        svg_lines.append(
            f'  <text x="{cx}" y="{grid_y - 16}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#1e293b" text-anchor="middle">{col}</text>'
        )
        svg_lines.append(
            f'  <text x="{cx}" y="{grid_y + grid_size + 28}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#1e293b" text-anchor="middle">{col}</text>'
        )
        svg_lines.append(
            f'  <text x="{grid_x - 16}" y="{cy + 6}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#1e293b" text-anchor="end">{col}</text>'
        )

    for i in range(n):
        for j in range(n):
            val = matrix[i][j]
            if is_corr:
                scaled_val = val
                val_str = f"{val:.2f}"
            else:
                scaled_val = math.copysign(math.log1p(abs(val)), val)
                val_str = f"{val:.1f}" if abs(val) >= 100 else f"{val:.2f}"

            bg_hex, text_hex = get_heatmap_color(scaled_val, vmin, vmax)
            x = grid_x + j * cell_size
            y = grid_y + i * cell_size
            svg_lines.append(
                f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" fill="{bg_hex}" stroke="#e2e8f0" stroke-width="1.5"/>'
            )
            svg_lines.append(
                f'  <text x="{x + cell_size / 2}" y="{y + cell_size / 2 + 6}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="{text_hex}" text-anchor="middle">{val_str}</text>'
            )

    svg_lines.append(
        f'  <rect x="{grid_x}" y="{grid_y}" width="{grid_size}" height="{grid_size}" fill="none" stroke="#334155" stroke-width="2"/>'
    )

    cb_x = grid_x + grid_size + 38
    cb_y = grid_y
    cb_w = 24
    cb_h = grid_size
    steps = 100
    step_h = cb_h / steps
    for s in range(steps):
        frac = 1.0 - (s / (steps - 1))
        c_val = vmin + frac * (vmax - vmin)
        bg_hex, _ = get_heatmap_color(c_val, vmin, vmax)
        sy = cb_y + s * step_h
        svg_lines.append(
            f'  <rect x="{cb_x}" y="{sy:.2f}" width="{cb_w}" height="{step_h + 1:.2f}" fill="{bg_hex}" stroke="none"/>'
        )
    svg_lines.append(
        f'  <rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" fill="none" stroke="#334155" stroke-width="1.5"/>'
    )

    if is_corr:
        ticks = [(0.0, "1.00"), (0.25, "0.50"), (0.50, "0.00"), (0.75, "-0.50"), (1.0, "-1.00")]
    else:
        max_raw = max(abs(v) for v in all_vals)
        ticks = [(0.0, f"+{max_raw:.0f}"), (0.25, "+100"), (0.50, "0"), (0.75, "-10"), (1.0, f"-{max_raw:.0f}")]

    for frac, label in ticks:
        ty = cb_y + frac * cb_h
        svg_lines.append(
            f'  <line x1="{cb_x + cb_w}" y1="{ty}" x2="{cb_x + cb_w + 6}" y2="{ty}" stroke="#334155" stroke-width="1.5"/>'
        )
        svg_lines.append(
            f'  <text x="{cb_x + cb_w + 10}" y="{ty + 5}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#334155">{label}</text>'
        )

    svg_lines.append("</svg>")
    export_png(svg_lines, output_png)


def plot_scree(pca_res, title, subtitle, output_png):
    width, height = 900, 900
    plot_x, plot_y = 110, 175
    plot_w, plot_h = 720, 560

    explained = pca_res["explained_pct"]
    cum_pct = pca_res["cumulative_pct"]
    eigenvalues = pca_res["eigenvalues"]
    p = len(explained)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width // 2}" y="68" font-family="Helvetica, Arial, sans-serif" font-size="26" font-weight="bold" fill="#0f172a" text-anchor="middle">{title}</text>',
        f'  <text x="{width // 2}" y="102" font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#475569" text-anchor="middle">{subtitle}</text>',
    ]

    for pct_tick in [0, 20, 40, 60, 80, 90, 95, 100]:
        y = plot_y + plot_h - (pct_tick / 100.0) * plot_h
        is_thresh = pct_tick in (90, 95)
        stroke = "#dc2626" if is_thresh else "#e2e8f0"
        dash = ' stroke-dasharray="6,4"' if is_thresh else ""
        svg.append(
            f'  <line x1="{plot_x}" y1="{y:.1f}" x2="{plot_x + plot_w}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1.5"{dash}/>'
        )
        label_color = "#dc2626" if is_thresh else "#475569"
        font_w = ' font-weight="bold"' if is_thresh else ""
        svg.append(
            f'  <text x="{plot_x - 14}" y="{y + 5:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="13"{font_w} fill="{label_color}" text-anchor="end">{pct_tick}%</text>'
        )

    svg.append(
        f'  <text x="38" y="{plot_y + plot_h / 2}" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="bold" fill="#1e293b" text-anchor="middle" transform="rotate(-90 38 {plot_y + plot_h / 2})">Explained Variance (%)</text>'
    )
    svg.append(
        f'  <text x="{plot_x + plot_w / 2}" y="{plot_y + plot_h + 80}" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="bold" fill="#1e293b" text-anchor="middle">Principal Component</text>'
    )

    col_w = plot_w / p
    bar_w = col_w * 0.48
    cum_points = []

    for i in range(p):
        cx = plot_x + (i + 0.5) * col_w
        bar_h = (explained[i] / 100.0) * plot_h
        bx = cx - bar_w / 2
        by = plot_y + plot_h - bar_h

        svg.append(
            f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.5, bar_h):.1f}" fill="#3b82f6" fill-opacity="0.82" rx="3"/>'
        )
        if i > 0:
            svg.append(
                f'  <text x="{cx:.1f}" y="{by - 8:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#1d4ed8" text-anchor="middle">{explained[i]:.1f}%</text>'
            )
        else:
            svg.append(
                f'  <text x="{cx:.1f}" y="{by + 24:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#ffffff" text-anchor="middle">{explained[i]:.1f}%</text>'
            )

        svg.append(
            f'  <text x="{cx:.1f}" y="{plot_y + plot_h + 26}" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1e293b" text-anchor="middle">PC{i + 1}</text>'
        )
        lam_str = f"λ={eigenvalues[i]:.1f}" if eigenvalues[i] >= 10 else f"λ={eigenvalues[i]:.2f}"
        svg.append(
            f'  <text x="{cx:.1f}" y="{plot_y + plot_h + 46}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#64748b" text-anchor="middle">({lam_str})</text>'
        )

        cy_cum = plot_y + plot_h - (cum_pct[i] / 100.0) * plot_h
        cum_points.append((cx, cy_cum, cum_pct[i]))

    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in cum_points)
    svg.append(
        f'  <polyline points="{poly_str}" fill="none" stroke="#ea580c" stroke-width="3.2"/>'
    )
    for x, y, pct in cum_points:
        svg.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="#ea580c" stroke="#ffffff" stroke-width="2"/>'
        )
        svg.append(
            f'  <text x="{x:.1f}" y="{y - 12:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#c2410c" text-anchor="middle">{pct:.1f}%</text>'
        )

    svg.append(
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#334155" stroke-width="2"/>'
    )

    # Legend box placed in middle-right open space (above low bars, below cumulative line)
    leg_x, leg_y = plot_x + plot_w - 255, plot_y + plot_h - 215
    svg.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="235" height="82" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>'
    )
    svg.append(
        f'  <rect x="{leg_x + 14}" y="{leg_y + 14}" width="18" height="14" fill="#3b82f6" fill-opacity="0.82" rx="2"/>'
    )
    svg.append(
        f'  <text x="{leg_x + 42}" y="{leg_y + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Individual Variance (%)</text>'
    )
    svg.append(
        f'  <line x1="{leg_x + 14}" y1="{leg_y + 45}" x2="{leg_x + 32}" y2="{leg_y + 45}" stroke="#ea580c" stroke-width="3"/>'
    )
    svg.append(
        f'  <circle cx="{leg_x + 23}" cy="{leg_y + 45}" r="4.5" fill="#ea580c"/>'
    )
    svg.append(
        f'  <text x="{leg_x + 42}" y="{leg_y + 50}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Cumulative Variance (%)</text>'
    )
    svg.append(
        f'  <line x1="{leg_x + 14}" y1="{leg_y + 66}" x2="{leg_x + 32}" y2="{leg_y + 66}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>'
    )
    svg.append(
        f'  <text x="{leg_x + 42}" y="{leg_y + 70}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#dc2626">90% / 95% Thresholds</text>'
    )

    svg.append("</svg>")
    export_png(svg, output_png)


def plot_pca_2d(pca_res, seasons, feature_cols, title, subtitle, output_png):
    width, height = 900, 900
    plot_x, plot_y = 115, 160
    plot_w, plot_h = 720, 620

    scores = pca_res["scores"]
    explained = pca_res["explained_pct"]
    loadings = pca_res["factor_loadings"]

    xs = [s[0] for s in scores]
    ys = [s[1] for s in scores]

    max_x = max(max(abs(v) for v in xs) * 1.15, 1e-6)
    max_y = max(max(abs(v) for v in ys) * 1.15, 1e-6)

    def to_px(x_val, y_val):
        px = plot_x + ((x_val + max_x) / (2.0 * max_x)) * plot_w
        py = plot_y + plot_h - ((y_val + max_y) / (2.0 * max_y)) * plot_h
        return px, py

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width // 2}" y="66" font-family="Helvetica, Arial, sans-serif" font-size="25" font-weight="bold" fill="#0f172a" text-anchor="middle">{title}</text>',
        f'  <text x="{width // 2}" y="98" font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#475569" text-anchor="middle">{subtitle}</text>',
    ]

    for i in range(-4, 5):
        frac = i / 4.0
        xv = frac * max_x
        yv = frac * max_y
        px, _ = to_px(xv, 0.0)
        _, py = to_px(0.0, yv)

        stroke = "#94a3b8" if i == 0 else "#e2e8f0"
        sw = "2" if i == 0 else "1.2"
        dash = ' stroke-dasharray="5,4"' if i == 0 else ""

        svg.append(
            f'  <line x1="{px:.1f}" y1="{plot_y}" x2="{px:.1f}" y2="{plot_y + plot_h}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        svg.append(
            f'  <line x1="{plot_x}" y1="{py:.1f}" x2="{plot_x + plot_w}" y2="{py:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )

        x_lbl = f"{xv:.0f}" if max_x >= 20 else f"{xv:.2f}"
        y_lbl = f"{yv:.0f}" if max_y >= 20 else f"{yv:.2f}"
        svg.append(
            f'  <text x="{px:.1f}" y="{plot_y + plot_h + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569" text-anchor="middle">{x_lbl}</text>'
        )
        svg.append(
            f'  <text x="{plot_x - 12}" y="{py + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569" text-anchor="end">{y_lbl}</text>'
        )

    for (s, season) in zip(scores, seasons):
        px, py = to_px(s[0], s[1])
        color = "#2563eb" if season == 1 else "#16a34a"
        svg.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.0" fill="{color}" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.9"/>'
        )

    cx0, cy0 = to_px(0.0, 0.0)
    svg.append(
        '  <defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker></defs>'
    )
    for j, col in enumerate(feature_cols):
        lx = loadings[j][0]
        ly = loadings[j][1]
        if math.hypot(lx, ly) < 0.12:
            continue
        ax, ay = to_px(lx * max_x * 0.78, ly * max_y * 0.78)
        svg.append(
            f'  <line x1="{cx0:.1f}" y1="{cy0:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arrow)"/>'
        )
        tx, ty = to_px(lx * max_x * 0.86, ly * max_y * 0.86)
        # Keep labels clear of the horizontal PC2=0 axis and nearby arrows
        if 0.0 <= ly < 0.08:
            ty -= 14.0
        elif -0.08 < ly < 0.0:
            ty += 12.0
        svg.append(
            f'  <text x="{tx:.1f}" y="{ty + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#b91c1c" text-anchor="middle">{col}</text>'
        )

    svg.append(
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#334155" stroke-width="2"/>'
    )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2}" y="{plot_y + plot_h + 68}" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="bold" fill="#0f172a" text-anchor="middle">PC1 ({explained[0]:.2f}% Explained Variance)</text>'
    )
    svg.append(
        f'  <text x="36" y="{plot_y + plot_h / 2}" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="bold" fill="#0f172a" text-anchor="middle" transform="rotate(-90 36 {plot_y + plot_h / 2})">PC2 ({explained[1]:.2f}% Explained Variance)</text>'
    )

    leg_x, leg_y = plot_x + 18, plot_y + 18
    svg.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="180" height="86" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>'
    )
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 22}" r="5.5" fill="#2563eb" fill-opacity="0.8"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 1 (n=160)</text>')
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 46}" r="5.5" fill="#16a34a" fill-opacity="0.8"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 50}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 2 (n=160)</text>')
    svg.append(f'  <line x1="{leg_x + 12}" y1="{leg_y + 68}" x2="{leg_x + 28}" y2="{leg_y + 68}" stroke="#dc2626" stroke-width="2.2"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 72}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#b91c1c">Feature Loadings</text>')

    svg.append("</svg>")
    export_png(svg, output_png)


def plot_pca_3d(pca_res, seasons, title, subtitle, output_png):
    width, height = 900, 900
    cx_center, cy_center = 450, 485
    scale = 215.0

    scores = pca_res["scores"]
    explained = pca_res["explained_pct"]

    xs = [s[0] for s in scores]
    ys = [s[1] for s in scores]
    zs = [s[2] for s in scores]

    max_x = max(max(abs(v) for v in xs) * 1.1, 1e-6)
    max_y = max(max(abs(v) for v in ys) * 1.1, 1e-6)
    max_z = max(max(abs(v) for v in zs) * 1.1, 1e-6)

    az = math.radians(38.0)
    el = math.radians(24.0)

    def project_3d(u, v, w):
        x_rot = u * math.cos(az) - v * math.sin(az)
        y_rot = u * math.sin(az) + v * math.cos(az)
        px = cx_center + scale * x_rot
        py = cy_center - scale * (w * math.cos(el) - y_rot * math.sin(el))
        depth = y_rot * math.cos(el) + w * math.sin(el)
        return px, py, depth

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width // 2}" y="66" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#0f172a" text-anchor="middle">{title}</text>',
        f'  <text x="{width // 2}" y="98" font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#475569" text-anchor="middle">{subtitle}</text>',
    ]

    grid_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]

    for t in grid_ticks:
        p1 = project_3d(t, -1.0, -1.0)
        p2 = project_3d(t, 1.0, -1.0)
        svg.append(f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#e2e8f0" stroke-width="1.2"/>')
        p3 = project_3d(-1.0, t, -1.0)
        p4 = project_3d(1.0, t, -1.0)
        svg.append(f'  <line x1="{p3[0]:.1f}" y1="{p3[1]:.1f}" x2="{p4[0]:.1f}" y2="{p4[1]:.1f}" stroke="#e2e8f0" stroke-width="1.2"/>')

    for t in grid_ticks:
        p1 = project_3d(-1.0, t, -1.0)
        p2 = project_3d(-1.0, t, 1.0)
        svg.append(f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#f1f5f9" stroke-width="1.2"/>')
        p3 = project_3d(-1.0, -1.0, t)
        p4 = project_3d(-1.0, 1.0, t)
        svg.append(f'  <line x1="{p3[0]:.1f}" y1="{p3[1]:.1f}" x2="{p4[0]:.1f}" y2="{p4[1]:.1f}" stroke="#f1f5f9" stroke-width="1.2"/>')

    for t in grid_ticks:
        p1 = project_3d(t, 1.0, -1.0)
        p2 = project_3d(t, 1.0, 1.0)
        svg.append(f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#f1f5f9" stroke-width="1.2"/>')
        p3 = project_3d(-1.0, 1.0, t)
        p4 = project_3d(1.0, 1.0, t)
        svg.append(f'  <line x1="{p3[0]:.1f}" y1="{p3[1]:.1f}" x2="{p4[0]:.1f}" y2="{p4[1]:.1f}" stroke="#f1f5f9" stroke-width="1.2"/>')

    o_u1, o_u2 = project_3d(-1.0, 0.0, 0.0), project_3d(1.05, 0.0, 0.0)
    o_v1, o_v2 = project_3d(0.0, -1.0, 0.0), project_3d(0.0, 1.05, 0.0)
    o_w1, o_w2 = project_3d(0.0, 0.0, -1.0), project_3d(0.0, 0.0, 1.05)

    svg.append(f'  <line x1="{o_u1[0]:.1f}" y1="{o_u1[1]:.1f}" x2="{o_u2[0]:.1f}" y2="{o_u2[1]:.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4"/>')
    svg.append(f'  <line x1="{o_v1[0]:.1f}" y1="{o_v1[1]:.1f}" x2="{o_v2[0]:.1f}" y2="{o_v2[1]:.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4"/>')
    svg.append(f'  <line x1="{o_w1[0]:.1f}" y1="{o_w1[1]:.1f}" x2="{o_w2[0]:.1f}" y2="{o_w2[1]:.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4"/>')

    box_edges = [
        ((-1, -1, -1), (1, -1, -1)),
        ((1, -1, -1), (1, 1, -1)),
        ((-1, -1, -1), (-1, 1, -1)),
        ((-1, 1, -1), (1, 1, -1)),
        ((-1, -1, -1), (-1, -1, 1)),
        ((1, -1, -1), (1, -1, 1)),
        ((1, 1, -1), (1, 1, 1)),
        ((-1, 1, -1), (-1, 1, 1)),
        ((-1, -1, 1), (1, -1, 1)),
        ((1, -1, 1), (1, 1, 1)),
        ((-1, -1, 1), (-1, 1, 1)),
        ((-1, 1, 1), (1, 1, 1)),
    ]
    for c1, c2 in box_edges:
        p1 = project_3d(*c1)
        p2 = project_3d(*c2)
        svg.append(f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#94a3b8" stroke-width="1.5"/>')

    for frac in [-1.0, 0.0, 1.0]:
        p_u = project_3d(frac, -1.0, -1.0)
        val_u = frac * max_x
        lbl_u = f"{val_u:.0f}" if max_x >= 20 else f"{val_u:.1f}"
        svg.append(f'  <text x="{p_u[0] - 8:.1f}" y="{p_u[1] + 20:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#475569" text-anchor="middle">{lbl_u}</text>')

        p_v = project_3d(1.0, frac, -1.0)
        val_v = frac * max_y
        lbl_v = f"{val_v:.0f}" if max_y >= 20 else f"{val_v:.1f}"
        svg.append(f'  <text x="{p_v[0] + 18:.1f}" y="{p_v[1] + 14:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#475569" text-anchor="start">{lbl_v}</text>')

        p_w = project_3d(-1.0, -1.0, frac)
        val_w = frac * max_z
        lbl_w = f"{val_w:.0f}" if max_z >= 20 else f"{val_w:.1f}"
        svg.append(f'  <text x="{p_w[0] - 14:.1f}" y="{p_w[1] + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#475569" text-anchor="end">{lbl_w}</text>')

    projected_pts = []
    for s, season in zip(scores, seasons):
        u = s[0] / max_x
        v = s[1] / max_y
        w = s[2] / max_z
        px, py, depth = project_3d(u, v, w)
        floor_px, floor_py, _ = project_3d(u, v, -1.0)
        projected_pts.append((depth, px, py, floor_px, floor_py, season))

    projected_pts.sort(key=lambda item: item[0], reverse=True)

    for _, _, _, fpx, fpy, _ in projected_pts:
        svg.append(
            f'  <circle cx="{fpx:.1f}" cy="{fpy:.1f}" r="2.2" fill="#cbd5e1" fill-opacity="0.55"/>'
        )

    for _, px, py, _, _, season in projected_pts:
        color = "#2563eb" if season == 1 else "#16a34a"
        svg.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.0" fill="{color}" fill-opacity="0.78" stroke="#ffffff" stroke-width="0.9"/>'
        )

    lbl_pc1 = project_3d(0.0, -1.32, -1.15)
    lbl_pc2 = project_3d(1.32, 0.0, -1.15)
    lbl_pc3 = project_3d(-1.32, -1.15, 0.0)

    svg.append(
        f'  <text x="{lbl_pc1[0]:.1f}" y="{lbl_pc1[1]:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a" text-anchor="middle">PC1 ({explained[0]:.2f}%)</text>'
    )
    svg.append(
        f'  <text x="{lbl_pc2[0]:.1f}" y="{lbl_pc2[1]:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a" text-anchor="middle">PC2 ({explained[1]:.2f}%)</text>'
    )
    svg.append(
        f'  <text x="{lbl_pc3[0]:.1f}" y="{lbl_pc3[1]:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a" text-anchor="end">PC3 ({explained[2]:.2f}%)</text>'
    )

    leg_x, leg_y = width - 250, 140
    svg.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="185" height="86" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>'
    )
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 22}" r="5.5" fill="#2563eb" fill-opacity="0.82"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 1 (n=160)</text>')
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 46}" r="5.5" fill="#16a34a" fill-opacity="0.82"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 50}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 2 (n=160)</text>')
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 68}" r="3.0" fill="#cbd5e1"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 72}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#64748b">Floor Projection</text>')

    svg.append("</svg>")
    export_png(svg, output_png)


def print_results(name, pca_res, feature_cols, is_corr):
    print(f"\n{'=' * 75}")
    print(f"PCA RESULTS: {name}")
    print(f"{'=' * 75}")

    eigenvalues = pca_res["eigenvalues"]
    explained = pca_res["explained_pct"]
    cum_pct = pca_res["cumulative_pct"]
    eigenvectors = pca_res["eigenvectors"]
    loadings = pca_res["factor_loadings"]
    p = len(feature_cols)

    print("\nEigenvalues Table:")
    print(f"{'PC':<6} {'Eigenvalue':>14} {'Variance (%)':>16} {'Cumulative (%)':>18}")
    print("-" * 58)
    for k in range(p):
        print(f"PC{k + 1:<4} {eigenvalues[k]:>14.4f} {explained[k]:>15.2f}% {cum_pct[k]:>17.2f}%")

    for thresh in (90.0, 95.0, 99.0):
        num_pcs = next(k + 1 for k, c in enumerate(cum_pct) if c >= thresh)
        print(f"Components for {thresh:.0f}% variability: {num_pcs} ({cum_pct[num_pcs - 1]:.2f}%)")

    print(f"First 2 PCs variability: {cum_pct[1]:.2f}%")
    print(f"First 3 PCs variability: {cum_pct[2]:.2f}%")

    print("\nEigenvectors (Component Weights):")
    header = f"{'Variable':<10}" + "".join(f"{'PC' + str(k + 1):>10}" for k in range(p))
    print(header)
    print("-" * len(header))
    for i, col in enumerate(feature_cols):
        row_str = f"{col:<10}" + "".join(f"{eigenvectors[k][i]:>10.4f}" for k in range(p))
        print(row_str)

    print("\nFactor Loadings:")
    print(header)
    print("-" * len(header))
    for i, col in enumerate(feature_cols):
        row_str = f"{col:<10}" + "".join(f"{loadings[i][k]:>10.4f}" for k in range(p))
        print(row_str)

    print("\nEquations of First Three Principal Components:")
    var_suffix = "*" if is_corr else "'"
    for k in range(3):
        terms = []
        for i, col in enumerate(feature_cols):
            coeff = eigenvectors[k][i]
            sign = "+" if coeff >= 0 else "-"
            if i == 0:
                terms.append(f"{coeff:.4f}*{col}{var_suffix}")
            else:
                terms.append(f" {sign} {abs(coeff):.4f}*{col}{var_suffix}")
        print(f"  PC{k + 1} = " + "".join(terms))


def main():
    rows, seasons, _ = read_dataset(DATA_PATH, FEATURES)
    means, stds, cov_mat, corr_mat, centered_data, standardized_data = calculate_matrices(
        rows, FEATURES
    )

    pca_cov = run_pca(cov_mat, centered_data, stds, is_corr=False)
    pca_corr = run_pca(corr_mat, standardized_data, stds, is_corr=True)

    print_results("A) PCA USING COVARIANCE MATRIX", pca_cov, FEATURES, is_corr=False)
    print_results("B) PCA USING CORRELATION MATRIX", pca_corr, FEATURES, is_corr=True)

    # Save matrix heatmaps
    plot_matrix_heatmap(
        cov_mat,
        FEATURES,
        title="Sample Covariance Matrix",
        subtitle="Soybean Cultivars Features (Target 'GY' Omitted)",
        output_png=os.path.join(BASE_DIR, "covariance_matrix.png"),
        is_corr=False,
    )
    plot_matrix_heatmap(
        corr_mat,
        FEATURES,
        title="Pearson Correlation Matrix",
        subtitle="Soybean Cultivars Features (Target 'GY' Omitted)",
        output_png=os.path.join(BASE_DIR, "correlation_matrix.png"),
        is_corr=True,
    )

    # Covariance PCA figures
    plot_scree(
        pca_cov,
        title="Scree Plot - PCA on Covariance Matrix",
        subtitle="Individual and Cumulative Explained Variance",
        output_png=os.path.join(BASE_DIR, "cov_scree_plot.png"),
    )
    plot_pca_2d(
        pca_cov,
        seasons,
        FEATURES,
        title="2D PCA Plot (PC1 vs PC2) - Covariance Matrix",
        subtitle=f"First Two PCs Explain {pca_cov['cumulative_pct'][1]:.2f}% of Total Variance",
        output_png=os.path.join(BASE_DIR, "cov_pca_2d.png"),
    )
    plot_pca_3d(
        pca_cov,
        seasons,
        title="3D PCA Plot (PC1, PC2, PC3) - Covariance Matrix",
        subtitle=f"First Three PCs Explain {pca_cov['cumulative_pct'][2]:.2f}% of Total Variance",
        output_png=os.path.join(BASE_DIR, "cov_pca_3d.png"),
    )

    # Correlation PCA figures
    plot_scree(
        pca_corr,
        title="Scree Plot - PCA on Correlation Matrix",
        subtitle="Individual and Cumulative Explained Variance",
        output_png=os.path.join(BASE_DIR, "corr_scree_plot.png"),
    )
    plot_pca_2d(
        pca_corr,
        seasons,
        FEATURES,
        title="2D PCA Plot (PC1 vs PC2) - Correlation Matrix",
        subtitle=f"First Two PCs Explain {pca_corr['cumulative_pct'][1]:.2f}% of Total Variance",
        output_png=os.path.join(BASE_DIR, "corr_pca_2d.png"),
    )
    plot_pca_3d(
        pca_corr,
        seasons,
        title="3D PCA Plot (PC1, PC2, PC3) - Correlation Matrix",
        subtitle=f"First Three PCs Explain {pca_corr['cumulative_pct'][2]:.2f}% of Total Variance",
        output_png=os.path.join(BASE_DIR, "corr_pca_3d.png"),
    )

    # =========================================================================
    # PART 2: MULTIDIMENSIONAL SCALING (MDS) AND t-SNE
    # =========================================================================
    meta = read_metadata(DATA_PATH)
    run_mds_and_tsne_analysis(
        centered_data,
        standardized_data,
        pca_cov,
        pca_corr,
        seasons,
        meta,
    )


def compute_pairwise_distances(data_rows):
    n = len(data_rows)
    p = len(data_rows[0])
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi = data_rows[i]
        Di = D[i]
        for j in range(i + 1, n):
            xj = data_rows[j]
            s = 0.0
            for c in range(p):
                diff = xi[c] - xj[c]
                s += diff * diff
            dist = math.sqrt(s)
            Di[j] = dist
            D[j][i] = dist
    return D


def smacof_metric_mds(D, init_Y, max_iter=150, tol=1e-6):
    # Metric MDS using iterative SMACOF updates
    n = len(D)
    k = len(init_Y[0])
    Y = [row[:] for row in init_Y]

    sum_delta2 = 0.0
    for i in range(n):
        Di = D[i]
        for j in range(i + 1, n):
            sum_delta2 += Di[j] * Di[j]

    inv_n = 1.0 / n
    prev_stress = float("inf")
    stress1 = 0.0

    for _ in range(max_iter):
        new_Y = [[0.0] * k for _ in range(n)]
        raw_stress = 0.0
        for i in range(n):
            yi = Y[i]
            Di = D[i]
            nyi = new_Y[i]
            for j in range(i + 1, n):
                yj = Y[j]
                s = 0.0
                for d in range(k):
                    diff = yi[d] - yj[d]
                    s += diff * diff
                dist = math.sqrt(s)
                delta = Di[j]
                err = delta - dist
                raw_stress += err * err
                if dist > 1e-12:
                    w = delta / dist
                    nyj = new_Y[j]
                    for d in range(k):
                        step = w * (yi[d] - yj[d])
                        nyi[d] += step
                        nyj[d] -= step

        stress1 = math.sqrt(raw_stress / sum_delta2) if sum_delta2 > 0 else 0.0
        if abs(prev_stress - stress1) < tol:
            break
        prev_stress = stress1

        means_y = [0.0] * k
        for i in range(n):
            row = new_Y[i]
            for d in range(k):
                val = row[d] * inv_n
                row[d] = val
                means_y[d] += val
        for d in range(k):
            means_y[d] *= inv_n
        for i in range(n):
            row = new_Y[i]
            for d in range(k):
                row[d] -= means_y[d]
        Y = new_Y

    return Y, stress1


def smacof_nonmetric_mds(D, init_Y, max_iter=80, tol=1e-5):
    # Non-metric MDS using monotonic transformation of distances
    n = len(D)
    k = len(init_Y[0])
    Y = [row[:] for row in init_Y]

    pairs = sorted((D[i][j], i, j) for i in range(n) for j in range(i + 1, n))
    m = len(pairs)
    deltas = [x[0] for x in pairs]
    pi = [x[1] for x in pairs]
    pj = [x[2] for x in pairs]

    dmax = max(deltas[-1], 1e-12)
    knots = [deltas[int(q * (m - 1))] for q in (0.15, 0.35, 0.55, 0.75, 0.90)]

    # Monotone non-decreasing basis with linear identity x/dmax in the cone w >= 0
    B = []
    for x in deltas:
        u = x / dmax
        B.append(
            [u, math.sqrt(max(0.0, u)), u ** 0.35]
            + [max(0.0, (x - kn) / dmax) for kn in knots]
        )
    nb = len(B[0])
    G = [[0.0] * nb for _ in range(nb)]
    for row in B:
        for a in range(nb):
            ra = row[a]
            for b in range(a, nb):
                G[a][b] += ra * row[b]
    for a in range(nb):
        for b in range(a):
            G[a][b] = G[b][a]

    # Normalize initial Y so sum(d^2) = m
    s2 = sum(
        sum((Y[pi[idx]][d] - Y[pj[idx]][d]) ** 2 for d in range(k))
        for idx in range(m)
    )
    sc = math.sqrt(m / s2) if s2 > 0 else 1.0
    for r in Y:
        for d in range(k):
            r[d] *= sc

    inv_n = 1.0 / n
    prev_stress = float("inf")
    stress1 = 0.0
    w = [1.0] + [0.0] * (nb - 1)

    for it in range(max_iter):
        dists = [0.0] * m
        sum_d2 = 0.0
        g = [0.0] * nb
        for idx in range(m):
            yi = Y[pi[idx]]
            yj = Y[pj[idx]]
            s = 0.0
            for d in range(k):
                diff = yi[d] - yj[d]
                s += diff * diff
            dist = math.sqrt(s)
            dists[idx] = dist
            sum_d2 += s
            row = B[idx]
            for a in range(nb):
                g[a] += row[a] * dist

        # Non-negative least squares via coordinate descent
        for _ in range(40):
            for a in range(nb):
                if G[a][a] <= 1e-15:
                    continue
                rhs = g[a] - sum(G[a][b] * w[b] for b in range(nb) if b != a)
                w[a] = max(0.0, rhs / G[a][a])

        d_hat = [0.0] * m
        num = 0.0
        sum_hat2 = 0.0
        for idx in range(m):
            row = B[idx]
            dh = sum(row[a] * w[a] for a in range(nb))
            d_hat[idx] = dh
            diff = dists[idx] - dh
            num += diff * diff
            sum_hat2 += dh * dh

        stress1 = math.sqrt(num / sum_d2) if sum_d2 > 0 else 0.0
        if abs(prev_stress - stress1) < tol and it > 3:
            break
        prev_stress = stress1

        scale_hat = math.sqrt(m / sum_hat2) if sum_hat2 > 0 else 1.0
        new_Y = [[0.0] * k for _ in range(n)]
        for idx in range(m):
            dist = dists[idx]
            if dist > 1e-12:
                i = pi[idx]
                j = pj[idx]
                wt = (d_hat[idx] * scale_hat) / dist
                yi = Y[i]
                yj = Y[j]
                nyi = new_Y[i]
                nyj = new_Y[j]
                for d in range(k):
                    step = wt * (yi[d] - yj[d])
                    nyi[d] += step
                    nyj[d] -= step

        means_y = [sum(new_Y[i][d] for i in range(n)) * inv_n for d in range(k)]
        for i in range(n):
            for d in range(k):
                new_Y[i][d] = new_Y[i][d] * inv_n - means_y[d]
        s2 = sum(
            sum((new_Y[pi[idx]][d] - new_Y[pj[idx]][d]) ** 2 for d in range(k))
            for idx in range(m)
        )
        sc = math.sqrt(m / s2) if s2 > 0 else 1.0
        for r in new_Y:
            for d in range(k):
                r[d] *= sc
        Y = new_Y

    return Y, stress1


def run_tsne(data_rows, init_pca_2d, perplexity=30.0, n_iter=600, lr=150.0, seed=42):
    # 2D t-SNE implementation
    n = len(data_rows)
    p = len(data_rows[0])

    # Pairwise squared Euclidean distances
    D2 = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi = data_rows[i]
        for j in range(i + 1, n):
            xj = data_rows[j]
            s = sum((xi[c] - xj[c]) ** 2 for c in range(p))
            D2[i][j] = s
            D2[j][i] = s

    # Binary search conditional probabilities P_{j|i} matching target perplexity
    target_H = math.log(perplexity)
    P_cond = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_d2 = D2[i]
        bmin, bmax, beta = -float("inf"), float("inf"), 1.0
        for _ in range(50):
            exps = [0.0] * n
            sum_e = 0.0
            sum_de = 0.0
            for j in range(n):
                if j == i:
                    continue
                val = math.exp(max(-700.0, -beta * row_d2[j]))
                exps[j] = val
                sum_e += val
                sum_de += row_d2[j] * val
            if sum_e <= 1e-300:
                H = 0.0
            else:
                H = math.log(sum_e) + beta * (sum_de / sum_e)
            diff = H - target_H
            if abs(diff) < 1e-5:
                break
            if diff > 0:
                bmin = beta
                beta = beta * 2.0 if bmax == float("inf") else 0.5 * (beta + bmax)
            else:
                bmax = beta
                beta = beta * 0.5 if bmin == -float("inf") else 0.5 * (beta + bmin)
        inv_s = 1.0 / sum_e if sum_e > 0 else 0.0
        P_cond[i] = [e * inv_s for e in exps]

    # Symmetrized joint probabilities P_ij
    P = [[0.0] * n for _ in range(n)]
    inv_2n = 1.0 / (2.0 * n)
    for i in range(n):
        for j in range(i + 1, n):
            v = max(1e-12, (P_cond[i][j] + P_cond[j][i]) * inv_2n)
            P[i][j] = v
            P[j][i] = v

    # Deterministic PCA-scaled initialization (std = 1e-4)
    rng = random.Random(seed)
    sx = math.sqrt(sum(r[0] * r[0] for r in init_pca_2d) / n) or 1.0
    sy = math.sqrt(sum(r[1] * r[1] for r in init_pca_2d) / n) or 1.0
    yx = [(init_pca_2d[i][0] / sx) * 1e-4 + rng.gauss(0.0, 1e-6) for i in range(n)]
    yy = [(init_pca_2d[i][1] / sy) * 1e-4 + rng.gauss(0.0, 1e-6) for i in range(n)]

    vx = [0.0] * n
    vy = [0.0] * n
    gx_gain = [1.0] * n
    gy_gain = [1.0] * n
    kl_div = 0.0

    for it in range(n_iter):
        exag = 4.0 if it < 100 else 1.0
        mom = 0.5 if it < 250 else 0.8

        num_mat = [[0.0] * n for _ in range(n)]
        sum_q = 0.0
        for i in range(n):
            xi = yx[i]
            yi = yy[i]
            ni_row = num_mat[i]
            for j in range(i + 1, n):
                dx = xi - yx[j]
                dy = yi - yy[j]
                inv_d = 1.0 / (1.0 + dx * dx + dy * dy)
                ni_row[j] = inv_d
                num_mat[j][i] = inv_d
                sum_q += 2.0 * inv_d

        inv_sum_q = 1.0 / max(sum_q, 1e-12)
        grad_x = [0.0] * n
        grad_y = [0.0] * n

        for i in range(n):
            xi = yx[i]
            yi = yy[i]
            Pi = P[i]
            ni_row = num_mat[i]
            gxi = 0.0
            gyi = 0.0
            for j in range(n):
                if j == i:
                    continue
                qij = max(1e-12, ni_row[j] * inv_sum_q)
                mult = 4.0 * (exag * Pi[j] - qij) * ni_row[j]
                gxi += mult * (xi - yx[j])
                gyi += mult * (yi - yy[j])
            grad_x[i] = gxi
            grad_y[i] = gyi

        for i in range(n):
            if (grad_x[i] > 0.0) != (vx[i] > 0.0):
                gx_gain[i] += 0.2
            else:
                gx_gain[i] = max(0.01, gx_gain[i] * 0.8)
            if (grad_y[i] > 0.0) != (vy[i] > 0.0):
                gy_gain[i] += 0.2
            else:
                gy_gain[i] = max(0.01, gy_gain[i] * 0.8)

            vx[i] = mom * vx[i] - lr * gx_gain[i] * grad_x[i]
            vy[i] = mom * vy[i] - lr * gy_gain[i] * grad_y[i]
            yx[i] += vx[i]
            yy[i] += vy[i]

        mx = sum(yx) / n
        my = sum(yy) / n
        for i in range(n):
            yx[i] -= mx
            yy[i] -= my

        if it == n_iter - 1:
            kl_div = 0.0
            for i in range(n):
                Pi = P[i]
                ni_row = num_mat[i]
                for j in range(i + 1, n):
                    qij = max(1e-12, ni_row[j] * inv_sum_q)
                    kl_div += 2.0 * Pi[j] * math.log(Pi[j] / qij)

    coords = [[yx[i], yy[i]] for i in range(n)]
    return coords, kl_div


def plot_mds_stress(dims, stress_curves, output_png):
    width, height = 900, 900
    plot_x, plot_y = 115, 165
    plot_w, plot_h = 720, 580

    max_y = 0.42

    def to_px(d_val, s_val):
        px = plot_x + ((d_val - 1.0) / (len(dims) - 1.0)) * plot_w
        py = plot_y + plot_h - (min(s_val, max_y) / max_y) * plot_h
        return px, py

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width // 2}" y="66" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#0f172a" text-anchor="middle">MDS Stress vs. Number of Dimensions</text>',
        f'  <text x="{width // 2}" y="98" font-family="Helvetica, Arial, sans-serif" font-size="15.5" fill="#475569" text-anchor="middle">Metric and Non-Metric MDS (without and with standardization)</text>',
    ]

    # Horizontal gridlines
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        _, py = to_px(1, tick)
        svg.append(
            f'  <line x1="{plot_x}" y1="{py:.1f}" x2="{plot_x + plot_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1.2"/>'
        )
        svg.append(
            f'  <text x="{plot_x - 12}" y="{py + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569" text-anchor="end">{tick:.2f}</text>'
        )

    # Vertical gridlines & dimension labels
    for d in dims:
        px, _ = to_px(d, 0.0)
        svg.append(
            f'  <line x1="{px:.1f}" y1="{plot_y}" x2="{px:.1f}" y2="{plot_y + plot_h}" stroke="#f1f5f9" stroke-width="1.2"/>'
        )
        svg.append(
            f'  <text x="{px:.1f}" y="{plot_y + plot_h + 28}" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#0f172a" text-anchor="middle">{d}D</text>'
        )

    # Kruskal benchmark thresholds
    thresholds = [
        (0.20, "0.20 (Poor)", "#dc2626"),
        (0.10, "0.10 (Fair)", "#d97706"),
        (0.05, "0.05 (Good)", "#16a34a"),
    ]
    for tv, tlbl, tcol in thresholds:
        _, py = to_px(1, tv)
        svg.append(
            f'  <line x1="{plot_x}" y1="{py:.1f}" x2="{plot_x + plot_w}" y2="{py:.1f}" stroke="{tcol}" stroke-width="1.5" stroke-dasharray="6,4" stroke-opacity="0.75"/>'
        )
        svg.append(
            f'  <text x="{plot_x + plot_w - 8}" y="{py - 5:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="{tcol}" text-anchor="end">{tlbl}</text>'
        )

    # Plot curves
    series_spec = [
        ("metric_raw", "Metric MDS (Unstandardized)", "#2563eb", "", "circle"),
        ("nonmetric_raw", "Non-Metric MDS (Unstandardized)", "#0ea5e9", "7,4", "square"),
        ("metric_std", "Metric MDS (Standardized)", "#dc2626", "", "circle"),
        ("nonmetric_std", "Non-Metric MDS (Standardized)", "#f97316", "7,4", "square"),
    ]

    for key, label, color, dash, shape in series_spec:
        vals = stress_curves[key]
        pts = [to_px(d, v) for d, v in zip(dims, vals)]
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'  <polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="2.8"{dash_attr}/>'
        )
        for idx, (px, py) in enumerate(pts):
            if shape == "circle":
                svg.append(
                    f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.2" fill="{color}" stroke="#ffffff" stroke-width="1.6"/>'
                )
            else:
                svg.append(
                    f'  <rect x="{px - 4.5:.1f}" y="{py - 4.5:.1f}" width="9" height="9" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
                )
            # Value labels at d=2
            if dims[idx] == 2:
                if key == "nonmetric_std":
                    svg.append(
                        f'  <text x="{px - 8:.1f}" y="{py + 16:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="{color}" text-anchor="end">{vals[idx]:.3f}</text>'
                    )
                else:
                    dy = -11 if key in ("metric_std", "metric_raw") else 18
                    svg.append(
                        f'  <text x="{px + 6:.1f}" y="{py + dy:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="{color}" text-anchor="start">{vals[idx]:.3f}</text>'
                    )

    svg.append(
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#334155" stroke-width="2"/>'
    )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2}" y="{plot_y + plot_h + 72}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a" text-anchor="middle">Number of Embedding Dimensions (d)</text>'
    )
    svg.append(
        f'  <text x="38" y="{plot_y + plot_h / 2}" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a" text-anchor="middle" transform="rotate(-90 38 {plot_y + plot_h / 2})">Stress</text>'
    )

    # Legend box (top-right)
    leg_x, leg_y = plot_x + plot_w - 305, plot_y + 18
    svg.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="288" height="114" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>'
    )
    for idx, (_, label, color, dash, shape) in enumerate(series_spec):
        ly = leg_y + 22 + idx * 24
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'  <line x1="{leg_x + 14}" y1="{ly}" x2="{leg_x + 42}" y2="{ly}" stroke="{color}" stroke-width="2.8"{dash_attr}/>'
        )
        if shape == "circle":
            svg.append(f'  <circle cx="{leg_x + 28}" cy="{ly}" r="4.2" fill="{color}"/>')
        else:
            svg.append(f'  <rect x="{leg_x + 24}" y="{ly - 4}" width="8" height="8" fill="{color}"/>')
        svg.append(
            f'  <text x="{leg_x + 52}" y="{ly + 4}" font-family="Helvetica, Arial, sans-serif" font-size="12.5" fill="#1e293b">{label}</text>'
        )

    svg.append("</svg>")
    export_png(svg, output_png)


def plot_2d_embedding(
    coords,
    seasons,
    outlier_indices,
    title,
    subtitle,
    x_label,
    y_label,
    output_png,
):
    width, height = 900, 860
    plot_x, plot_y = 112, 148
    plot_w, plot_h = 728, 600

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad_x = max((max_x - min_x) * 0.12, 1e-4)
    pad_y = max((max_y - min_y) * 0.12, 1e-4)
    x0, x1 = min_x - pad_x, max_x + pad_x
    y0, y1 = min_y - pad_y, max_y + pad_y

    def to_px(xv, yv):
        px = plot_x + ((xv - x0) / (x1 - x0)) * plot_w
        py = plot_y + plot_h - ((yv - y0) / (y1 - y0)) * plot_h
        return px, py

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width // 2}" y="62" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#0f172a" text-anchor="middle">{title}</text>',
        f'  <text x="{width // 2}" y="94" font-family="Helvetica, Arial, sans-serif" font-size="15.5" fill="#475569" text-anchor="middle">{subtitle}</text>',
    ]

    # Gridlines (6 intervals)
    for i in range(7):
        frac = i / 6.0
        xv = x0 + frac * (x1 - x0)
        yv = y0 + frac * (y1 - y0)
        px, _ = to_px(xv, y0)
        _, py = to_px(x0, yv)
        svg.append(
            f'  <line x1="{px:.1f}" y1="{plot_y}" x2="{px:.1f}" y2="{plot_y + plot_h}" stroke="#e2e8f0" stroke-width="1.2"/>'
        )
        svg.append(
            f'  <line x1="{plot_x}" y1="{py:.1f}" x2="{plot_x + plot_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1.2"/>'
        )
        xlbl = f"{xv:.0f}" if (x1 - x0) >= 40 else f"{xv:.2f}"
        ylbl = f"{yv:.0f}" if (y1 - y0) >= 40 else f"{yv:.2f}"
        svg.append(
            f'  <text x="{px:.1f}" y="{plot_y + plot_h + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569" text-anchor="middle">{xlbl}</text>'
        )
        svg.append(
            f'  <text x="{plot_x - 12}" y="{py + 4:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#475569" text-anchor="end">{ylbl}</text>'
        )

    # Zero reference axes if in view
    if x0 < 0.0 < x1:
        zx, _ = to_px(0.0, y0)
        svg.append(
            f'  <line x1="{zx:.1f}" y1="{plot_y}" x2="{zx:.1f}" y2="{plot_y + plot_h}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>'
        )
    if y0 < 0.0 < y1:
        _, zy = to_px(x0, 0.0)
        svg.append(
            f'  <line x1="{plot_x}" y1="{zy:.1f}" x2="{plot_x + plot_w}" y2="{zy:.1f}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>'
        )

    # Regular points
    outlier_set = set(outlier_indices)
    reg_px = []
    for idx, (pt, season) in enumerate(zip(coords, seasons)):
        if idx in outlier_set:
            continue
        px, py = to_px(pt[0], pt[1])
        reg_px.append((px, py))
        color = "#2563eb" if season == 1 else "#16a34a"
        svg.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.0" fill="{color}" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.9"/>'
        )

    # Pick legend corner with fewest points BEFORE placing outlier labels
    corners = [
        (plot_x + 16, plot_y + 16),
        (plot_x + plot_w - 216, plot_y + 16),
        (plot_x + 16, plot_y + plot_h - 102),
        (plot_x + plot_w - 216, plot_y + plot_h - 102),
    ]

    def corner_count(cx, cy):
        cnt = 0
        for idx, pt in enumerate(coords):
            px, py = to_px(pt[0], pt[1])
            weight = 8 if idx in outlier_set else 1
            if cx - 25 <= px <= cx + 225 and cy - 20 <= py <= cy + 108:
                cnt += weight
        return cnt

    leg_x, leg_y = min(corners, key=lambda c: corner_count(c[0], c[1]))

    # Highlighted outlier markers first, then non-overlapping labels on top
    outlier_px = []
    for idx in outlier_indices:
        pt = coords[idx]
        season = seasons[idx]
        px, py = to_px(pt[0], pt[1])
        outlier_px.append((idx, px, py))
        color = "#2563eb" if season == 1 else "#16a34a"
        svg.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6.8" fill="{color}" stroke="#dc2626" stroke-width="2.4"/>'
        )

    placed_boxes = []
    for idx, px, py in outlier_px:
        candidates = [
            (12, -12, "start"),
            (-12, -12, "end"),
            (12, 20, "start"),
            (-12, 20, "end"),
            (0, -18, "middle"),
            (0, 24, "middle"),
            (18, 4, "start"),
            (-18, 4, "end"),
            (16, -24, "start"),
            (-16, -24, "end"),
            (16, 28, "start"),
            (-16, 28, "end"),
            (0, -30, "middle"),
            (0, 34, "middle"),
            (26, -12, "start"),
            (26, 18, "start"),
            (-26, -12, "end"),
            (-26, 18, "end"),
            (14, 34, "start"),
            (-14, 34, "end"),
        ]
        chosen = candidates[0]
        best_score = -1e9
        for dx, dy, anchor in candidates:
            tx, ty = px + dx, py + dy
            lbl_w = 34 if (idx + 1) >= 100 else 26
            lx_min = tx if anchor == "start" else (tx - lbl_w if anchor == "end" else tx - lbl_w / 2.0)
            lx_max = tx + lbl_w if anchor == "start" else (tx if anchor == "end" else tx + lbl_w / 2.0)
            ly_min = ty - 13
            ly_max = ty + 3
            if lx_min < plot_x + 6 or lx_max > plot_x + plot_w - 6 or ly_min < plot_y + 4 or ly_max > plot_y + plot_h - 4:
                continue
            # Avoid legend box overlap
            if lx_max >= leg_x - 6 and lx_min <= leg_x + 206 and ly_max >= leg_y - 4 and ly_min <= leg_y + 94:
                continue
            # Check collision against all outlier markers (circle radius ~9px margin)
            marker_dist = 200.0
            for oidx, ox, oy in outlier_px:
                cx_clamped = max(lx_min, min(ox, lx_max))
                cy_clamped = max(ly_min, min(oy, ly_max))
                d_mark = math.hypot(ox - cx_clamped, oy - cy_clamped)
                if d_mark < marker_dist:
                    marker_dist = d_mark
            if marker_dist < 10.5:
                continue
            # Check clearance against already placed label boxes
            label_dist = 200.0
            for bx0, by0, bx1, by1 in placed_boxes:
                dx_b = max(0.0, max(bx0 - lx_max, lx_min - bx1))
                dy_b = max(0.0, max(by0 - ly_max, ly_min - by1))
                d_box = math.hypot(dx_b, dy_b)
                if d_box < label_dist:
                    label_dist = d_box
            if label_dist < 6.0:
                continue
            # Check clearance against all regular scatter points
            reg_dist = 200.0
            reg_hits = 0
            for rx, ry in reg_px:
                cx_clamped = max(lx_min, min(rx, lx_max))
                cy_clamped = max(ly_min, min(ry, ly_max))
                d_reg = math.hypot(rx - cx_clamped, ry - cy_clamped)
                if d_reg < reg_dist:
                    reg_dist = d_reg
                if d_reg < 8.5:
                    reg_hits += 1
            clearance = min(marker_dist, label_dist, reg_dist)
            score = -80.0 * reg_hits + min(clearance, 28.0) - 0.18 * math.hypot(dx, dy)
            if score > best_score:
                best_score = score
                chosen = (dx, dy, anchor)
        dx, dy, anchor = chosen
        tx, ty = px + dx, py + dy
        lbl_w = 34 if (idx + 1) >= 100 else 26
        lx_min = tx if anchor == "start" else (tx - lbl_w if anchor == "end" else tx - lbl_w / 2.0)
        lx_max = tx + lbl_w if anchor == "start" else (tx if anchor == "end" else tx + lbl_w / 2.0)
        placed_boxes.append((lx_min, ty - 13, lx_max, ty + 3))
        svg.append(
            f'  <text x="{tx:.1f}" y="{ty:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#b91c1c" text-anchor="{anchor}">#{idx + 1}</text>'
        )

    svg.append(
        f'  <rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#334155" stroke-width="2"/>'
    )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2}" y="{plot_y + plot_h + 66}" font-family="Helvetica, Arial, sans-serif" font-size="16.5" font-weight="bold" fill="#0f172a" text-anchor="middle">{x_label}</text>'
    )
    svg.append(
        f'  <text x="36" y="{plot_y + plot_h / 2}" font-family="Helvetica, Arial, sans-serif" font-size="16.5" font-weight="bold" fill="#0f172a" text-anchor="middle" transform="rotate(-90 36 {plot_y + plot_h / 2})">{y_label}</text>'
    )

    svg.append(
        f'  <rect x="{leg_x}" y="{leg_y}" width="200" height="88" fill="#f8fafc" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1.5" rx="6"/>'
    )
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 22}" r="5.2" fill="#2563eb" fill-opacity="0.8"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 26}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 1 (n=160)</text>')
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 45}" r="5.2" fill="#16a34a" fill-opacity="0.8"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 49}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1e293b">Season 2 (n=160)</text>')
    svg.append(f'  <circle cx="{leg_x + 20}" cy="{leg_y + 68}" r="5.8" fill="#ffffff" stroke="#dc2626" stroke-width="2.2"/>')
    svg.append(f'  <text x="{leg_x + 36}" y="{leg_y + 72}" font-family="Helvetica, Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#b91c1c">Key Outliers (#Obs)</text>')

    svg.append("</svg>")
    export_png(svg, output_png)


def run_mds_and_tsne_analysis(centered_data, standardized_data, pca_cov, pca_corr, seasons, meta):
    n = len(centered_data)
    D_raw = compute_pairwise_distances(centered_data)
    D_std = compute_pairwise_distances(standardized_data)

    dims = list(range(1, len(FEATURES) + 1))
    stress_curves = {
        "metric_raw": [],
        "metric_std": [],
        "nonmetric_raw": [],
        "nonmetric_std": [],
    }
    maps_2d = {}

    for k in dims:
        init_raw = [row[:k] for row in pca_cov["scores"]]
        init_std = [row[:k] for row in pca_corr["scores"]]

        ym_raw, sm_raw = smacof_metric_mds(D_raw, init_raw, max_iter=150)
        ym_std, sm_std = smacof_metric_mds(D_std, init_std, max_iter=150)
        ynm_raw, snm_raw = smacof_nonmetric_mds(D_raw, init_raw, max_iter=80)
        ynm_std, snm_std = smacof_nonmetric_mds(D_std, init_std, max_iter=80)

        stress_curves["metric_raw"].append(sm_raw)
        stress_curves["metric_std"].append(sm_std)
        stress_curves["nonmetric_raw"].append(snm_raw)
        stress_curves["nonmetric_std"].append(snm_std)

        if k == 2:
            maps_2d["metric_raw"] = ym_raw
            maps_2d["metric_std"] = ym_std
            maps_2d["nonmetric_raw"] = ynm_raw
            maps_2d["nonmetric_std"] = ynm_std

    # 2D t-SNE (without and with standardization)
    tsne_raw, kl_raw = run_tsne(
        centered_data,
        [row[:2] for row in pca_cov["scores"]],
        perplexity=30.0,
        n_iter=600,
        lr=150.0,
        seed=42,
    )
    tsne_std, kl_std = run_tsne(
        standardized_data,
        [row[:2] for row in pca_corr["scores"]],
        perplexity=30.0,
        n_iter=600,
        lr=150.0,
        seed=42,
    )

    # Print MDS Stress-1 table
    print(f"\n{'=' * 75}")
    print("MDS STRESS-1 TABLE (d = 1 to 7)")
    print(f"{'=' * 75}")
    print(f"{'Dim':<5} {'Metric Raw':>14} {'Metric Std':>14} {'NonMetric Raw':>16} {'NonMetric Std':>16}")
    print("-" * 69)
    for idx, d in enumerate(dims):
        print(
            f"{d:<5} "
            f"{stress_curves['metric_raw'][idx]:>14.5f} "
            f"{stress_curves['metric_std'][idx]:>14.5f} "
            f"{stress_curves['nonmetric_raw'][idx]:>16.5f} "
            f"{stress_curves['nonmetric_std'][idx]:>16.5f}"
        )

    print(f"\nt-SNE Final KL Divergence (perplexity=30, 600 iters):")
    print(f"  Without Standardization (Raw):  KL = {kl_raw:.4f}")
    print(f"  With Standardization (Z-score): KL = {kl_std:.4f}")

    # Quantitative outlier analysis across PCA, MDS, and t-SNE
    def top_radial_outliers(pts, top_k=6):
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        dists = [math.hypot(p[0] - mx, p[1] - my) for p in pts]
        med = sorted(dists)[len(dists) // 2]
        ranked = sorted(range(len(pts)), key=lambda i: dists[i], reverse=True)
        return [(i, dists[i], dists[i] / max(med, 1e-12)) for i in ranked[:top_k]]

    print(f"\n{'=' * 75}")
    print("OUTLIER COMPARISON ACROSS PCA, MDS, AND t-SNE (Top 6 by 2D Radial Distance)")
    print(f"{'=' * 75}")
    methods = [
        ("PCA (Covariance / Raw)", [r[:2] for r in pca_cov["scores"]]),
        ("PCA (Correlation / Std)", [r[:2] for r in pca_corr["scores"]]),
        ("Metric MDS (Raw)", maps_2d["metric_raw"]),
        ("Metric MDS (Std)", maps_2d["metric_std"]),
        ("Non-Metric MDS (Raw)", maps_2d["nonmetric_raw"]),
        ("Non-Metric MDS (Std)", maps_2d["nonmetric_std"]),
        ("t-SNE (Raw)", tsne_raw),
        ("t-SNE (Std)", tsne_std),
    ]
    for m_name, pts in methods:
        top = top_radial_outliers(pts, top_k=6)
        summary = ", ".join(f"#{i + 1} ({ratio:.2f}x med)" for i, _, ratio in top)
        print(f"  {m_name:<25}: {summary}")

    # Key PCA/multivariate outlier indices (0-based):
    # Raw: #175 (174), #306 (305), #308 (307), #205 (204), #176 (175)
    # Std: #175 (174), #306 (305), #176 (175), #35 (34), #202 (201), #308 (307)
    raw_outliers = [174, 305, 307, 204, 175]
    std_outliers = [174, 305, 175, 34, 201, 307]

    print("\nKey Outlier Coordinates:")
    for idx in [174, 305, 175, 307, 204, 201, 34]:
        m = meta[idx]
        print(
            f"  Obs #{m['obs']:3d} (S{m['season']}, {m['cultivar']}, Rep {m['rep']}): "
            f"CovPCA=({pca_cov['scores'][idx][0]:.1f},{pca_cov['scores'][idx][1]:.1f}) "
            f"CorrPCA=({pca_corr['scores'][idx][0]:.2f},{pca_corr['scores'][idx][1]:.2f}) "
            f"MetRaw=({maps_2d['metric_raw'][idx][0]:.1f},{maps_2d['metric_raw'][idx][1]:.1f}) "
            f"MetStd=({maps_2d['metric_std'][idx][0]:.2f},{maps_2d['metric_std'][idx][1]:.2f}) "
            f"tSNERaw=({tsne_raw[idx][0]:.1f},{tsne_raw[idx][1]:.1f}) "
            f"tSNEStd=({tsne_std[idx][0]:.1f},{tsne_std[idx][1]:.1f})"
        )

    # Save MDS Stress plot and all 6 new 2D maps
    plot_mds_stress(
        dims,
        stress_curves,
        output_png=os.path.join(BASE_DIR, "mds_stress_plot.png"),
    )
    plot_2d_embedding(
        maps_2d["metric_raw"],
        seasons,
        raw_outliers,
        title="2D Metric MDS (Without Standardization)",
        subtitle=f"Raw data | Stress = {stress_curves['metric_raw'][1]:.4f}",
        x_label="Dimension 1",
        y_label="Dimension 2",
        output_png=os.path.join(BASE_DIR, "mds_metric_raw.png"),
    )
    plot_2d_embedding(
        maps_2d["metric_std"],
        seasons,
        std_outliers,
        title="2D Metric MDS (With Standardization)",
        subtitle=f"Standardized data | Stress = {stress_curves['metric_std'][1]:.4f}",
        x_label="Dimension 1",
        y_label="Dimension 2",
        output_png=os.path.join(BASE_DIR, "mds_metric_std.png"),
    )
    plot_2d_embedding(
        maps_2d["nonmetric_raw"],
        seasons,
        raw_outliers,
        title="2D Non-Metric MDS (Without Standardization)",
        subtitle=f"Raw data | Stress = {stress_curves['nonmetric_raw'][1]:.4f}",
        x_label="Dimension 1",
        y_label="Dimension 2",
        output_png=os.path.join(BASE_DIR, "mds_nonmetric_raw.png"),
    )
    plot_2d_embedding(
        maps_2d["nonmetric_std"],
        seasons,
        std_outliers,
        title="2D Non-Metric MDS (With Standardization)",
        subtitle=f"Standardized data | Stress = {stress_curves['nonmetric_std'][1]:.4f}",
        x_label="Dimension 1",
        y_label="Dimension 2",
        output_png=os.path.join(BASE_DIR, "mds_nonmetric_std.png"),
    )
    plot_2d_embedding(
        tsne_raw,
        seasons,
        raw_outliers,
        title="2D t-SNE (Without Standardization)",
        subtitle="Raw data | Perplexity = 30",
        x_label="t-SNE 1",
        y_label="t-SNE 2",
        output_png=os.path.join(BASE_DIR, "tsne_raw.png"),
    )
    plot_2d_embedding(
        tsne_std,
        seasons,
        std_outliers,
        title="2D t-SNE (With Standardization)",
        subtitle="Standardized data | Perplexity = 30",
        x_label="t-SNE 1",
        y_label="t-SNE 2",
        output_png=os.path.join(BASE_DIR, "tsne_std.png"),
    )


if __name__ == "__main__":
    main()
