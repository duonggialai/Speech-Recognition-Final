"""Report-ready figures shared by the validation and test cells."""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import bt4


def publish(fig, folder, name, *, show=True):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def data_figures(audit, feature_sets, label_samples):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.3), layout="constrained")
    ax[0].hist([r["duration_s"] for r in audit], bins=24, color="#3564a4")
    ax[0].set(xlabel="Thời lượng WAV (s)", ylabel="Số WAV", title="Thời lượng bản thu")
    speaker_count = Counter(r["speaker"] for r in audit)
    ax[1].bar(speaker_count.keys(), speaker_count.values(), color="#167772")
    ax[1].set(xlabel="Mã người nói", ylabel="Số WAV", title="Độ phủ theo người nói")
    for mode, features in feature_sets.items():
        ax[2].hist([len(x) for x in features.values()], bins=24, alpha=0.65,
                   label=label_samples[mode])
    ax[2].set(xlabel="Frame / WAV", ylabel="Số WAV", title="Số frame sau tiền xử lý")
    ax[2].legend()
    return fig


def signal_figure(x, cfg, a, title):
    fig, axes = plt.subplots(4, 1, figsize=(11.5, 8), layout="constrained")
    time = np.arange(len(x)) / cfg.sample_rate
    region = (a.onset / cfg.sample_rate, a.offset / cfg.sample_rate)
    axes[0].plot(time, x, lw=0.65, color="#3564a4")
    axes[0].axvspan(*region, color="#25a88a", alpha=0.23, label="Vùng giữ lại")
    axes[0].set(xlabel="Thời gian trên WAV gốc (s)", ylabel="Biên độ")
    axes[0].legend(loc="upper right")
    energy_t = (np.arange(len(a.energy)) * cfg.hop_ms / 1000
                + cfg.frame_ms / 2000 - 0.5 / cfg.sample_rate)
    axes[1].plot(energy_t, 10 * np.log10(np.maximum(a.energy, 1e-12)), color="#167772")
    axes[1].axhline(10 * np.log10(a.threshold), color="#b54b2c", ls="--", label="Ngưỡng STE")
    axes[1].axvspan(*region, color="#25a88a", alpha=0.15)
    axes[1].set(xlabel="Thời gian trên WAV gốc (s)", ylabel="STE (dB)")
    axes[1].legend(loc="upper right")
    hop = cfg.hop_ms / 1000
    bounds = a.times[0] - hop / 2, a.times[-1] + hop / 2
    axes[2].imshow(10 * np.log10(np.maximum(a.mel_power.T, 1e-12)), origin="lower",
                   aspect="auto", extent=(*bounds, 0, cfg.mel_bands), cmap="magma")
    axes[2].set(xlabel="Thời gian trên WAV gốc (s)", ylabel="Dải Mel", title="Log năng lượng Mel")
    axes[3].imshow(a.mfcc.T, origin="lower", aspect="auto", extent=(*bounds, 0, 39),
                   cmap="RdBu_r")
    for offset in (13, 26):
        axes[3].axhline(offset, color="black", lw=0.6)
    axes[3].set(xlabel="Thời gian trên WAV gốc (s)", ylabel="Chiều", title="MFCC39 theo thời gian",
                yticks=[6.5, 19.5, 32.5], yticklabels=["Tĩnh", "Δ", "Δ²"])
    shared_end = max(len(x) / cfg.sample_rate, bounds[-1])
    for axis in axes:
        axis.set_xlim(0, shared_end)
    fig.suptitle(title)
    return fig


def cv_figure(summary):
    states = sorted({row["states"] for row in summary if row["endpoint"] == "ste"})
    mixes = sorted({row["mixes"] for row in summary if row["endpoint"] == "ste"})
    by_key = {(row["states"], row["mixes"]): row["accuracy"]
              for row in summary if row["endpoint"] == "ste"}
    grid = np.array([[by_key.get((s, m), np.nan) for m in mixes] for s in states]) * 100
    fig, ax = plt.subplots(figsize=(6.2, 4.1), layout="constrained")
    image = ax.imshow(grid, cmap="Blues", vmin=max(0, np.nanmin(grid) - 3), vmax=100)
    for i, values in enumerate(grid):
        for j, value in enumerate(values):
            ax.text(j, i, f"{value:.2f}%" if np.isfinite(value) else "Lỗi",
                    ha="center", va="center", color="white" if value > 94 else "#17293c")
    ax.set(xticks=range(len(mixes)), xticklabels=mixes, yticks=range(len(states)),
           yticklabels=states, xlabel="Gaussian mỗi state", ylabel="State mỗi từ",
           title="Accuracy ngoài fold theo người nói")
    fig.colorbar(image, ax=ax, label="%")
    return fig


def em_figure(trace, labels, words):
    columns = 4
    fig, axes = plt.subplots(int(np.ceil(len(words) / columns)), columns, squeeze=False,
                             figsize=(11, 2.35 * np.ceil(len(words) / columns)), layout="constrained")
    by_word = {word: [item for item in trace if item["word"] == word] for word in words}
    for ax, word in zip(axes.flat, words):
        score = [r["log_likelihood"] for r in by_word[word]]
        ax.plot(range(1, len(score) + 1), score, ".-", color="#167772")
        ax.set_title(f"{word} · {labels[word]}", fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(words):]:
        ax.set_visible(False)
    fig.suptitle("Hội tụ EM trên toàn tập huấn luyện")
    fig.supxlabel("Vòng lặp")
    fig.supylabel("Log-likelihood")
    return fig


def confusion(rows, labels):
    by_id = {word: i for i, word in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for row in rows:
        if row["pred_id"]:
            matrix[by_id[row["true_id"]], by_id[row["pred_id"]]] += 1
    mistakes = Counter((r["true_label"], r["pred_label"]) for r in rows if r["pred_id"] and not r["correct"])
    return matrix, mistakes


def confusion_figure(matrix, mistakes, labels, title):
    fig, (ax, pairs) = plt.subplots(1, 2, figsize=(14.5, 8.5), layout="constrained",
                                    gridspec_kw={"width_ratios": [3, 1.25]})
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    words = list(labels.values())
    axis_ticks = np.arange(len(words))
    ax.set(xticks=axis_ticks, xticklabels=words, yticks=axis_ticks, yticklabels=words,
           xlabel="Từ dự đoán", ylabel="Từ thật")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=ax, shrink=0.78, label="Số WAV")
    top = mistakes.most_common(10)[::-1]
    if top:
        pairs.barh([f"{a} → {b}" for (a, b), _ in top], [count for _, count in top], color="#b54b2c")
        pairs.xaxis.get_major_locator().set_params(integer=True)
        pairs.set(xlabel="Số WAV", title="Các cặp nhầm nhiều nhất")
    else:
        pairs.axis("off")
    fig.suptitle(title)
    return fig


def viterbi_figure(x, analysis, path, cfg, title):
    fig, (wave, cepstra, states) = plt.subplots(3, 1, sharex=True, figsize=(10, 4.6),
                                              layout="constrained", height_ratios=[1, 1.3, 1])
    wave.plot(np.arange(len(x)) / cfg.sample_rate, x, lw=0.7, color="#3564a4")
    wave.axvspan(analysis.onset / cfg.sample_rate, analysis.offset / cfg.sample_rate, alpha=0.17,
                 color="#25a88a")
    hop = cfg.hop_ms / 1000
    cepstra.imshow(analysis.mfcc.T, origin="lower", aspect="auto", cmap="RdBu_r",
                   extent=(analysis.times[0] - hop / 2, analysis.times[-1] + hop / 2, 0, 39))
    states.step(analysis.times, path, where="mid", color="#167772", lw=1.8)
    states.set(yticks=list(range(1, int(np.max(path)) + 1)), ylabel="State",
               xlabel="Thời gian trên WAV gốc (s)")
    wave.set_ylabel("Biên độ")
    cepstra.set_ylabel("MFCC39")
    fig.suptitle(title)
    return fig


def show_viterbi(samples, predictions, cfg, bundle, destination, heading, *, show=True):
    by_path = {row["path"]: row for row in predictions}
    path_rows = []
    for i, record in enumerate(samples, 1):
        row = by_path[record.path.as_posix()]
        error = row["error"]
        if not error:
            try:
                x, analysis, path = bt4.viterbi(record, row, cfg, bundle)
            except (ValueError, OSError) as exc:
                error = str(exc)
        if error:
            path_rows.append(dict(path=row["path"], frame="", time_s="", state="", error=error))
            print(heading, record.path.name, error)
            continue
        title = (f"{heading} · {record.path.name} · thật {row['true_label']} "
                 f"· dự đoán {row['pred_label']}")
        publish(viterbi_figure(x, analysis, path, cfg, title),
                destination, f"viterbi_{i:02d}_{record.path.stem}", show=show)
        path_rows.extend(dict(path=row["path"], frame=j, time_s=t, state=n, error="")
                         for j, (t, n) in enumerate(zip(analysis.times, path)))
    bt4.write_csv(destination / "viterbi_paths.csv", path_rows)
