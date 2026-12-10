"""Data, MFCC39 and whole-word GMM-HMM for the BT4 notebook."""

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from hmmlearn import _hmmc
from hmmlearn.base import BaseHMM
from hmmlearn.hmm import GMMHMM
from joblib import Parallel, delayed, parallel_config
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Record:
    path: Path
    speaker: str
    word: str


@dataclass(frozen=True)
class FeatureConfig:
    endpoint: str = "ste"
    sample_rate: int = 16000
    frame_ms: int = 25
    hop_ms: int = 10
    fft_size: int = 512
    mel_bands: int = 40
    padding_ms: int = 30
    peak_fraction: float = 0.02
    center_log_energy: bool = False
    center_cepstra: bool = False
    ma_refine_ms: int = 0


@dataclass
class Analysis:
    onset: int
    offset: int
    energy: np.ndarray
    threshold: float
    times: np.ndarray
    mel_power: np.ndarray
    mfcc: np.ndarray


def load_labels(path):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as docx:
        document = ET.fromstring(docx.read("word/document.xml"))
    labels = {}
    for row in document.findall(".//w:tr", ns):
        cells = [
            "".join(text.text or "" for text in cell.findall(".//w:t", ns)).strip()
            for cell in row.findall("w:tc", ns)
        ]
        for code, label in zip(cells, cells[1:]):
            if re.fullmatch(r"VC\d{3}", code):
                if not label or code in labels:
                    raise ValueError(f"Nhãn trống hoặc mã trùng trong TextLabels: {code}")
                labels[code] = label
    expected = {f"VC{i:03d}" for i in range(1, 53)}
    if labels.keys() != expected or len(set(labels.values())) != 52:
        raise ValueError("TextLabels cần có đủ 52 mã VC001–VC052 và tên từ riêng biệt")
    return dict(sorted(labels.items()))


def scan(folder, labels, expected_speakers=None, *, scan_errors=None):
    folder = Path(folder)
    records = []
    seen = set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        speaker = path.parent.name.upper()
        match = re.fullmatch(r"([A-Z]+)[_ -]?(?:VC)?(\d{2,3})", path.stem.upper())
        if match is None or (path.parent != folder and match[1] != speaker):
            record = Record(path, "", "")
            error = "Tên WAV không khớp mã người và mã từ"
        else:
            speaker, number = match.groups()
            record = Record(path, speaker, f"VC{int(number):03d}")
            key = (speaker, record.word)
            error = ("Mã từ không có trong bảng nhãn" if record.word not in labels else
                     "Cặp người/từ bị trùng" if key in seen else "")
            seen.add(key)
        if error:
            if scan_errors is None or expected_speakers is not None:
                raise ValueError(f"{error}: {path}")
            scan_errors[record] = error
        records.append(record)
    if not records:
        raise ValueError(f"Không tìm thấy tệp WAV trong {folder}")
    if expected_speakers is not None:
        expected = {(speaker, word) for speaker in expected_speakers for word in labels}
        if seen != expected:
            raise ValueError(f"Train thiếu {sorted(expected - seen)}; thừa {sorted(seen - expected)}")
    return records


def audit(records):
    rows = []
    for record in records:
        sample_rate, x = wavfile.read(record.path)
        if x.size == 0 or not np.isfinite(x).all():
            raise ValueError(f"WAV rỗng hoặc chứa mẫu không hữu hạn: {record.path}")
        if np.issubdtype(x.dtype, np.integer):
            limits = np.iinfo(x.dtype)
            clipped = float(np.mean((x == limits.min) | (x == limits.max)))
        else:
            clipped = float(np.mean(np.abs(x) >= 1))
        rows.append(dict(path=record.path.as_posix(), speaker=record.speaker, word=record.word,
                         sample_rate=sample_rate, channels=x.shape[1] if x.ndim == 2 else 1,
                         dtype=str(x.dtype), duration_s=len(x) / sample_rate, clipped_fraction=clipped,
                         sha256=hashlib.sha256(record.path.read_bytes()).hexdigest()))
    return rows


def read_signal(path, target_rate):
    sample_rate, original = wavfile.read(path)
    x = original.astype(np.float64)
    if np.issubdtype(original.dtype, np.unsignedinteger):
        half_range = (np.iinfo(original.dtype).max + 1) / 2
        x = (x - half_range) / half_range
    elif np.issubdtype(original.dtype, np.signedinteger):
        x /= -float(np.iinfo(original.dtype).min)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError(f"WAV rỗng hoặc có mẫu không hữu hạn: {path}")
    if sample_rate != target_rate:
        divisor = math.gcd(sample_rate, target_rate)
        x = resample_poly(x, target_rate // divisor, sample_rate // divisor)
    return x - x.mean()


def frames(x, size, hop):
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


@lru_cache(maxsize=8)
def mel_filters(rate, fft_size, bands):
    mel_ceiling = 2595 * np.log10(1 + rate / 1400)
    hz = 700 * (10 ** (np.linspace(0, mel_ceiling, bands + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(fft_size, 1 / rate)
    ramps = bins[None, :] - hz[:, None]
    return np.maximum(0, np.minimum(ramps[:-2] / np.diff(hz)[:-1, None],
                                    -ramps[2:] / np.diff(hz)[1:, None]))


def delta(x):
    padded = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return (padded[3:-1] - padded[1:-3] + 2 * (padded[4:] - padded[:-4])) / 10


def analyze(x, cfg):
    size = round(cfg.sample_rate * cfg.frame_ms / 1000)
    hop = round(cfg.sample_rate * cfg.hop_ms / 1000)
    raw = frames(x, size, hop)
    energy = np.mean(raw ** 2, axis=1)
    peak = float(energy.max())
    if peak < 1e-12:
        raise ValueError("Tín hiệu im lặng hoặc gần như không có năng lượng")
    edge = max(1, min(round(0.1 * cfg.sample_rate / hop), len(energy) // 4))
    noise = np.median(np.r_[energy[:edge], energy[-edge:]])
    threshold = min(0.25 * peak, max(5 * noise, cfg.peak_fraction * peak))
    active = np.flatnonzero(energy >= threshold)
    padding = round(cfg.sample_rate * cfg.padding_ms / 1000)
    if cfg.endpoint == "ste":
        first, last = int(active[0]), int(active[-1])
        if cfg.ma_refine_ms:
            # Search only near the STE boundaries and retain the full core.
            # Squaring mean magnitude puts the thresholds in power units.
            ma_power = np.mean(np.abs(raw), axis=1) ** 2
            ma_noise = np.median(np.r_[ma_power[:edge], ma_power[-edge:]])
            ma_peak = ma_power.max()
            ma_threshold = min(0.25 * ma_peak, max(5 * ma_noise, cfg.peak_fraction * ma_peak))
            radius = round(cfg.ma_refine_ms / cfg.hop_ms)
            nearby = np.flatnonzero(ma_power >= ma_threshold)
            left = nearby[(nearby >= first - radius) & (nearby < first)]
            right = nearby[(nearby > last) & (nearby <= last + radius)]
            if left.size:
                first = int(left[0])
            if right.size:
                last = int(right[-1])
        onset = max(0, first * hop - padding)
        offset = min(len(x), last * hop + size + padding)
    elif cfg.endpoint == "whole":
        onset, offset = 0, len(x)
    else:
        raise ValueError(f"Endpoint chưa hỗ trợ: {cfg.endpoint}")
    windowed = frames(x[onset:offset], size, hop) * np.hamming(size)
    power = abs(np.fft.rfft(windowed, cfg.fft_size)) ** 2 / cfg.fft_size
    mel = power @ mel_filters(cfg.sample_rate, cfg.fft_size, cfg.mel_bands).T
    cepstral = dct(np.log(np.maximum(mel, 1e-12)), type=2, norm="ortho", axis=1)
    if cfg.center_cepstra:
        cepstral -= cepstral.mean(axis=0)
    log_energy = np.log(np.maximum(np.sum(windowed ** 2, axis=1), 1e-12))
    if cfg.center_log_energy:
        log_energy -= log_energy.mean()
    static = np.column_stack([cepstral[:, 1:13], log_energy])
    change = delta(static)
    mfcc = np.hstack([static, change, delta(change)])
    times = (onset + np.arange(len(mfcc)) * hop + (size - 1) / 2) / cfg.sample_rate
    return Analysis(onset, offset, energy, threshold, times, mel, mfcc)


def extract(records, cfg, *, strict=True):
    features = {}
    errors = {}
    for record in records:
        try:
            features[record] = analyze(read_signal(record.path, cfg.sample_rate), cfg).mfcc
        except (ValueError, OSError) as exc:
            if strict:
                raise ValueError(f"{record.path}: {exc}") from exc
            errors[record] = str(exc)
    return features, errors


class DiagonalGMMHMM(GMMHMM):
    """Keep diagonal variances usable after every EM update."""

    def _init(self, x, lengths=None):
        # The emissions have already been initialized from temporal segments.
        # GMMHMM._init otherwise also runs its own K-means on all observations.
        BaseHMM._init(self, x, lengths)
        self.occupancy_repairs_ = 0
        self.transition_repairs_ = 0

    def _do_mstep(self, stats):
        # Dividing by a nearly zero posterior count cannot estimate new moments.
        # Keep the previous moments for those mixtures and still update weights.
        empty = stats["post_mix_sum"] <= 1e-12
        previous_means, previous_covars = self.means_, self.covars_
        previous_transitions = self.transmat_
        with np.errstate(divide="ignore", invalid="ignore"):
            super()._do_mstep(stats)
        self.means_[empty] = previous_means[empty]
        self.covars_[empty] = previous_covars[empty]
        self.occupancy_repairs_ += int(empty.sum())

        # A state with no observed outgoing transition keeps its allowed row.
        missing = self.transmat_.sum(axis=1) == 0
        self.transmat_[missing] = previous_transitions[missing]
        self.transition_repairs_ += int(missing.sum())
        if not all(np.isfinite(values).all() for values in
                   (self.means_, self.covars_, self.transmat_, self.weights_)):
            raise ValueError("EM có tham số không hữu hạn sau cập nhật")
        np.maximum(self.covars_, self.min_covar, out=self.covars_)

    def _component_log_densities(self, x):
        centered = x[:, None, None, :] - self.means_
        with np.errstate(divide="ignore"):
            return np.log(self.weights_) - 0.5 * (
                x.shape[1] * np.log(2 * np.pi) + np.log(self.covars_).sum(axis=-1)
                + np.sum(centered ** 2 / self.covars_, axis=-1)
            )

    def _compute_log_likelihood(self, x):
        return np.logaddexp.reduce(self._component_log_densities(x), axis=-1)

    def _accumulate_sufficient_statistics(self, stats, x, lattice, post, fwd, bwd):
        BaseHMM._accumulate_sufficient_statistics(self, stats, x, lattice, post, fwd, bwd)
        if self.n_mix == 1:
            responsibility = post[..., None]
        else:
            conditional = self._component_log_densities(x) - lattice[..., None]
            responsibility = post[..., None] * np.exp(conditional)
        stats["post_mix_sum"] += responsibility.sum(axis=0)
        stats["post_sum"] += post.sum(axis=0)
        stats["m_n"] += np.einsum("tsm,td->smd", responsibility, x)
        centered = x[:, None, None, :] - self.means_
        stats["c_n"] += np.einsum("tsm,tsmd->smd", responsibility, centered ** 2)


def fit_word(sequences, states, mixes, iterations, seed):
    lengths = [len(seq) for seq in sequences]
    if min(lengths) < states:
        raise ValueError(f"Chuỗi ngắn nhất chỉ có {min(lengths)} frame cho {states} state")
    model = DiagonalGMMHMM(n_components=states, n_mix=mixes, covariance_type="diag",
                           min_covar=1e-3, covars_prior=-1.5, covars_weight=0,
                           weights_prior=1.01, n_iter=iterations, tol=0.1, init_params="",
                           params="tmcw", implementation="log", random_state=seed)
    model.startprob_ = np.eye(states)[0]
    transitions = np.eye(states) * 0.6 + np.eye(states, k=1) * 0.4
    transitions[-1, -1] = 1
    model.transmat_ = transitions
    segments = list(zip(*(np.array_split(seq, states) for seq in sequences)))
    weights, means, variances = [], [], []
    for chunks in segments:
        observations = np.concatenate(chunks)
        if mixes == 1:
            memberships = np.zeros(len(observations), dtype=int)
        else:
            memberships = KMeans(mixes, n_init=1, random_state=seed).fit_predict(observations)
        groups = [observations[memberships == mix] for mix in range(mixes)]
        if min(map(len, groups)) == 0:
            raise ValueError("Một Gaussian khởi tạo không có frame")
        weights.append([len(group) / len(observations) for group in groups])
        means.append([group.mean(axis=0) for group in groups])
        variances.append([np.maximum(group.var(axis=0), 1e-2) for group in groups])
    model.weights_ = np.asarray(weights)
    model.means_ = np.asarray(means)
    model.covars_ = np.asarray(variances)
    model.fit(np.concatenate(sequences), lengths)
    history = list(model.monitor_.history)
    if not np.isfinite(history).all() or not np.allclose(model.transmat_.sum(axis=1), 1):
        raise ValueError("EM cho likelihood hoặc transition không hợp lệ")
    if np.any(model.transmat_[transitions == 0]) or not np.isfinite(model.covars_).all():
        raise ValueError("EM vi phạm topology hoặc covariance không hữu hạn")
    return model, history


def train(records, features, labels, states, mixes, iterations, seed):
    grouped = defaultdict(list)
    for record in records:
        grouped[record.word].append(features[record])
    if grouped.keys() != labels.keys():
        raise ValueError("Tập fit không có đủ nhãn")
    frames_train = np.concatenate([features[r] for r in records])
    mean = frames_train.mean(axis=0)
    scale = np.maximum(frames_train.std(axis=0), 1e-6)
    models, traces = {}, []
    for word in labels:
        sequences = [(x - mean) / scale for x in grouped[word]]
        try:
            models[word], trace = fit_word(sequences, states, mixes, iterations, seed)
        except ValueError as exc:
            raise ValueError(f"{word} ({labels[word]}): {exc}") from exc
        gain = trace[-1] - trace[-2] if len(trace) >= 2 else np.inf
        reason = ("likelihood_decreased" if gain < -1e-6 else
                  "tolerance" if gain < 0.1 else "iteration_limit")
        traces.extend(dict(word=word, iteration=i, log_likelihood=float(score), stop_reason=reason,
                           occupancy_repairs=models[word].occupancy_repairs_,
                           transition_repairs=models[word].transition_repairs_)
                      for i, score in enumerate(trace, 1))
    return {"models": models, "mean": mean, "scale": scale, "labels": dict(labels)}, traces


def predict(records, features, bundle, errors=None):
    labels = bundle["labels"]
    mean, scale = bundle["mean"], bundle["scale"]
    available = [r for r in records if r in features]
    score_by_record = {}
    if available:
        # Batch only the independent emissions. Forward restarts at each WAV.
        edges = np.cumsum([0] + [len(features[r]) for r in available])
        x = (np.concatenate([features[r] for r in available]) - mean) / scale
        scores = np.empty((len(available), len(labels)))
        for column, word in enumerate(labels):
            model = bundle["models"][word]
            emissions = model._compute_log_likelihood(x)
            for row, (begin, end) in enumerate(zip(edges[:-1], edges[1:])):
                scores[row, column], _ = _hmmc.forward_log(
                    model.startprob_, model.transmat_, emissions[begin:end])
        score_by_record = dict(zip(available, scores))
    order = tuple(labels)
    rows = []
    for r in records:
        row = dict(path=r.path.as_posix(), speaker=r.speaker, true_id=r.word,
                   true_label=labels.get(r.word, ""), pred_id="", pred_label="", correct=False,
                   score=float("nan"), margin_per_frame=float("nan"), error="")
        if errors and r in errors:
            row["error"] = errors[r]
        else:
            scores = score_by_record[r]
            if np.isfinite(scores).all():
                best, second = np.argsort(-scores, kind="stable")[:2]
                word = order[best]
                row.update(pred_id=word, pred_label=labels[word], correct=r.word == word,
                           score=scores[best],
                           margin_per_frame=(scores[best] - scores[second]) / len(features[r]))
            else:
                row["error"] = "Có điểm Forward không hữu hạn"
        rows.append(row)
    return rows


def folds(records, count):
    groups = [r.speaker for r in records]
    return [
        ([records[i] for i in fit], [records[i] for i in val])
        for fit, val in GroupKFold(n_splits=count).split(records, groups=groups)
    ]


def evaluate_candidate(splits, features, labels, key, iterations, seed):
    endpoint, states, mixes = key
    rows, elapsed, fold_accuracy, history, error = [], [], [], [], ""
    with threadpool_limits(limits=1):
        for fold, (fit, validation) in enumerate(splits, 1):
            start = perf_counter()
            try:
                bundle, trace = train(fit, features, labels, states, mixes, iterations, seed)
                part = predict(validation, features, bundle)
                if any(row["error"] for row in part):
                    raise ValueError(next(row["error"] for row in part if row["error"]))
            except ValueError as exc:
                error = f"fold {fold}: {exc}"
                break
            rows.extend(dict(fold=fold, **row) for row in part)
            history.extend(dict(fold=fold, **row) for row in trace)
            elapsed.append(perf_counter() - start)
            fold_accuracy.append(np.mean([row["correct"] for row in part]))
    correct = sum(row["correct"] for row in rows)
    accuracy = correct / len(rows) if rows and not error else float("nan")
    summary = dict(endpoint=endpoint, states=states, mixes=mixes, correct=correct,
                   total=len(rows), accuracy=accuracy, fold_sd=float(np.std(fold_accuracy)) if rows else None,
                   seconds=sum(elapsed), error=error)
    return key, summary, rows, history


def cross_validate(splits, feature_sets, labels, candidates, iterations, seed, jobs=1):
    summaries, predictions, histories = [], {}, {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator")(
            delayed(evaluate_candidate)(splits, feature_sets[key[0]], labels, key, iterations, seed)
            for key in candidates
        )
        for key, summary, rows, history in results:
            endpoint, states, mixes = key
            summaries.append(summary)
            predictions[key], histories[key] = rows, history
            print(f"{endpoint:5} {states} state × {mixes} mix | {summary['correct']}/{len(rows)} | "
                  f"{summary['accuracy']:.2%} | {summary['seconds']:.1f} s {summary['error']}", flush=True)
    return summaries, predictions, histories


def select(summary):
    good = [row for row in summary if not row["error"] and row["endpoint"] == "ste"]
    if not good:
        raise ValueError("Không có cấu hình STE hoàn thành đủ fold")
    return min(good, key=lambda row: (-row["accuracy"],
               row["states"] * (79 * row["mixes"] - 1), row["states"], row["mixes"]))


def viterbi(record, prediction, cfg, bundle):
    model = bundle["models"][prediction["pred_id"]]
    x = read_signal(record.path, cfg.sample_rate)
    analysis = analyze(x, cfg)
    mfcc = (analysis.mfcc - bundle["mean"]) / bundle["scale"]
    score, states = model.decode(mfcc, algorithm="viterbi")
    if not np.isfinite(score) or len(states) != len(analysis.times):
        raise ValueError(f"Viterbi lỗi cho {record.path}")
    return x, analysis, states + 1


def write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_bundle(path, cfg, bundle):
    arrays = dict(mean=bundle["mean"], scale=bundle["scale"])
    metadata = json.dumps(dict(config=asdict(cfg), labels=bundle["labels"]), ensure_ascii=False)
    for word, model in bundle["models"].items():
        for name in ("startprob_", "transmat_", "weights_", "means_", "covars_"):
            arrays[f"{word}/{name}"] = getattr(model, name)
    np.savez_compressed(path, metadata=metadata, **arrays)


def load_bundle(path):
    with np.load(path, allow_pickle=False) as arrays:
        meta = json.loads(arrays["metadata"].item())
        bundle = dict(models={}, labels=meta["labels"], mean=arrays["mean"], scale=arrays["scale"])
        for word in meta["labels"]:
            states, mixes = arrays[f"{word}/weights_"].shape
            model = DiagonalGMMHMM(n_components=states, n_mix=mixes, covariance_type="diag")
            for name in ("startprob_", "transmat_", "weights_", "means_", "covars_"):
                setattr(model, name, arrays[f"{word}/{name}"])
            model.n_features = model.means_.shape[-1]
            bundle["models"][word] = model
    return FeatureConfig(**meta["config"]), bundle
