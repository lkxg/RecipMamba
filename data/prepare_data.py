import argparse
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.RecipMamba import Q_MAX, Q_MIN
from train_baselines_exp import build_class_aware_split, get_d_grid, get_or_build_physical_features
from train_baselines_sim import build_or_load_mpid_split, prepare_sim_cache

Q_LEN_HI = 4096
Q_GRID_HI = np.linspace(Q_MIN, Q_MAX, Q_LEN_HI, dtype=np.float32)
D_GRID_SIM = np.linspace(0.889, 17.659, 5000, dtype=np.float64)
Q_FROM_D_SIM = (1.0 / D_GRID_SIM)[::-1].astype(np.float64)
CU_KA_WAVELENGTH = (1.54056 * 2.0 + 1.54439) / 3.0
TT_GRID_RRUFF = np.linspace(5.0, 90.0, 8500, dtype=np.float64)
Q_FROM_TT_RRUFF = (2.0 * np.sin(np.radians(TT_GRID_RRUFF / 2.0)) / CU_KA_WAVELENGTH).astype(np.float64)


def _resample_d_chunk_to_q_len(chunk_d: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    chunk_rev = chunk_d[:, ::-1]
    idx_hi = np.searchsorted(Q_FROM_D_SIM, q_grid, side="right")
    idx_hi = np.clip(idx_hi, 1, len(Q_FROM_D_SIM) - 1)
    idx_lo = idx_hi - 1
    q_lo = Q_FROM_D_SIM[idx_lo]
    q_hi = Q_FROM_D_SIM[idx_hi]
    w = ((q_grid - q_lo) / (q_hi - q_lo + 1e-12)).astype(np.float32)
    out = (1.0 - w) * chunk_rev[:, idx_lo] + w * chunk_rev[:, idx_hi]
    mx = np.max(out, axis=1, keepdims=True)
    mn = np.min(out, axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    return ((out - mn) / denom).astype(np.float32)


def resample_rruff_to_q_len(features_2theta: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    out = np.zeros((len(features_2theta), len(q_grid)), dtype=np.float32)
    valid_mask = (q_grid >= Q_FROM_TT_RRUFF[0]) & (q_grid <= Q_FROM_TT_RRUFF[-1])
    q_valid = q_grid[valid_mask]
    idx_hi = np.searchsorted(Q_FROM_TT_RRUFF, q_valid, side="right")
    idx_hi = np.clip(idx_hi, 1, len(Q_FROM_TT_RRUFF) - 1)
    idx_lo = idx_hi - 1
    w = ((q_valid - Q_FROM_TT_RRUFF[idx_lo]) / (Q_FROM_TT_RRUFF[idx_hi] - Q_FROM_TT_RRUFF[idx_lo] + 1e-12)).astype(np.float32)
    out[:, valid_mask] = (1.0 - w) * features_2theta[:, idx_lo] + w * features_2theta[:, idx_hi]
    mx = np.max(out, axis=1, keepdims=True)
    mn = np.min(out, axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    out = (out - mn) / denom
    out[:, ~valid_mask] = 0.0
    return out.astype(np.float32)


def _process_sim_chunk_4096(args):
    start_idx, end_idx, feat_path = args
    arr = np.load(feat_path, mmap_mode="r")
    chunk_d = np.array(arr[start_idx:end_idx], dtype=np.float32, copy=True)
    q_chunk = _resample_d_chunk_to_q_len(chunk_d, Q_GRID_HI)
    return start_idx, end_idx, q_chunk.astype(np.float16)


def ensure_sim_unpacked(npz_path="data/simulated_xrd_7.npz", sim_cache_dir="data/cache/sim"):
    os.makedirs(sim_cache_dir, exist_ok=True)
    members = ["names.npy", "labels7.npy", "labels230.npy", "features.npy"]
    missing = [m for m in members if not os.path.exists(os.path.join(sim_cache_dir, m))]
    if not missing:
        return sim_cache_dir
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Missing unpacked cache files {missing} in {sim_cache_dir} and source archive {npz_path} not found."
        )
    t0 = time.time()
    print(f"Unpacking {npz_path} -> {sim_cache_dir} ({', '.join(missing)})...", flush=True)
    with zipfile.ZipFile(npz_path, "r") as zf:
        for member in missing:
            target = os.path.join(sim_cache_dir, member)
            with zf.open(member) as src, open(target, "wb") as dst:
                while True:
                    buf = src.read(32 * 1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
    print(f"Unpacked {npz_path} in {time.time() - t0:.1f}s", flush=True)
    return sim_cache_dir


def prepare_hi_res_caches(
    cache_dir="data/q4096",
    sim_npz="data/simulated_xrd_7.npz",
    opxrd_npz="data/experiment_xrd.npz",
    rruff_npz="data/rruff_xrd.npz",
    sim_cache_dir="data/cache/sim",
    num_workers=24,
):
    os.makedirs(cache_dir, exist_ok=True)
    sim_q_path = os.path.join(cache_dir, "sim_q4096_f16.npy")
    sim_mpid_path = os.path.join(cache_dir, "sim_mpid_int.npy")
    op_q_path = os.path.join(cache_dir, "opxrd_raw_q4096.npy")
    rr_q_path = os.path.join(cache_dir, "rruff_q4096.npy")
    sim_labels_path = os.path.join(sim_cache_dir, "labels230.npy")

    if not (os.path.exists(sim_q_path) and os.path.exists(sim_mpid_path) and os.path.exists(sim_labels_path)):
        ensure_sim_unpacked(sim_npz, sim_cache_dir)

    if not os.path.exists(sim_q_path):
        t0 = time.time()
        feat_path = os.path.join(sim_cache_dir, "features.npy")
        sim_arr = np.load(feat_path, mmap_mode="r")
        n_sim = sim_arr.shape[0]
        print(f"Building L={Q_LEN_HI} unified q-space cache for {n_sim} simulated patterns ({num_workers} workers)...", flush=True)
        sim_q = np.empty((n_sim, Q_LEN_HI), dtype=np.float16)
        chunk_size = 4096
        tasks = [(s, min(s + chunk_size, n_sim), feat_path) for s in range(0, n_sim, chunk_size)]
        with ProcessPoolExecutor(max_workers=min(num_workers, os.cpu_count() or 1)) as ex:
            for s, e, q_c in ex.map(_process_sim_chunk_4096, tasks):
                sim_q[s:e] = q_c
        np.save(sim_q_path, sim_q)
        print(f"Saved {sim_q_path} ({sim_q.shape}) in {time.time() - t0:.1f}s", flush=True)

    if not os.path.exists(sim_mpid_path):
        t0 = time.time()
        names = np.load(os.path.join(sim_cache_dir, "names.npy"), allow_pickle=True)
        mpid_strs = [str(s).split("_")[1] if "_" in str(s) else str(s) for s in names]
        _, inv = np.unique(mpid_strs, return_inverse=True)
        mpid_int = inv.astype(np.int32)
        np.save(sim_mpid_path, mpid_int)
        print(f"Saved {sim_mpid_path}: {len(mpid_int)} patterns across {int(mpid_int.max()) + 1} unique crystals in {time.time() - t0:.1f}s", flush=True)

    if not os.path.exists(op_q_path):
        op_feat = np.load(opxrd_npz)["features"].astype(np.float32)
        op_q = _resample_d_chunk_to_q_len(op_feat, Q_GRID_HI)
        np.save(op_q_path, op_q)
        print(f"Saved {op_q_path} ({op_q.shape})", flush=True)

    if not os.path.exists(rr_q_path):
        rr_feat = np.load(rruff_npz)["features"].astype(np.float32)
        rr_q = resample_rruff_to_q_len(rr_feat, Q_GRID_HI)
        np.save(rr_q_path, rr_q)
        print(f"Saved {rr_q_path} ({rr_q.shape})", flush=True)

    return {
        "sim_q4096": sim_q_path,
        "sim_mpid_int": sim_mpid_path,
        "opxrd_raw_q4096": op_q_path,
        "rruff_q4096": rr_q_path,
    }


def check_raw_datasets(data_dir: str):
    required = [
        os.path.join(data_dir, "simulated_xrd_7.npz"),
        os.path.join(data_dir, "experiment_xrd.npz"),
        os.path.join(data_dir, "rruff_xrd.npz"),
    ]
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Missing raw dataset archives: {missing}")
    return required[0], required[1], required[2]


def ensure_splits(sim_cache_dir: str, rruff_npz: str, splits_dir: str, seed: int = 42):
    os.makedirs(splits_dir, exist_ok=True)

    sim_split_path = os.path.join(splits_dir, f"sim_mpid_split_seed{seed}.json")
    if not os.path.exists(sim_split_path):
        names_npy = os.path.join(sim_cache_dir, "names.npy")
        labels230_npy = os.path.join(sim_cache_dir, "labels230.npy")
        build_or_load_mpid_split(names_npy, labels230_npy, sim_split_path, seed=seed)
    else:
        print(f"[OK] Split exists: {sim_split_path}", flush=True)

    rruff_split_path = os.path.join(splits_dir, f"rruff_split_seed{seed}.json")
    if not os.path.exists(rruff_split_path):
        labels = np.load(rruff_npz)["labels230"].astype(np.int64)
        train_idx, val_idx, test_idx = build_class_aware_split(labels, test_fraction=0.2, val_fraction=0.2, seed=seed)
        split_meta = {
            "dataset": os.path.basename(rruff_npz),
            "protocol": "strict_no_leak_class_aware_train_val_test",
            "seed": seed,
            "num_total": len(labels),
            "num_train": len(train_idx),
            "num_val": len(val_idx),
            "num_test": len(test_idx),
            "train_indices": train_idx,
            "val_indices": val_idx,
            "test_indices": test_idx,
        }
        with open(rruff_split_path, "w", encoding="utf-8") as handle:
            json.dump(split_meta, handle, indent=2)
        print(f"[OK] Created split: {rruff_split_path}", flush=True)
    else:
        print(f"[OK] Split exists: {rruff_split_path}", flush=True)

    opxrd_split_path = os.path.join(splits_dir, f"opxrd_split_seed{seed}.json")
    if os.path.exists(opxrd_split_path):
        print(f"[OK] Split exists: {opxrd_split_path}", flush=True)
    else:
        print(f"[WARN] {opxrd_split_path} not found; please keep the provided split JSON in splits/.", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare all preprocessed caches (L=4096 q-space + baseline features) from the 3 raw .npz datasets."
    )
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"), help="Directory containing the 3 raw .npz files.")
    parser.add_argument("--splits-dir", default=os.path.join(ROOT_DIR, "splits"), help="Directory containing unified train/val/test split JSONs.")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1), help="CPU worker processes.")
    parser.add_argument(
        "--recip-only",
        action="store_true",
        help="Only build caches required by RecipMamba (skip 45-dim physical peak extraction for DFUN baseline).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only verify that the 3 raw .npz archives and split files are present and readable.",
    )
    args = parser.parse_args()

    sim_npz, opxrd_npz, rruff_npz = check_raw_datasets(args.data_dir)
    print(f"[OK] Found raw datasets: {sim_npz}, {opxrd_npz}, {rruff_npz}", flush=True)

    if args.check_only:
        for split_name in ["sim_mpid_split_seed42.json", "opxrd_split_seed42.json", "rruff_split_seed42.json"]:
            sp = os.path.join(args.splits_dir, split_name)
            if not os.path.exists(sp):
                raise FileNotFoundError(f"Missing split file: {sp}")
            with open(sp, encoding="utf-8") as handle:
                obj = json.load(handle)
            print(
                f"[OK] {sp}: train={len(obj['train_indices'])}, val={len(obj['val_indices'])}, test={len(obj['test_indices'])}",
                flush=True,
            )
        print("Check passed. Run `python3 prepare_data.py` to generate caches before training.", flush=True)
        return

    t0 = time.time()
    cache_dir = os.path.join(args.data_dir, "cache")
    sim_cache_dir = os.path.join(cache_dir, "sim")
    q4096_dir = os.path.join(args.data_dir, "q4096")

    # Step 1: Unpack simulated_xrd_7.npz (and extract 45-dim physical features unless --recip-only)
    if args.recip_only:
        ensure_sim_unpacked(sim_npz, sim_cache_dir)
    else:
        prepare_sim_cache(sim_npz, sim_cache_dir, num_workers=args.workers)
        op_feat = np.load(opxrd_npz)["features"].astype(np.float32)
        get_or_build_physical_features(
            op_feat,
            get_d_grid("experiment", "ascending"),
            os.path.join(cache_dir, "opxrd_raw_pf_ascending.npy"),
            num_workers=args.workers,
        )
        rr_feat = np.load(rruff_npz)["features"].astype(np.float32)
        get_or_build_physical_features(
            rr_feat,
            get_d_grid("rruff", "ascending"),
            os.path.join(cache_dir, "rruff_pf.npy"),
            num_workers=args.workers,
        )

    # Step 2: Build unified L=4096 reciprocal-space q-caches for RecipMamba
    prepare_hi_res_caches(
        cache_dir=q4096_dir,
        sim_npz=sim_npz,
        opxrd_npz=opxrd_npz,
        rruff_npz=rruff_npz,
        sim_cache_dir=sim_cache_dir,
        num_workers=args.workers,
    )

    # Step 3: Verify/create split JSONs
    ensure_splits(sim_cache_dir, rruff_npz, args.splits_dir, seed=42)
    print(f"\nAll data caches are ready in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
