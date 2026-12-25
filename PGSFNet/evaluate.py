import argparse
import os
import time
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PGSFNet checkpoint on ICVL or NTIRE2022.")
    p.add_argument("--checkpoint_dir", type=str, required=True, help="Directory containing PGSFNet checkpoint and model_config.json.")
    p.add_argument("--dataset", type=str, default="icvl", choices=["icvl", "ntire"], help="Evaluation dataset.")
    p.add_argument("--data_dir", type=str, required=True, help="Path to dataset test folder.")
    p.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES.")
    p.add_argument("--warmup", type=int, default=2, help="Warm-up steps before timing.")
    p.add_argument("--save_outputs", type=str, default=None, help="Optional directory to save reconstructed .mat files.")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import scipy.io as sio
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    from core.config import load_model_kwargs
    from core.metrics import psnr_metric, ssim_metric, rmse_metric, ergas_metric, sam_metric
    from core.model import EndToEndSpectralModel
    from data.dataset_loader import load_icvl_full_mat_512, load_ntire_full_mat_512

    model_kwargs = load_model_kwargs(args.checkpoint_dir)
    ckpt_path = tf.train.latest_checkpoint(args.checkpoint_dir)
    if not ckpt_path:
        raise FileNotFoundError(f"No checkpoint found in {args.checkpoint_dir}")

    model = EndToEndSpectralModel(**model_kwargs, skip_optical_encoding=False)
    model.export_psf_on_test = False
    _ = model(tf.zeros((1, 512, 512, 25), dtype=tf.float32), training=False, testing=True)

    status = model.load_weights(ckpt_path)
    status.assert_existing_objects_matched()

    loader = load_icvl_full_mat_512 if args.dataset == "icvl" else load_ntire_full_mat_512
    imgs = [x.numpy() for x in loader(args.data_dir, cache_name="")]

    for i in range(min(args.warmup, len(imgs))):
        _ = model(tf.constant(imgs[i][None, ...]), training=False, testing=True)

    metrics = {"PSNR": [], "SSIM": [], "RMSE": [], "ERGAS": [], "SAM": []}
    times_ms = []
    if args.save_outputs:
        os.makedirs(args.save_outputs, exist_ok=True)

    for idx, img in enumerate(imgs):
        x_b = tf.constant(img[None, ...])
        t0 = time.perf_counter()
        pred = model(x_b, training=False, testing=True)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        _ = pred.numpy()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        metrics["PSNR"].append(float(psnr_metric(x_b, pred)))
        metrics["SSIM"].append(float(ssim_metric(x_b, pred)))
        metrics["RMSE"].append(float(rmse_metric(x_b, pred)))
        metrics["ERGAS"].append(float(ergas_metric(x_b, pred)))
        metrics["SAM"].append(float(sam_metric(x_b, pred)))

        if args.save_outputs:
            sio.savemat(os.path.join(args.save_outputs, f"recon_{idx:03d}.mat"),
                        {"gt": img, "pred": pred.numpy()[0]})

    print("=" * 68)
    print(f"Checkpoint : {ckpt_path} [EXACT]")
    print(f"Dataset    : {args.dataset.upper()} (n={len(imgs)})")
    print(f"PSNR       : {np.mean(metrics['PSNR']):.2f} dB")
    print(f"SSIM       : {np.mean(metrics['SSIM']):.4f}")
    print(f"RMSE       : {np.mean(metrics['RMSE']):.4f}")
    print(f"ERGAS      : {np.mean(metrics['ERGAS']):.3f}")
    print(f"SAM        : {np.mean(metrics['SAM']):.4f}")
    print(f"Avg Time   : {np.mean(times_ms):.2f} ms / scene")
    print("=" * 68)


if __name__ == "__main__":
    main()
