import argparse
import json
import os
from datetime import datetime


def parse_args():
    p = argparse.ArgumentParser(description="Train PGSFNet with end-to-end metalens optimization.")
    p.add_argument("--data_dir", type=str, required=True, help="Root directory of ICVL dataset (with train/ and validation/).")
    p.add_argument("--output_dir", type=str, default="./checkpoints", help="Directory to save checkpoints.")
    p.add_argument("--tag", type=str, default=None, help="Run name under output_dir.")
    p.add_argument("--epochs", type=int, default=50, help="Total training epochs.")
    p.add_argument("--batch_size", type=int, default=1, help="Training batch size.")
    p.add_argument("--save_freq", type=int, default=5, help="Checkpoint save interval (epochs).")
    p.add_argument("--lambda_phys", type=float, default=0.1, help="Overall weight for multistage physics-consistency loss.")
    p.add_argument("--w_srf", type=float, default=1.0, help="Weight for SRF-projection consistency loss.")
    p.add_argument("--w_psf", type=float, default=1.0, help="Weight for PSF-encoding consistency loss.")
    p.add_argument("--w_meas", type=float, default=1.0, help="Weight for measurement consistency loss.")
    p.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES.")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    from core.config import default_paper_config, paper_config_to_model_kwargs
    from core.metrics import ssim_metric, psnr_metric, psnr_hyper_metric, sam_metric, ergas_metric
    from core.model import EndToEndSpectralModel
    from data.dataset_loader import load_icvl_full_mat_512

    train_ds = load_icvl_full_mat_512(os.path.join(args.data_dir, "train"), cache_name="")
    val_ds = load_icvl_full_mat_512(os.path.join(args.data_dir, "validation"), cache_name="")

    num_train = sum(1 for _ in train_ds)
    step_per_epoch = max(1, num_train // args.batch_size)
    train_ds = train_ds.shuffle(min(num_train, 512)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.batch(1).prefetch(tf.data.AUTOTUNE)

    paper_cfg = default_paper_config()
    paper_cfg["lambda_phys"] = args.lambda_phys
    paper_cfg["loss_weights"] = {"srf": args.w_srf, "psf": args.w_psf, "meas": args.w_meas}
    model_kwargs = paper_config_to_model_kwargs(paper_cfg, step_per_epoch=step_per_epoch)

    tag = args.tag or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-PGSFNet"
    ckpt_dir = os.path.join(args.output_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(paper_cfg, f, indent=2)

    model = EndToEndSpectralModel(**model_kwargs)
    _ = model(tf.zeros((1, 512, 512, 25), dtype=tf.float32), training=False, testing=True)
    model.compile(loss="mae", metrics=[psnr_metric, psnr_hyper_metric, ssim_metric, ergas_metric, sam_metric])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "cp-{epoch:03d}.ckpt"),
            save_weights_only=True,
            save_freq=args.save_freq * step_per_epoch,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(ckpt_dir, "training_log.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    model.save_weights(os.path.join(ckpt_dir, "pgsfnet.ckpt"))
    print(f"Training complete. Saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
