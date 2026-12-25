import argparse
import os
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Real-scene hyperspectral reconstruction using calibrated metalens PSFs.")
    p.add_argument("--png_path", type=str, required=True, help="Path to captured 512x512 RGB measurement PNG.")
    p.add_argument("--psf_path", type=str, default="./real_experiment/psf/calibrated_psf.mat", help="Path to calibrated PSF (.mat or .npy).")
    p.add_argument("--psf_key", type=str, default="psf", help="Variable key when psf_path is a .mat file.")
    p.add_argument("--weights_path", type=str, default="./checkpoints/pgsfnet_real/pgsfnet_real.weights.h5", help="Path to fine-tuned decoder .h5 weights or checkpoint directory.")
    p.add_argument("--scale", type=float, default=10.0, help="Intensity scaling factor applied to 8-bit PNG normalized to [0, 1].")
    p.add_argument("--output_dir", type=str, default="./real_experiment/results", help="Directory to save reconstructed .mat cube and RGB visualization.")
    p.add_argument("--save_rgb", action="store_true", help="Save synthesized RGB visualization PNG from the reconstructed hyperspectral cube.")
    p.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES.")
    return p.parse_args()


def load_rgb_png(file_path, scale=10.0):
    import tensorflow as tf
    image = tf.image.decode_png(tf.io.read_file(file_path), channels=3, dtype=tf.uint8)
    image = tf.image.resize(tf.cast(image, tf.float32), [512, 512])
    return (image / 255.0) * float(scale)


def load_calibrated_psf(file_path, key="psf"):
    import scipy.io as sio
    import tensorflow as tf
    if file_path.lower().endswith(".npy"):
        psf = np.load(file_path).astype(np.float32)
    else:
        data = sio.loadmat(file_path)
        if key not in data:
            keys = [k for k in data if not k.startswith("__")]
            raise KeyError(f"Key {key!r} not found in {file_path}. Available keys: {keys}")
        psf = np.array(data[key], dtype=np.float32)
    if psf.ndim == 5 and psf.shape[0] == 1:
        psf = psf[0]
    if psf.ndim == 3:
        psf = psf[:, :, np.newaxis, :]
    if psf.shape != (512, 512, 1, 25):
        raise ValueError(f"Expected PSF shape (512, 512, 1, 25), got {psf.shape}")
    return tf.convert_to_tensor(psf, dtype=tf.float32)


def save_rgb_visualization(cube, out_png):
    import tensorflow as tf
    from optics.sensor import Sensor

    sensor = Sensor(srf_type="rgb")
    cube_clipped = np.clip(cube, 0.0, None).astype(np.float32)
    rgb = sensor(tf.constant(cube_clipped[None, ...])).numpy()[0]
    vmax = np.percentile(rgb, 99.5) + 1e-8
    rgb_norm = np.clip(rgb / vmax, 0.0, 1.0)
    rgb_u8 = (rgb_norm * 255.0).round().astype(np.uint8)
    tf.io.write_file(out_png, tf.image.encode_png(rgb_u8))


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import scipy.io as sio
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    from networks.pgsfnet import get_pgsfnet

    measurement = load_rgb_png(args.png_path, scale=args.scale)[tf.newaxis, ...]
    psf = load_calibrated_psf(args.psf_path, key=args.psf_key)

    if os.path.isdir(args.weights_path):
        from core.config import load_model_kwargs
        from core.model import EndToEndSpectralModel
        full_model = EndToEndSpectralModel(**load_model_kwargs(args.weights_path))
        _ = full_model(tf.zeros((1, 512, 512, 25), dtype=tf.float32), training=False, testing=True)
        full_model.load_weights(tf.train.latest_checkpoint(args.weights_path)).assert_existing_objects_matched()
        decoder = full_model.reconstruction_network
    else:
        decoder = get_pgsfnet(dim=25, in_channels=3, out_channels=25)
        _ = decoder((measurement, psf), training=False)
        decoder.load_weights(args.weights_path)

    reconstructed = decoder((measurement, psf), training=False)[0].numpy()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.png_path))[0]
    out_mat = os.path.join(args.output_dir, f"{stem}_recon.mat")
    sio.savemat(out_mat, {"cube": reconstructed})

    if args.save_rgb:
        out_png = os.path.join(args.output_dir, f"{stem}_rgb.png")
        save_rgb_visualization(reconstructed, out_png)

    print("=" * 68)
    print(f"Input PNG   : {args.png_path} -> {tuple(measurement.shape)}")
    print(f"PSF         : {args.psf_path} -> {tuple(psf.shape)}")
    print(f"Weights     : {args.weights_path}")
    print(f"Output Cube : {out_mat} | shape={reconstructed.shape} | range=[{reconstructed.min():.4f}, {reconstructed.max():.4f}]")
    if args.save_rgb:
        print(f"RGB Visual  : {out_png}")
    print("=" * 68)


if __name__ == "__main__":
    main()
