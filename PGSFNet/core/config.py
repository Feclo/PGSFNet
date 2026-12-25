import json
import os


def default_paper_config():
    return {
        "model_name": "PGSFNet",
        "encoder": "Metalens-E2E",
        "image_size": 512,
        "num_spectral_bands": 25,
        "wavelength_range_nm": [430, 670],
        "sensor_distance_m": 0.001,
        "sample_interval_m": 7e-7,
        "camera_srf": "FLIR_BFS_U3_88S6C_C_RGB",
        "feature_dim": 25,
        "multistage_physics_loss": True,
        "lambda_phys": 0.1,
        "loss_weights": {"srf": 1.0, "psf": 1.0, "meas": 1.0},
        "learning_rate_optics": 0.01,
        "learning_rate_network": 0.001,
    }


def paper_config_to_model_kwargs(cfg, step_per_epoch=1672):
    wl_min, wl_max = cfg.get("wavelength_range_nm", [430, 670])
    num_bands = int(cfg.get("num_spectral_bands", 25))
    step_nm = (wl_max - wl_min) / max(1, num_bands - 1)
    wave_length_list = [round((wl_min + i * step_nm) * 1e-9, 10) for i in range(num_bands)]
    img_sz = int(cfg.get("image_size", 512))
    lw = cfg.get("loss_weights", {})

    return {
        "wave_length_list": wave_length_list,
        "image_patch_size": img_sz,
        "sensor_distance": float(cfg.get("sensor_distance_m", 0.001)),
        "sample_interval": float(cfg.get("sample_interval_m", 7e-7)),
        "wave_resolution": (img_sz, img_sz),
        "input_channel_num": num_bands,
        "wavelength_to_refractive_index_func_name": "SK1300",
        "srf_type": "rgb",
        "feature_dim": int(cfg.get("feature_dim", 25)),
        "use_multistage_physics_loss": bool(cfg.get("multistage_physics_loss", True)),
        "lambda_phys": float(cfg.get("lambda_phys", 0.1)),
        "w_srf": float(lw.get("srf", 1.0)),
        "w_psf": float(lw.get("psf", 1.0)),
        "w_meas": float(lw.get("meas", 1.0)),
        "lr_optics": float(cfg.get("learning_rate_optics", 0.01)),
        "lr_network": float(cfg.get("learning_rate_network", 0.001)),
        "decay_steps": int(step_per_epoch),
        "decay_rate": 0.95,
        "step_per_epoch": int(step_per_epoch),
    }


def load_model_kwargs(ckpt_dir, step_per_epoch=1672):
    cfg_path = os.path.join(ckpt_dir, "model_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return paper_config_to_model_kwargs(cfg, step_per_epoch=step_per_epoch)
    return paper_config_to_model_kwargs(default_paper_config(), step_per_epoch=step_per_epoch)
