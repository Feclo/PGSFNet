import numpy as np
import tensorflow as tf

from core.constants import MATERIAL_REFRACTIVE_INDEX_FUNCS
from core.losses import LOSS_FUNCTION_MAP
from networks.pgsfnet import get_pgsfnet
from optics.camera import Camera
from optics.metalens import MetalensLayer
from optics.sensor import Sensor
from optics.util import image_convolve_with_psf


class PGSFNetEndToEndModel(tf.keras.Model):
    """End-to-end metalens diffractive snapshot spectral imaging model (PGSFNet)."""

    def __init__(
        self,
        wave_length_list,
        image_patch_size=512,
        sensor_distance=0.001,
        sample_interval=7e-7,
        wave_resolution=(512, 512),
        input_channel_num=25,
        wavelength_to_refractive_index_func_name="SK1300",
        srf_type="rgb",
        feature_dim=25,
        use_multistage_physics_loss=True,
        lambda_phys=0.1,
        w_srf=1.0,
        w_psf=1.0,
        w_meas=1.0,
        lr_optics=0.01,
        lr_network=0.001,
        decay_steps=1672,
        decay_rate=0.95,
        step_per_epoch=1672,
        **kwargs,
    ):
        super().__init__()
        self.wave_length_list = np.array(wave_length_list, dtype=np.float64)
        self.image_patch_size = int(image_patch_size)
        self.sensor_distance = float(sensor_distance)
        self.sample_interval = float(sample_interval)
        self.wave_resolution = tuple(wave_resolution)
        self.input_channel_num = int(input_channel_num)
        self.srf_type = srf_type

        self.use_multistage_physics_loss = bool(use_multistage_physics_loss)
        self.lambda_phys = float(lambda_phys)
        self.w_srf = float(w_srf)
        self.w_psf = float(w_psf)
        self.w_meas = float(w_meas)

        self.optics_optimizer = tf.keras.optimizers.Adam(
            learning_rate=tf.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=float(lr_optics),
                decay_steps=int(decay_steps),
                decay_rate=float(decay_rate),
                staircase=True,
            )
        )
        self.network_optimizer = tf.keras.optimizers.Adam(
            learning_rate=tf.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=float(lr_network),
                decay_steps=int(decay_steps),
                decay_rate=float(decay_rate),
                staircase=True,
            )
        )

        ref_idx_fn = MATERIAL_REFRACTIVE_INDEX_FUNCS[wavelength_to_refractive_index_func_name]
        self.metalens_layer = MetalensLayer(
            wave_length_list=self.wave_length_list,
            wavelength_to_refractive_index_func=ref_idx_fn,
            height_map_initializer=None,
            height_tolerance=None,
            quantization_level_cnt=4,
            quantize_at_test_only=False,
            adaptive_quantization=True,
            alpha_blending=True,
            step_per_epoch=int(step_per_epoch),
            alpha_blending_start_epoch=5,
            alpha_blending_end_epoch=40,
        )

        self.sensor = Sensor(srf_type=srf_type)
        self.optical_system = Camera(
            wave_resolution=self.wave_resolution,
            wave_length_list=self.wave_length_list,
            sensor_distance=self.sensor_distance,
            sensor_resolution=(self.image_patch_size, self.image_patch_size),
            sensor=self.sensor,
            input_sample_interval=self.sample_interval,
            doe_layer=self.metalens_layer,
            input_channel_num=self.input_channel_num,
            depth_list=[1],
            should_use_planar_incidence=True,
            should_depth_dependent=False,
        ).done()

        self.reconstruction_network = get_pgsfnet(
            dim=int(feature_dim),
            in_channels=3,
            out_channels=self.input_channel_num,
        )

    def _compute_multistage_physics_loss(self, gt, pred, psf):
        loss_fn = LOSS_FUNCTION_MAP["mae"]
        l_srf = loss_fn(self.sensor(gt), self.sensor(pred))
        blur_gt = image_convolve_with_psf(gt, psf, otf=None)
        blur_pred = image_convolve_with_psf(pred, psf, otf=None)
        l_psf = loss_fn(blur_gt, blur_pred)
        l_meas = loss_fn(self.sensor(blur_gt), self.sensor(blur_pred))
        return self.w_srf * l_srf + self.w_psf * l_psf + self.w_meas * l_meas, l_srf, l_psf, l_meas

    def call(self, inputs, training=False, testing=False, **kwargs):
        sensor_img, psfs = self.optical_system(inputs, training=training, testing=testing)
        reconstructed = self.reconstruction_network((sensor_img, psfs[0]), training=training)
        if training:
            return reconstructed, psfs[0]
        return reconstructed

    def train_step(self, data):
        gt = data
        with tf.GradientTape(persistent=True) as tape:
            pred, psf = self(gt, training=True, testing=False)
            l_rec = self.compiled_loss(gt, pred, regularization_losses=self.losses)
            if self.use_multistage_physics_loss:
                l_phys, l_srf, l_psf, l_meas = self._compute_multistage_physics_loss(gt, pred, psf)
                total_loss = l_rec + self.lambda_phys * l_phys
            else:
                l_srf = l_psf = l_meas = tf.constant(0.0, dtype=tf.float32)
                total_loss = l_rec

        optics_vars = self.optical_system.trainable_variables
        net_vars = self.reconstruction_network.trainable_variables
        optics_grads = tape.gradient(total_loss, optics_vars)
        net_grads = tape.gradient(total_loss, net_vars)
        del tape

        self.optics_optimizer.apply_gradients(zip(optics_grads, optics_vars))
        self.network_optimizer.apply_gradients(zip(net_grads, net_vars))
        self.compiled_metrics.update_state(gt, pred)

        logs = {m.name: m.result() for m in self.metrics}
        logs.update({
            "loss": total_loss,
            "l_rec": l_rec,
            "l_srf": l_srf,
            "l_psf": l_psf,
            "l_meas": l_meas,
        })
        return logs

    def test_step(self, data):
        gt = data
        pred = self(gt, training=False, testing=True)
        self.compiled_loss(gt, pred, regularization_losses=self.losses)
        self.compiled_metrics.update_state(gt, pred)
        return {m.name: m.result() for m in self.metrics}


EndToEndSpectralModel = PGSFNetEndToEndModel
