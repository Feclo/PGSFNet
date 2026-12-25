import math
from abc import ABC

import numpy as np
import tensorflow as tf
from tensorflow.python.ops.gen_logging_ops import Print

from core.logger import Logger
from .util import complex_exponent_tf, transpose_2d_ifft, ifft_shift_2d_tf,create_complex_tf

BASE_PLANE_THICKNESS = 2 * 1e-3



def _phase_to_height_with_material_refractive_idx_func(_phase, _wavelength, _refractive_index_function):
    return _phase / (2 * math.pi / _wavelength) / (_refractive_index_function(_wavelength) - 1)

def _copy_quad_to_full(quad_map):
    height_map_half_left = tf.concat([tf.reverse(quad_map, axis=[0]), quad_map], axis=0)
    height_map_full = tf.concat([tf.reverse(height_map_half_left, axis=[1]), height_map_half_left], axis=1)
    return height_map_full


class OpticalModulationLayer(ABC, tf.keras.layers.Layer):
    @staticmethod
    def shift_phase_according_to_height_map(input_field, height_map, wave_lengths, wavelength_to_refractive_index_func):
        """
        Calculates the phase shifts created by a height map with certain refractive index for light with specific wave length.

        Args:
            input_field: Input field.
            height_map: DOE height map.
            wave_lengths: Wavelength list.
            wavelength_to_refractive_index_func:  Refractive index function of the DOE material.

        Returns: Modulated wave field.
        """
        # meta_hust
        x_hat = (wave_lengths * 1e9 - 400.0) / 300.0
        y_hat = height_map  # ∈ [0,1]
        p = [
            5.82147000000001, -12.2850450000000, 8.67888000000000,
            15.2685000000000, -22.5632700000000, 11.1840000000000,
            -11.3152950000000, 12.3483600000000, 10.1865000000000,
            -16.2560000000000, 2.92653000000000, 1.82709000000000,
            -12.5280000000000, 6.12300000000000, 4.50000000000000
        ]

        phase_f = (
                p[0]
                + p[1] * x_hat
                + p[2] * y_hat
                + p[3] * x_hat ** 2
                + p[4] * x_hat * y_hat
                + p[5] * y_hat ** 2
                + p[6] * x_hat ** 3
                + p[7] * x_hat ** 2 * y_hat
                + p[8] * x_hat * y_hat ** 2
                + p[9] * y_hat ** 3
                + p[10] * x_hat ** 4
                + p[11] * x_hat ** 3 * y_hat
                + p[12] * x_hat ** 2 * y_hat ** 2
                + p[13] * x_hat * y_hat ** 3
                + p[14] * y_hat ** 4
        )

        phase_shifts = complex_exponent_tf(phase_f)
        input_field = tf.cast(input_field, tf.complex64)
        shifted_field = tf.multiply(input_field, phase_shifts, name='phase_plate_shift')

        return shifted_field

    @staticmethod
    def add_height_map_noise(height_map, tolerance=None):
        if tolerance is not None:
            height_map = height_map + tf.random.uniform(shape=height_map.shape,
                                                        minval=-tolerance,
                                                        maxval=tolerance,
                                                        dtype=height_map.dtype)
            Logger.i("Simulated fabrication noise on height map: %0.2e" % tolerance)
        return height_map

    def preprocess_height_map(self, training=None, testing=None):
        return NotImplemented

    def modulate(self, input_field, preprocessed_height_map, height_map_regularizer, height_tolerance, wave_length_list,
                 wavelength_to_refractive_index_func):
        if height_map_regularizer is not None:
            self.add_loss(height_map_regularizer(preprocessed_height_map))
        preprocessed_height_map = self.add_height_map_noise(preprocessed_height_map, tolerance=height_tolerance)
        return self.shift_phase_according_to_height_map(
            input_field=input_field,
            height_map=preprocessed_height_map,
            wave_lengths=wave_length_list,
            wavelength_to_refractive_index_func=wavelength_to_refractive_index_func)

class BaseMetalensLayer(OpticalModulationLayer):
    def __init__(self, wave_length_list, wavelength_to_refractive_index_func, height_map_initializer=None,
                 height_map_regularizer=None, height_tolerance=None,
                 quantization_height_base_wavelength=700 * 1e-9, quantization_height_base_phase=2 * math.pi,
                 quantization_level_cnt=4, quantize_at_test_only=False,
                 adaptive_quantization=True, alpha_blending=True, step_per_epoch=960,
                 alpha_blending_start_epoch=5, alpha_blending_end_epoch=25, force_full_precision = True,
                 name="BaseMetalensLayer"):
        super(BaseMetalensLayer, self).__init__(name=name)
        self.wave_length_list = wave_length_list
        self.wavelength_to_refractive_index_func = wavelength_to_refractive_index_func
        self.height_map_initializer = height_map_initializer
        self.height_map_regularizer = height_map_regularizer
        self.height_tolerance = height_tolerance
        self.step_counter = None
        self.weight_height_map = None
        self.height_map_shape = None
        self.alpha_blending = alpha_blending
        self.base_plane_thickness = BASE_PLANE_THICKNESS
        self.quantization_height_base_wavelength = quantization_height_base_wavelength
        self.quantization_base_height = _phase_to_height_with_material_refractive_idx_func(
            _phase=quantization_height_base_phase,
            _wavelength=quantization_height_base_wavelength,
            _refractive_index_function=self.wavelength_to_refractive_index_func)
        self.quantization_level_adaptive_weight = None
        self.quantization_level_cnt = quantization_level_cnt
        self.quantize_at_test_only = quantize_at_test_only
        self.adaptive_quantization = adaptive_quantization
        self.force_full_precision = force_full_precision

        self.ALPHA_BLENDING_START_STEP = step_per_epoch * alpha_blending_start_epoch
        self.ALPHA_BLENDING_END_STEP = step_per_epoch * alpha_blending_end_epoch

    def generalizable_pre_build(self):
        # Initialize weights for alpha_blending of QDO or adaptive quantization of AQDO
        self.step_counter = self.add_weight(name="step_counter", shape=None, dtype=tf.int32, trainable=False,
                                            initializer=tf.keras.initializers.constant(value=0))
        if self.adaptive_quantization:
            self.quantization_level_adaptive_weight = self.add_weight(name="quantization_level_adaptive_weight",
                                                                      shape=self.quantization_level_cnt,
                                                                      trainable=True,
                                                                      initializer=tf.keras.initializers.constant(
                                                                          tf.zeros(shape=self.quantization_level_cnt)),
                                                                      constraint=(lambda x: tf.clip_by_value(x, -1, 1))
                                                                      if self.quantization_level_cnt > 2
                                                                      else (lambda x: tf.clip_by_value(x, -0.2, 0.2)))

        if self.height_map_initializer is None:
            init_height_map_value = np.ones(shape=self.height_map_shape, dtype=np.float32) * 1e-4
            self.height_map_initializer = tf.keras.initializers.constant(value=init_height_map_value)
            # Gaussian initializer

    def build(self, input_shape):
        _, height, width, _ = input_shape
        self.height_map_shape = [1, height, width, 1]
        self.generalizable_pre_build()
        self.weight_height_map = self.add_weight(name="weight_height_map",
                                                 shape=self.height_map_shape,
                                                 dtype=tf.float32,
                                                 trainable=True,
                                                 initializer=self.height_map_initializer,
                                                 constraint=lambda x: tf.clip_by_value(x, -1, 1)
                                                 )

    def preprocess_height_map(self, training=None, testing=None):

        @tf.custom_gradient
        def _round_keep_gradients(_x):
            def _grad(_dy):
                return _dy

            return tf.round(_x), _grad

        def _norm_to_0_and_1(_x):
            return (_x + 1) * 0.5  # tf.sigmoid(_x)

        def _full_precise_path(_weight):
            return _norm_to_0_and_1(_weight)

        def _quantized_path(_weight, _round_op, _quantization_level_cnt=4, _adaptive=False):
            _normed_height_map = _norm_to_0_and_1(_weight)
            quantized_levels = tf.cast(_round_op(_normed_height_map * (_quantization_level_cnt - 1)),
                                       dtype=tf.float32)  # 0, 1, 2, 3
            Logger.i("[QDO] Quantization levels：", _quantization_level_cnt)
            if _adaptive:
                Logger.i("[AQDO] Adaptive quantization-aware training enabled.")
                for level in range(1, _quantization_level_cnt):
                    level_fine_tune_weight = self.quantization_level_adaptive_weight[level]
                    quantized_levels = tf.where(tf.equal(quantized_levels, level),
                                                quantized_levels + 0.5 * level_fine_tune_weight,
                                                quantized_levels)
                    tf.summary.scalar(name="level_fine_tune_weight%d" % level, data=level_fine_tune_weight)

            _quantized_height_map = quantized_levels / (_quantization_level_cnt - 1)  # 0-1

            if _adaptive and (testing is not True):
                adaptive_quantization_loss = tf.reduce_mean(tf.square(_quantized_height_map - _normed_height_map))
                tf.summary.scalar(name="adaptive_quantization_loss", data=adaptive_quantization_loss)
                self.add_loss(0.01 * adaptive_quantization_loss)  # fine-tune loss

            return _quantized_height_map

        def _alpha_blending(_path1, _path2, _cur_step, _start_step, _end_step):
            if _cur_step < _start_step:
                # Full-precision
                quantization_blending_alpha = 0.0
            elif _cur_step > _end_step:
                # Full-quantized
                quantization_blending_alpha = 1.0
            else:
                # Quantization-aware training
                quantization_blending_alpha = tf.cast(
                    1.0 - ((_end_step - _cur_step) /
                           (_end_step - _start_step)) ** 3, dtype=tf.float32)

            tf.summary.scalar(name="quantization_blending_alpha", data=quantization_blending_alpha)

            return quantization_blending_alpha * _path1 + (1.0 - quantization_blending_alpha) * _path2

        def _base_plane_wrapper(_etching_height_map_weight):
            return self.base_plane_thickness - (self.quantization_base_height * _etching_height_map_weight)

        if self.height_map_regularizer is not None and (testing is not True):
            self.add_loss(self.height_map_regularizer(self.weight_height_map))

        if self.force_full_precision:
            Logger.i("[FP] `force_full_precision` mode is enabled. "
                     "All stages will use full-precision height map without quantization.")

            final_processed_height_map = _base_plane_wrapper(_full_precise_path(self.weight_height_map))

        elif self.quantize_at_test_only:
            Logger.i("[DO] `quantize_at_test_only` mode is enabled."
                     "This mode can simulate the conventional deep optics "
                     "without considering the error caused by fabrication quantization.")
            assert not self.alpha_blending, "When `quantize_at_test_only` mode is enabled, " \
                                            "quantization-aware training option should not be True."
            assert not self.adaptive_quantization, "When `quantize_at_test_only` mode is enabled, " \
                                                   "adaptive quantization-aware training option should not be True."
            if testing is None:
                Logger.w("Argument `testing` is None in `quantize_at_test_only` mode.")
            if training is None:
                Logger.w("Argument `training` is None None in `quantize_at_test_only` mode.")
            if not training and testing:
                Logger.i("Testing in `quantize_at_test_only` mode, the DOE height map will be quantized.")

                final_processed_height_map = _base_plane_wrapper(
                    _quantized_path(self.weight_height_map,
                                    _round_op=tf.round,
                                    _quantization_level_cnt=self.quantization_level_cnt,
                                    _adaptive=False))
            else:
                Logger.i("Training in `quantize_at_test_only` mode, the DOE height map will be full-precision.")
                final_processed_height_map = _base_plane_wrapper(_full_precise_path(self.weight_height_map))
        else:
            Logger.i("[QDO] `quantization-aware` mode is enabled.")
            if self.alpha_blending:
                Logger.i("[QDO] using quantization-aware approach: <alpha_blending>.")

                final_processed_height_map = _base_plane_wrapper(_alpha_blending(
                    _path1=_quantized_path(
                        self.weight_height_map, _round_op=tf.round, _quantization_level_cnt=self.quantization_level_cnt,
                        _adaptive=self.adaptive_quantization),
                    _path2=_full_precise_path(self.weight_height_map),
                    _cur_step=self.step_counter,
                    _start_step=self.ALPHA_BLENDING_START_STEP,
                    _end_step=self.ALPHA_BLENDING_END_STEP))

            else:
                Logger.i("[QDO] using quantization-aware approach: <STE>.")
                final_processed_height_map = _base_plane_wrapper(_quantized_path(
                    _weight=self.weight_height_map, _round_op=_round_keep_gradients,
                    _quantization_level_cnt=self.quantization_level_cnt, _adaptive=False))

        ideal_cond = _base_plane_wrapper(_full_precise_path(self.weight_height_map))
        quantization_error_mae = tf.reduce_mean(tf.abs(ideal_cond - final_processed_height_map))
        quantization_error_mse = tf.reduce_mean(tf.square(ideal_cond - final_processed_height_map))
        tf.summary.scalar(name="quantization_error_mae", data=quantization_error_mae)
        tf.summary.scalar(name="quantization_error_mse", data=quantization_error_mse)
        # !=== QE Record

        tf.summary.scalar(name="step_counter", data=self.step_counter)
        if training:
            self.step_counter.assign_add(1)  # increase step

        return final_processed_height_map

    def call(self, inputs, training=None, testing=None, **kwargs):
        height_map = self.preprocess_height_map(training=training, testing=testing)
        return self.modulate(input_field=inputs,
                             preprocessed_height_map=height_map,
                             height_map_regularizer=None,
                             height_tolerance=self.height_tolerance,
                             wave_length_list=self.wave_length_list,
                             wavelength_to_refractive_index_func=self.wavelength_to_refractive_index_func)

class MetalensLayer(BaseMetalensLayer):

    def build(self, input_shape):
        _, height, width, _ = input_shape
        self.height_map_shape = int(height / 2)
        self.generalizable_pre_build()

        self.weight_height_map = self.add_weight(name="weight_height_map_radius_1d",
                                                 shape=self.height_map_shape,
                                                 dtype=tf.float32,
                                                 trainable=True,
                                                 initializer=self.height_map_initializer,
                                                 constraint=lambda x: tf.clip_by_value(x, -1, 1))

    def preprocess_height_map(self, training=None, testing=None):
        height_map_1d = self.weight_height_map

        radius = self.height_map_shape
        diameter = 2 * radius
        [x, y] = np.mgrid[0:diameter // 2, 0:diameter // 2].astype(np.float32)
        radius_distance = tf.sqrt(x ** 2 + y ** 2)

        height_map_quad = tf.where(tf.logical_and(tf.less(radius_distance, 1.0),
                                                  tf.less_equal(0.0, radius_distance)),
                                   height_map_1d[0], 0.0)
        for r in range(1, radius - 1):
            height_map_quad += tf.where(tf.logical_and(tf.less(radius_distance, tf.cast(r + 1, dtype=tf.float32)),
                                                       tf.less_equal(tf.cast(r, dtype=tf.float32), radius_distance)),
                                        height_map_1d[r], 0.0)

        height_map_quad = (height_map_quad + 1) * 0.5

        height_map_full = _copy_quad_to_full(height_map_quad)

        height_map = tf.reshape(height_map_full, shape=[1, diameter, diameter, 1])

        return height_map
