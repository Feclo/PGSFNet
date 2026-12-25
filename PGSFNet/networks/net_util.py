from optics.util import image_convolve_with_psf
from optics.sensor import Sensor
import tensorflow as tf
from tensorflow.keras import layers, Model

from optics.sensor_srfs import inverse_simulated_rgb_channel_camera_spectral_response_function, inverse_simulated_rgb_channel_camera_spectral_response_function_matrix, inverse_simulated_rgb_channel_camera_spectral_response_function_inv

def adjoint_backprojection(compress_image, psf, custom_srf=None):
    if custom_srf is not None:
        srf_matrix = custom_srf / 100.0
        srf_matrix = tf.reverse(srf_matrix, axis=[0])
        hyper_image_fore = tf.matmul(compress_image, srf_matrix)  # [B,H,W,L]
    else:
        hyper_image_fore = inverse_simulated_rgb_channel_camera_spectral_response_function_matrix(
            compress_image, target_channel_num=psf.shape[-1]
        )

    hyper_image_fore = image_convolve_with_psf(hyper_image_fore, psf, adjoint=True)
    return hyper_image_fore

import collections
from tensorflow.keras.layers import Dense, Layer

#     B, H, W, L = 1, 512, 512, 31  # batch, height, width, spectral channels
#
#     A_layer.build(x.shape)
#
#
#     AT_layer.build(y.shape)
#
#
#

fai_trans = adjoint_backprojection
