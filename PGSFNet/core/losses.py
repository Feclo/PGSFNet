import tensorflow as tf


def mae_loss(gt, pred):
    return tf.reduce_mean(tf.abs(gt - pred))


def mse_loss(gt, pred):
    return tf.reduce_mean(tf.square(gt - pred))


def ssim_loss(gt, pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(gt, pred, max_val=1.0))


LOSS_FUNCTION_MAP = {
    "mae": mae_loss,
    "mse": mse_loss,
    "ssim": ssim_loss,
}
