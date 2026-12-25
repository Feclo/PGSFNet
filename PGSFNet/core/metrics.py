import tensorflow as tf


def ssim_metric(ground_truth, prediction):
    return tf.reduce_mean(tf.image.ssim(ground_truth, prediction, max_val=1.0))


def psnr_metric(ground_truth, prediction):
    mse = tf.reduce_mean(tf.square(ground_truth - prediction))
    return tf.math.subtract(
        (20.0 * tf.math.log(1.0) / tf.math.log(10.0)),
        ((10.0 / tf.math.log(10.0)) * tf.math.log(mse)),
    )


def rmse_metric(ground_truth, prediction):
    return tf.sqrt(tf.reduce_mean(tf.square(prediction - ground_truth)))


def psnr_hyper_metric(ground_truth, prediction):
    ch = ground_truth.shape[-1]
    gt_ch = tf.split(ground_truth, num_or_size_splits=ch, axis=-1)
    pred_ch = tf.split(prediction, num_or_size_splits=ch, axis=-1)
    psnr_sum = 0.0
    for i in range(ch):
        channel_mse = tf.reduce_mean(tf.square(gt_ch[i] - pred_ch[i]))
        channel_psnr = tf.math.subtract(
            (20.0 * tf.math.log(tf.reduce_max(gt_ch[i])) / tf.math.log(10.0)),
            ((10.0 / tf.math.log(10.0)) * tf.math.log(channel_mse)),
        )
        psnr_sum += channel_psnr
    return tf.math.divide(psnr_sum, tf.cast(ch, tf.float32))


def sam_metric(ground_truth, prediction):
    numerator = tf.reduce_sum(tf.multiply(prediction, ground_truth), axis=-1)
    denominator = tf.linalg.norm(ground_truth, axis=-1) * tf.linalg.norm(prediction, axis=-1)
    cosine_val = tf.clip_by_value(
        tf.math.divide_no_nan(numerator, denominator), clip_value_min=-1.0, clip_value_max=1.0
    )
    return tf.reduce_mean(tf.acos(cosine_val))


def ergas_metric(ground_truth, prediction, eps=1e-6):
    ch = ground_truth.shape[-1]
    gchs = tf.split(ground_truth, ch, axis=-1)
    pchs = tf.split(prediction, ch, axis=-1)
    _ergas = 0.0
    for i in range(ch):
        mse = tf.reduce_mean(tf.square(pchs[i] - gchs[i]))
        mean_gt = tf.reduce_mean(gchs[i])
        _ergas += mse / (tf.square(mean_gt) + eps)
    return 100.0 * tf.sqrt(_ergas / tf.cast(ch, tf.float32))


def spectral_fidelity(f1, f2):
    numerator = tf.reduce_sum(tf.square(f1 - f2))
    denominator = tf.reduce_sum(tf.square(f1))
    return tf.cond(
        denominator > 0,
        lambda: 1.0 - tf.sqrt(numerator / denominator),
        lambda: tf.constant(0.0, dtype=tf.float32),
    )


def average_spectral_fidelity(ground_truth, prediction):
    ch = ground_truth.shape[-1]
    gt_flat = tf.reshape(ground_truth, (-1, ch))
    pred_flat = tf.reshape(prediction, (-1, ch))
    return tf.reduce_mean(spectral_fidelity(gt_flat, pred_flat))
