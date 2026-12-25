import tensorflow as tf
from tensorflow.python.ops.image_ops_impl import ResizeMethod

def decode_rgb_8bit_png(file_path):
    png_image = tf.image.decode_png(contents=tf.io.read_file(file_path), channels=3, dtype=tf.uint8)
    tf.print("Decoding 8-bit RGB PNG: max_val=", tf.reduce_max(png_image), "min_val", tf.reduce_min(png_image),
             "<shape=", png_image.shape, ">@", file_path)
    png_image = tf.cast(png_image, tf.float32)
    png_image /= 255
    return png_image

def safe_crop_to_bounding_box(image, offset_h, offset_w, target_h, target_w):
    image_shape = tf.shape(image)
    height = image_shape[0]
    width = image_shape[1]
    if offset_w + target_w > width:
        offset_w = width - target_w
    if offset_h + target_h > height:
        offset_h = height - target_h
    return tf.image.crop_to_bounding_box(image, offset_h, offset_w, target_w, target_h)

def flat_map_512_patches_from_dataset(_img):
    flat_map_operation_list = [tf.image.resize(images=_img, size=[512, 512], method=ResizeMethod.NEAREST_NEIGHBOR)]
    for i in range(0, 1024, 512):
        for j in range(0, 1024, 512):
            flat_map_operation_list.append(safe_crop_to_bounding_box(_img, i, j, 512, 512))
    return tf.data.Dataset.from_tensor_slices(flat_map_operation_list)
