import os

from core.logger import Logger
from data.data_utils import *

DATASET_PATH = {
    "ICVL512-MAT": "./datasets/ICVL",
    "NTIRE2022": "./datasets/NTIRE2022",
}

# band selector
def select_bands(x, target_channel_num=31):
    # x: [H, W, C]
    if target_channel_num == 25:
        return x[:, :, 3:28]
    else:
        return x[:, :, :target_channel_num]

def ensure_hw_c(x, h, w, c):
    return tf.ensure_shape(x, (h, w, c))

def normalize_image(img):

    return img / tf.reduce_max(img)

def flat_map_512_overlapped_patches_from_ICVL_dataset(_img, target_channel_num=31):
    """
    _img: [H,W,C]（C=target_channel_num）
    return: dataset of [512,512,C]
    """
    flat_map_operation_list = [tf.image.resize(images=_img, size=[512, 512], method=ResizeMethod.BILINEAR)]
    third_height = 464
    third_width = 434
    for i in range(0, 1392, third_height):
        for j in range(0, 1300, third_width):
            flat_map_operation_list.append(safe_crop_to_bounding_box(_img, i, j, 512, 512))

    ds = tf.data.Dataset.from_tensor_slices(flat_map_operation_list)
    ds = ds.map(lambda x: ensure_hw_c(x, 512, 512, target_channel_num),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds

# MAT loader (full)
def load_icvl_full_mat(dataset_dir, verbose=False, target_channel_num=31):
    import h5py

    def icvl_mat_generator(_mat_list):
        for _mat_path in _mat_list:
            hyper = h5py.File(_mat_path)["rad"]  # [31,H,W]
            if verbose:
                tf.print("Decoding ICVL MAT: <shape=", hyper.shape, ">@", _mat_path)
            yield hyper

    if verbose:
        Logger.i("Dataset loaded from: ", dataset_dir)

    mat_list = tf.io.matching_files(str(dataset_dir) + "/*.mat")

    mat_dataset = tf.data.Dataset.from_generator(
        icvl_mat_generator,
        args=[mat_list],
        output_types=tf.float32,
        output_shapes=(31, None, None)
    ) \
        .map(lambda x: x / 4095.0, num_parallel_calls=tf.data.AUTOTUNE) \
        .map(lambda x: tf.transpose(x, perm=[1, 2, 0]), num_parallel_calls=tf.data.AUTOTUNE) \
        .map(lambda x: select_bands(x, target_channel_num), num_parallel_calls=tf.data.AUTOTUNE)

    return mat_dataset

def load_icvl_full_mat_512(dataset_dir, cache_name, verbose=True, target_channel_num=25):
    ds = load_icvl_full_mat(dataset_dir, verbose=verbose, target_channel_num=target_channel_num) \
        .flat_map(lambda img: flat_map_512_overlapped_patches_from_ICVL_dataset(img, target_channel_num=target_channel_num)) \
        .cache((cache_name + f"-icvlmat512_{target_channel_num}ch") if cache_name else "")
    return ds

def select_middle_bands(x, target_channel_num=25):
    total_channels = x.shape[-1]

    if total_channels is not None:
        if target_channel_num > total_channels:
            raise ValueError(
                f"target_channel_num={target_channel_num} cannot be larger than total channels={total_channels}"
            )
        start = (total_channels - target_channel_num) // 2
        end = start + target_channel_num
        return x[..., start:end]

    total_channels = tf.shape(x)[-1]
    start = (total_channels - target_channel_num) // 2
    return x[..., start:start + target_channel_num]

def load_ntire_full_mat(dataset_dir, verbose=True, target_channel_num=25):
    import h5py
    import numpy as np
    """
    Load NTIRE dataset from MATLAB v7.3 .mat files (HDF5-based).
    Each file contains:
        - 'cube':   shape (482, 512, 31) in MATLAB → stored as (31, 512, 482) in HDF5
        - 'norm_factor': scalar float

    Returns a tf.data.Dataset of tensors with shape (512, 512, target_channel_num)
    """
    def ntire_mat_generator(mat_list):
        for mat_path in mat_list:
            mat_path_str = mat_path.numpy().decode('utf-8')
            try:
                with h5py.File(mat_path_str, 'r') as f:
                    cube_hdf5 = np.array(f['cube'])                 # (31, 512, 482)
                    norm_factor = np.array(f['norm_factor']).item()

                    cube = cube_hdf5.transpose((2, 1, 0))          # (482, 512, 31)

                if verbose:
                    tf.print("Loading MAT:", mat_path_str,
                             "shape=", cube.shape,
                             "norm_factor=", norm_factor)

                # normalize
                normalized_cube = cube.astype(np.float32) / float(norm_factor)

                resized_cube = tf.image.resize(
                    normalized_cube,
                    size=[512, 512],
                    method=tf.image.ResizeMethod.BILINEAR
                )  # (512, 512, 31)

                resized_cube = select_middle_bands(
                    resized_cube,
                    target_channel_num=target_channel_num
                )  # (512, 512, target_channel_num)

                yield resized_cube

            except Exception as e:
                print(f"[WARNING] Skipping corrupted or unreadable file: {mat_path_str}, error: {e}")
                continue

    mat_list = tf.io.matching_files(str(dataset_dir) + "/*.mat")

    if verbose:
        n_files = tf.shape(mat_list)[0].numpy()
        print(f"[NTIRE] Loaded from: {dataset_dir}")
        print(f"[NTIRE] Found {n_files} .mat files.")
        print(f"[NTIRE] Using middle {target_channel_num} channels.")

    dataset = tf.data.Dataset.from_generator(
        lambda: ntire_mat_generator(mat_list),
        output_types=tf.float32,
        output_shapes=(512, 512, target_channel_num)
    )

    return dataset

def load_ntire_full_mat_512(dataset_dir, cache_name="cache", verbose=True, target_channel_num=25):
    """
    Load and cache NTIRE dataset at full resolution (512x512).
    Output shape: (512, 512, target_channel_num)
    """
    dataset = load_ntire_full_mat(
        dataset_dir,
        verbose=verbose,
        target_channel_num=target_channel_num
    )
    dataset = dataset.cache((cache_name + f"-ntire_{target_channel_num}ch" if cache_name else "") if cache_name else "")
    return dataset
