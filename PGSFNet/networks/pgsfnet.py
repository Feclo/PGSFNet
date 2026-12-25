import tensorflow as tf

from networks.net_util import adjoint_backprojection
from networks.sfhformer import SpatialFrequencyHybridBackbone


class SpatialFrequencyBackbone(tf.keras.layers.Layer):
    def __init__(self, dim=25, **kwargs):
        super().__init__()
        self.dim = dim
        self.sfhb = SpatialFrequencyHybridBackbone(
            in_chans=dim,
            out_chans=dim,
            patch_size=1,
            embed_dim=32,
            depth=1,
            embed_kernel_size=3,
            global_branch_type="hybrid",
        )

    def call(self, x, training=False):
        return self.sfhb(x, training=training)


class PGSFNet(tf.keras.Model):
    """Physics-Guided Spatial-Frequency Reconstruction Network (PGSFNet)."""

    def __init__(self, in_channels=3, out_channels=25, dim=25):
        super().__init__(name="PGSFNet")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim = dim

        self.embedding1 = tf.keras.layers.Conv2D(dim, kernel_size=3, padding="same", use_bias=False)
        self.embedding2 = tf.keras.layers.Conv2D(dim, kernel_size=3, padding="same", use_bias=False)
        self.embedding = tf.keras.layers.Conv2D(dim, kernel_size=3, padding="same", use_bias=False)
        self.backbone = SpatialFrequencyBackbone(dim=dim)
        self.mapping = tf.keras.layers.Conv2D(out_channels, kernel_size=3, padding="same", use_bias=False)

    def call(self, inputs, training=False):
        x, psf = inputs
        x = tf.ensure_shape(x, [None, 512, 512, self.in_channels])
        psf = tf.ensure_shape(psf, [512, 512, 1, self.out_channels])

        init_hsi = adjoint_backprojection(x, psf)
        init_hsi = tf.ensure_shape(init_hsi, [None, 512, 512, self.out_channels])

        x_feat = self.embedding1(x)
        init_feat = self.embedding2(init_hsi)
        fea = self.embedding(tf.concat([x_feat, init_feat], axis=-1))
        residual = fea
        fea = self.backbone(fea, training=training)
        return self.mapping(fea + residual)


def get_pgsfnet(dim=25, in_channels=3, out_channels=25):
    return PGSFNet(in_channels=in_channels, out_channels=out_channels, dim=dim)
