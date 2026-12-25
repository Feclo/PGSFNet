import tensorflow as tf

def get_norm():
    return tf.keras.layers.LayerNormalization

class PatchEmbed(tf.keras.layers.Layer):
    """
    TF(NHWC): [B, H, W, C] -> [B, H/patch, W/patch, embed_dim]
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = patch_size

        self.proj = tf.keras.layers.Conv2D(
            filters=embed_dim,
            kernel_size=kernel_size,
            strides=patch_size,
            padding="same",
            use_bias=True
        )

    def call(self, x):
        return self.proj(x)

class PatchUnEmbed(tf.keras.layers.Layer):
    """
    TF(NHWC): [B, H, W, embed_dim] -> [B, H, W, out_chans]
    """

    def __init__(self, patch_size=4, out_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.out_chans = out_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = 1

        self.proj = tf.keras.layers.Conv2D(
            filters=out_chans,
            kernel_size=kernel_size,
            strides=1,
            padding="same",
            use_bias=True
        )

    def call(self, x):
        return self.proj(x)

class FFN(tf.keras.layers.Layer):
    def __init__(self, dim, name=None):
        super().__init__(name=name)
        self.dim = dim

        self.conv_init = tf.keras.layers.Conv2D(
            filters=dim * 2,
            kernel_size=1,
            strides=1,
            padding="valid",
            use_bias=True
        )

        self.conv1_1 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=3, strides=1, padding="same", use_bias=True
        )
        self.conv1_2 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=5, strides=1, padding="same", use_bias=True
        )
        self.conv1_3 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7, strides=1, padding="same", use_bias=True
        )

        self.conv_fina = tf.keras.layers.Conv2D(
            filters=dim,
            kernel_size=1,
            strides=1,
            padding="valid",
            use_bias=True
        )

    def call(self, x):
        x = self.conv_init(x)
        x = tf.split(x, num_or_size_splits=4, axis=-1)

        x0 = x[0]
        x1 = self.conv1_1(x[1])
        x2 = self.conv1_2(x[2])
        x3 = self.conv1_3(x[3])

        x = tf.concat([x0, x1, x2, x3], axis=-1)
        x = tf.nn.gelu(x)
        return self.conv_fina(x)

class SpatialTokenMixer(tf.keras.layers.Layer):
    def __init__(self, dim, name=None):
        super().__init__(name=name)
        self.dim = dim

        self.c_dilated_1 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=3,
            strides=1,
            dilation_rate=1,
            padding="same",
            use_bias=True
        )
        self.c_dilated_2 = tf.keras.layers.DepthwiseConv2D(
            kernel_size=3,
            strides=1,
            dilation_rate=2,
            padding="same",
            use_bias=True
        )

    def call(self, x):
        x1, x2 = tf.split(x, num_or_size_splits=2, axis=-1)
        cd1 = self.c_dilated_1(x1)
        cd2 = self.c_dilated_2(x2)
        return tf.concat([cd1, cd2], axis=-1)

class FourierUnit(tf.keras.layers.Layer):
    def __init__(self, in_channels, out_channels, groups=1, name=None):
        super().__init__(name=name)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups

        self.bn = get_norm()(axis=-1)
        self.fdc = tf.keras.layers.Conv2D(
            filters=out_channels * 2 * groups,
            kernel_size=1,
            strides=1,
            padding="valid",
            groups=groups,
            use_bias=True
        )
        self.weight_conv = tf.keras.layers.Conv2D(
            filters=groups,
            kernel_size=1,
            strides=1,
            padding="valid",
            use_bias=True
        )
        self.fpe = tf.keras.layers.DepthwiseConv2D(
            kernel_size=3,
            strides=1,
            padding="same",
            use_bias=True
        )

    def call(self, x, training=False):
        x = tf.cast(x, tf.float32)

        b = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = tf.shape(x)[3]

        n = tf.cast(h * w, tf.float32)
        scale = tf.sqrt(n)

        x_bc_hw = tf.transpose(x, [0, 3, 1, 2])
        x_bc_hw = tf.reshape(x_bc_hw, [-1, h, w])

        ffted = tf.signal.rfft2d(x_bc_hw)
        ffted = ffted / tf.cast(scale, ffted.dtype)

        wf = tf.shape(ffted)[-1]
        ffted = tf.reshape(ffted, [b, c, h, wf])

        real = tf.math.real(ffted)
        imag = tf.math.imag(ffted)
        ffted = tf.stack([real, imag], axis=-1)
        ffted = tf.transpose(ffted, [0, 2, 3, 1, 4])
        ffted = tf.reshape(ffted, [b, h, wf, 2 * c])

        ffted = self.bn(ffted)
        ffted = self.fpe(ffted) + ffted

        dy_weight = self.weight_conv(ffted)
        dy_weight = tf.nn.softmax(dy_weight, axis=-1)

        ffted = self.fdc(ffted)
        ffted = tf.reshape(ffted, [b, h, wf, self.groups, 2 * c])
        ffted = tf.einsum("bhwgc,bhwg->bhwc", ffted, dy_weight)
        ffted = tf.nn.gelu(ffted)

        ffted = tf.reshape(ffted, [b, h, wf, c, 2])
        ffted = tf.transpose(ffted, [0, 3, 1, 2, 4])

        real = ffted[..., 0]
        imag = ffted[..., 1]
        ffted_complex = tf.complex(real, imag)
        ffted_complex = tf.reshape(ffted_complex, [-1, h, wf])

        output = tf.signal.irfft2d(
            ffted_complex,
            fft_length=tf.stack([h, w])
        )
        output = output * scale

        output = tf.reshape(output, [b, c, h, w])
        return tf.transpose(output, [0, 2, 3, 1])

class FrequencyTokenMixer(tf.keras.layers.Layer):

    def __init__(self, dim, name=None, **kwargs):
        super().__init__(name=name)
        self.dim = dim

        self.conv_init = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                filters=dim * 2,
                kernel_size=1,
                strides=1,
                padding="valid",
                use_bias=True
            ),
            tf.keras.layers.Activation(tf.nn.gelu)
        ])

        self.ffc = FourierUnit(
            in_channels=self.dim * 2,
            out_channels=self.dim * 2
        )

        self.conv_fina = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                filters=dim,
                kernel_size=1,
                strides=1,
                padding="valid",
                use_bias=True
            ),
            tf.keras.layers.Activation(tf.nn.gelu)
        ])

    def call(self, x, training=False):
        x = self.conv_init(x)
        x0 = x
        x = self.ffc(x, training=training)
        return self.conv_fina(x + x0)

class Mixer(tf.keras.layers.Layer):
    def __init__(
        self,
        dim,
        token_mixer_for_local=SpatialTokenMixer,
        global_branch_type="hybrid",
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.mixer_local = token_mixer_for_local(dim=dim)
        self.mixer_gloal = FrequencyTokenMixer(dim=dim)
        self.conv_init = tf.keras.layers.Conv2D(
            filters=2 * dim, kernel_size=1, strides=1, padding="valid", use_bias=True
        )
        self.ca_conv = tf.keras.layers.Conv2D(
            filters=dim, kernel_size=1, strides=1, padding="valid", use_bias=True
        )
        self.ca_conv1 = tf.keras.layers.Conv2D(
            filters=dim, kernel_size=1, strides=1, padding="valid", activation="relu", use_bias=True
        )
        self.ca_conv2 = tf.keras.layers.Conv2D(
            filters=2 * dim, kernel_size=1, strides=1, padding="valid", activation="sigmoid", use_bias=True
        )

    def call(self, x, training=False):
        x = self.conv_init(x)
        x1, x2 = tf.split(x, num_or_size_splits=2, axis=-1)
        x_local = self.mixer_local(x1)
        x_global = self.mixer_gloal(x2, training=training)
        x = tf.concat([x_local, x_global], axis=-1)
        x = tf.nn.gelu(x)
        ca = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        ca = self.ca_conv1(ca)
        ca = self.ca_conv2(ca)
        x = ca * x
        return self.ca_conv(x)

class Block(tf.keras.layers.Layer):
    def __init__(
        self,
        dim,
        norm_layer=get_norm(),
        global_branch_type="fourier",
        attention_window_size=(8, 8),
        attention_num_heads=4,
        attention_downsample=False,
        attention_downsample_factor=2,
        name=None
    ):
        super().__init__(name=name)
        self.dim = dim

        self.norm1 = norm_layer(axis=-1)
        self.norm2 = norm_layer(axis=-1)

        self.mixer = Mixer(
            dim=self.dim,
            global_branch_type=global_branch_type,
            attention_window_size=attention_window_size,
            attention_num_heads=attention_num_heads,
            attention_downsample=attention_downsample,
            attention_downsample_factor=attention_downsample_factor
        )
        self.ffn = FFN(dim=self.dim)
        self.beta = None
        self.gamma = None

    def build(self, input_shape):
        self.beta = self.add_weight(
            name="beta",
            shape=(1, 1, 1, self.dim),
            initializer="zeros",
            trainable=True
        )
        self.gamma = self.add_weight(
            name="gamma",
            shape=(1, 1, 1, self.dim),
            initializer="zeros",
            trainable=True
        )
        super().build(input_shape)

    def call(self, x, training=False):
        residual = x
        x = self.norm1(x)
        x = self.mixer(x, training=training)
        x = x * self.beta + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        return x * self.gamma + residual

class Stage(tf.keras.layers.Layer):
    def __init__(
        self,
        depth,
        in_channels,
        global_branch_type="fourier",
        attention_window_size=(8, 8),
        attention_num_heads=4,
        attention_downsample=False,
        attention_downsample_factor=2,
        name=None
    ):
        super().__init__(name=name)
        self.depth = depth
        self.in_channels = in_channels

        self.blocks = [
            Block(
                dim=in_channels,
                norm_layer=get_norm(),
                global_branch_type=global_branch_type,
                attention_window_size=attention_window_size,
                attention_num_heads=attention_num_heads,
                attention_downsample=attention_downsample,
                attention_downsample_factor=attention_downsample_factor,
                name=f"block_{i}"
            )
            for i in range(depth)
        ]

    def call(self, x, training=False):
        for blk in self.blocks:
            x = blk(x, training=training)
        return x

class SpatialFrequencyHybridBackbone(tf.keras.Model):

    def __init__(
        self,
        in_chans=25,
        out_chans=25,
        patch_size=1,
        embed_dim=32,
        depth=1,
        embed_kernel_size=3,
        global_branch_type="fourier",
        attention_window_size=(8, 8),
        attention_num_heads=4,
        attention_downsample=False,
        attention_downsample_factor=2,
        name="SpatialFrequencyHybridBackbone"
    ):
        super().__init__(name=name)

        self.patch_size = patch_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.embed_dim = embed_dim
        self.depth = depth
        self.global_branch_type = global_branch_type
        self.attention_downsample = attention_downsample
        self.attention_downsample_factor = attention_downsample_factor

        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            kernel_size=embed_kernel_size
        )

        self.layer = Stage(
            depth=depth,
            in_channels=embed_dim,
            global_branch_type=global_branch_type,
            attention_window_size=attention_window_size,
            attention_num_heads=attention_num_heads,
            attention_downsample=attention_downsample,
            attention_downsample_factor=attention_downsample_factor
        )

        self.patch_unembed = PatchUnEmbed(
            patch_size=patch_size,
            out_chans=out_chans,
            embed_dim=embed_dim,
            kernel_size=3
        )

    def call(self, x, training=False):
        copy0 = x
        x = self.patch_embed(x)
        x = self.layer(x, training=training)
        x = self.patch_unembed(x)
        return copy0 + x

# ):
#     )
