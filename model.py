import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# DropPath (Stochastic Depth)
class DropPath(layers.Layer):
    """
    Randomly drops the entire residual branch for a sample during training.
    """

    def __init__(self, drop_prob=0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, x, training=False):
        if not training or self.drop_prob == 0.0:
            return x

        keep_prob = 1.0 - self.drop_prob

        shape = (
            tf.shape(x)[0],
            *([1] * (len(x.shape) - 1))
        )

        random_tensor = tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.cast(random_tensor < keep_prob, x.dtype)

        return x * binary_tensor / keep_prob

    def get_config(self):
        config = super().get_config()
        config.update({"drop_prob": self.drop_prob})
        return config


#  Patch Embedding
class PatchEmbedding(layers.Layer):

    def __init__(self, img_size=28, patch_size=7, in_channels=1, embed_dim=64, **kwargs):
        super().__init__(**kwargs)

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = layers.Conv2D(filters=embed_dim, kernel_size=patch_size, strides=patch_size, padding="valid", name="patch_embedding_proj")

    def call(self, x):
        x = self.proj(x)
        x = tf.reshape(x, [tf.shape(x)[0], -1, self.embed_dim])

        return x

    def get_config(self):
        config = super().get_config()
        config.update({"img_size": self.img_size, "patch_size": self.patch_size, "in_channels": self.in_channels, "embed_dim": self.embed_dim})

        return config


# Shifted Patch Tokenization (SPT)
class ShiftedPatchEmbedding(layers.Layer):

    def __init__(self, img_size=28, patch_size=7, in_channels=1, embed_dim=64, **kwargs):
        super().__init__(**kwargs)

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.n_patches = (img_size // patch_size) ** 2

        # SPT uses 5C input channels: original + 4 shifted versions
        self.proj = layers.Conv2D(filters=embed_dim, kernel_size=patch_size, strides=patch_size, padding="valid", name="spt_embedding_proj")

    def call(self, x):


        shift_size = self.patch_size // 2
        s = shift_size

        # ------------------------------------------------
        # Four diagonal shifts
        # ------------------------------------------------
        shift_down_right = tf.pad(x[:, :-s, :-s, :], [[0, 0], [s, 0], [s, 0], [0, 0]])
        shift_down_left = tf.pad(x[:, :-s, s:, :], [[0, 0], [s, 0], [0, s], [0, 0]])
        shift_up_right = tf.pad(x[:, s:, :-s, :], [[0, 0], [0, s], [s, 0], [0, 0]])
        shift_up_left = tf.pad(x[:, s:, s:, :], [[0, 0], [0, s], [0, s], [0, 0]])

        # Concatenate original + four shifted versions
        x = tf.concat([x, shift_down_right, shift_down_left, shift_up_right, shift_up_left], axis=-1)

        # Patch embedding
        x = self.proj(x)

        # Flatten patches
        x = tf.reshape(x, [tf.shape(x)[0], -1, self.embed_dim])

        return x

    def get_config(self):
        config = super().get_config()
        config.update({"img_size": self.img_size, "patch_size": self.patch_size, "in_channels": self.in_channels, "embed_dim": self.embed_dim})

        return config


# Multi-Head Self-Attention
class MultiHeadSelfAttention(layers.Layer):

    def __init__(self, embed_dim, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout_rate = dropout
        self.qkv = layers.Dense(embed_dim * 3, name="qkv")
        self.proj = layers.Dense(embed_dim, name="proj")
        self.dropout = layers.Dropout(dropout)

    def call(self, x, training=False):

        B = tf.shape(x)[0]
        N = tf.shape(x)[1]

        # ------------------------------------------------
        # QKV projection
        # ------------------------------------------------
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B, N, 3, self.num_heads, self.head_dim])

        # (B, N, 3, heads, head_dim)
        #       ↓
        # (3, B, heads, N, head_dim)

        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])

        q, k, v = qkv[0], qkv[1], qkv[2]

        # ------------------------------------------------
        # Attention
        # ------------------------------------------------
        attn = tf.matmul(q, k, transpose_b=True)
        attn = attn * self.scale
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)

        # Weighted sum
        x = tf.matmul(attn, v)

        # (B, heads, N, head_dim)
        #          ↓
        # (B, N, heads, head_dim)

        x = tf.transpose(x, [0, 2, 1, 3])

        # Merge heads
        x = tf.reshape(x, [B, N, self.embed_dim])

        # Output projection
        x = self.proj(x)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads, "dropout": self.dropout_rate})

        return config


# Locality Self-Attention (LSA)
class LocalitySelfAttention(layers.Layer):

    def __init__(self, embed_dim, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_rate = dropout
        self.qkv = layers.Dense(embed_dim * 3, name="qkv")
        self.proj = layers.Dense(embed_dim, name="proj")
        self.dropout = layers.Dropout(dropout)

    def build(self, input_shape):

        # Learnable temperature parameter.
        #
        # NonNeg keeps it >= 0.
        # epsilon is added during division below to avoid division by zero.

        self.temperature = self.add_weight(
            name="temperature",
            shape=(1,),
            initializer=tf.constant_initializer(0.5),
            constraint=tf.keras.constraints.NonNeg(),
            trainable=True
        )

        super().build(input_shape)

    def call(self, x, training=False):

        B = tf.shape(x)[0]
        N = tf.shape(x)[1]

        # ------------------------------------------------
        # QKV
        # ------------------------------------------------
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B, N, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention logits
        attn = tf.matmul(q, k, transpose_b=True)

        # LSA temperature
        attn = attn / (self.temperature + 1e-6)

        # ------------------------------------------------
        # Remove self-attention
        #
        # Diagonal = -infinity
        # Other positions = 0
        # ------------------------------------------------
        mask = tf.eye(N, dtype=attn.dtype)
        mask = tf.reshape(mask, [1, 1, N, N])
        attn = attn + (mask * tf.cast(-1e9, attn.dtype))

        # Softmax
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)

        # ------------------------------------------------
        # Weighted value
        # ------------------------------------------------

        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B, N, self.embed_dim])
        x = self.proj(x)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads, "dropout": self.dropout_rate})

        return config


#  Transformer Block
class TransformerBlock(layers.Layer):

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0, drop_path=0.0, use_lsa=False, **kwargs):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.drop_path_rate = drop_path
        self.use_lsa = use_lsa

        # Attention normalization
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name="norm1")

        # Attention
        if use_lsa:
            self.attn = LocalitySelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, name="lsa")
        else:
            self.attn = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, name="msa")

        self.drop_path1 = DropPath(drop_path, name="drop_path_attn")

        # MLP normalization
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name="norm2")

        # MLP
        hidden_dim = int(embed_dim * mlp_ratio)

        self.mlp = keras.Sequential(
            [
                layers.Dense(hidden_dim, activation="gelu", name="fc1"),
                layers.Dropout(dropout, name="dropout1"),
                layers.Dense(embed_dim, name="fc2"),
                layers.Dropout(dropout, name="dropout2")
            ],
            name="mlp"
        )

        self.drop_path2 = DropPath(drop_path, name="drop_path_mlp")

    def call(self, x, training=False):

        # Attention residual
        x = x + self.drop_path1(self.attn(self.norm1(x), training=training), training=training)

        # MLP residual
        x = x + self.drop_path2(self.mlp(self.norm2(x), training=training), training=training)

        return x

    def get_config(self):
        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout_rate,
            "drop_path": self.drop_path_rate,
            "use_lsa": self.use_lsa
        })

        return config


# Vision Transformer
class VisionTransformer(layers.Layer):
    """
    Vision Transformer / SL-ViT.
    use_spt=False, use_lsa=False -> Standard ViT
    use_spt=True, use_lsa=True -> SL-ViT
    """

    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        depth=4,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.1,
        drop_path_rate=0.0,
        use_spt=False,
        use_lsa=False,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.drop_path_rate = drop_path_rate
        self.use_spt = use_spt
        self.use_lsa = use_lsa

        # Patch embedding
        if use_spt:
            self.patch_embed = ShiftedPatchEmbedding(img_size=img_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim, name="spt")

        else:
            self.patch_embed = PatchEmbedding(img_size=img_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim, name="patch_embedding")

        self.n_patches = (self.patch_embed.n_patches)

        # Dropout after positional embedding
        self.pos_drop = layers.Dropout(dropout, name="position_dropout")

        # ------------------------------------------------
        # Transformer blocks
        # ------------------------------------------------

        # Linear DropPath schedule.
        #
        # For the recommended fair comparison:
        # drop_path_rate = 0.0
        #
        # Therefore all values are zero.

        dpr = [
            drop_path_rate * i / max(depth - 1, 1)
            for i in range(depth)
        ]

        self.blocks = []

        for i in range(depth):

            block = TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=dpr[i],
                use_lsa=use_lsa,
                name=f"transformer_block_{i}"
            )

            self.blocks.append(block)

        # Final normalization
        self.norm = layers.LayerNormalization(epsilon=1e-6, name="final_norm")

        # Classification head
        self.head = layers.Dense(num_classes, name="classification_head")

    def build(self, input_shape):

        # ------------------------------------------------
        # Position embedding
        #
        # +1 because of CLS token
        # ------------------------------------------------

        self.pos_embed = self.add_weight(
            name="pos_embed",
            shape=(1, self.n_patches + 1, self.embed_dim),
            initializer=tf.random_normal_initializer(stddev=0.02),
            trainable=True
        )

        # CLS token
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, self.embed_dim),
            initializer=tf.random_normal_initializer(stddev=0.02),
            trainable=True
        )

        super().build(input_shape)

    def call(self, x, training=False):

        B = tf.shape(x)[0]

        # Patch embedding
        x = self.patch_embed(x)

        # Shape: (B, N, D)
        # Add CLS token
        cls_tokens = tf.tile(self.cls_token, [B, 1, 1])
        x = tf.concat([cls_tokens, x], axis=1)

        # Shape: (B, N+1, D)
        # Positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x, training=training)

        # Transformer
        for block in self.blocks:
            x = block(x, training=training)

        # Final normalization
        x = self.norm(x)

        # CLS token
        x = x[:, 0]

        # Classification
        x = self.head(x)

        return x

    def get_config(self):

        config = super().get_config()

        config.update({
            "img_size": self.img_size,
            "patch_size": self.patch_size,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout_rate,
            "drop_path_rate": self.drop_path_rate,
            "use_spt": self.use_spt,
            "use_lsa": self.use_lsa
        })

        return config


# Standard ViT
def create_vit_standard(
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    embed_dim=64,
    depth=4,
    num_heads=4,
    mlp_ratio=2.0,
    dropout=0.1,
    drop_path_rate=0.0
):


    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        use_spt=False,
        use_lsa=False,
        name="vit_standard"
    )


# SL-ViT
def create_vit_improved(
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    embed_dim=64,
    depth=4,
    num_heads=4,
    mlp_ratio=2.0,
    dropout=0.1,
    drop_path_rate=0.0
):


    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        use_spt=True,
        use_lsa=True,
        name="sl_vit"
    )


# Complete Classifier Model
def build_classifier(
    model_type="sl_vit",
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    embed_dim=64,
    depth=4,
    num_heads=4,
    mlp_ratio=2.0,
    dropout=0.1,
    drop_path_rate=0.0
):


    inputs = keras.Input(shape=(img_size, img_size, in_channels), name="image")

    # Standard ViT
    if model_type == "vit":

        vit = create_vit_standard(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            drop_path_rate=drop_path_rate
        )

    # SL-ViT
    elif model_type == "sl_vit":

        vit = create_vit_improved(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            drop_path_rate=drop_path_rate
        )

    else:
        raise ValueError(f"model_type must be 'vit' or 'sl_vit', got: {model_type}")

    # ------------------------------------------------
    # Build complete model
    # ------------------------------------------------

    outputs = vit(inputs)
    model = keras.Model(inputs=inputs, outputs=outputs, name=model_type)

    return model