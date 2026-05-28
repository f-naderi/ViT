# model.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ============================================
# 1. Patch Embedding 
# ============================================
class PatchEmbedding(layers.Layer):
    def __init__(self, img_size=28, patch_size=7, embed_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        self.proj = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding='valid',
            name='patch_embedding_proj'
        )
    
    def call(self, x):
        x = self.proj(x)
        x = tf.reshape(x, [tf.shape(x)[0], -1, self.embed_dim])
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'img_size': self.img_size,
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
        })
        return config

# ============================================
# 2. Shifted Patch Tokenization (SPT)
# ============================================
class ShiftedPatchEmbedding(layers.Layer):
    def __init__(self, img_size=28, patch_size=7, embed_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        self.proj = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding='valid',
            name='spt_embedding_proj'
        )
    
    def call(self, x):
        shifts = [
            x,
            tf.pad(x[:, :-1, :-1, :], [[0,0], [1,0], [1,0], [0,0]]),
            tf.pad(x[:, :-1, 1:, :], [[0,0], [1,0], [0,1], [0,0]]),
            tf.pad(x[:, 1:, :-1, :], [[0,0], [0,1], [1,0], [0,0]]),
            tf.pad(x[:, 1:, 1:, :], [[0,0], [0,1], [0,1], [0,0]]),
        ]
        x = tf.concat(shifts, axis=-1)
        x = self.proj(x)
        x = tf.reshape(x, [tf.shape(x)[0], -1, self.embed_dim])
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'img_size': self.img_size,
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
        })
        return config

# ============================================
# 3. Multi-Head Self-Attention
# ============================================
class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout_rate = dropout
        
        self.qkv = layers.Dense(embed_dim * 3, name='qkv')
        self.proj = layers.Dense(embed_dim, name='proj')
        self.dropout = layers.Dropout(dropout)
    
    def call(self, x, training=False):
        B = tf.shape(x)[0]
        N = tf.shape(x)[1]
        
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B, N, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = tf.matmul(q, k, transpose_b=True) * self.scale
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)
        
        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B, N, self.embed_dim])
        x = self.proj(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'dropout': self.dropout_rate,
        })
        return config

# ============================================
# 4. Locality Self-Attention (LSA)
# ============================================
class LocalitySelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_rate = dropout
        
        self.qkv = layers.Dense(embed_dim * 3, name='qkv')
        self.proj = layers.Dense(embed_dim, name='proj')
        self.dropout = layers.Dropout(dropout)
        # temperature در build ساخته می‌شود
    
    def build(self, input_shape):
        self.temperature = self.add_weight(
            name='temperature',
            shape=(1,),
            initializer=tf.constant_initializer(0.5),
            trainable=True
        )
        super().build(input_shape)
    
    def call(self, x, training=False):
        B = tf.shape(x)[0]
        N = tf.shape(x)[1]
        
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B, N, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = tf.matmul(q, k, transpose_b=True)
        attn = attn / tf.abs(self.temperature)
        
        mask = 1.0 - tf.eye(N, dtype=tf.float32)
        mask = tf.reshape(mask, [1, 1, N, N])
        attn = attn * mask - 1e9 * (1.0 - mask)
        
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)
        
        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B, N, self.embed_dim])
        x = self.proj(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'dropout': self.dropout_rate,
        })
        return config

# ============================================
# 5. Transformer Block
# ============================================
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0, use_lsa=False, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        self.use_lsa = use_lsa
        
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        if use_lsa:
            self.attn = LocalitySelfAttention(embed_dim, num_heads, dropout)
        else:
            self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = keras.Sequential([
            layers.Dense(int(embed_dim * mlp_ratio), activation='gelu'),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout),
        ])
    
    def call(self, x, training=False):
        x = x + self.attn(self.norm1(x), training=training)
        x = x + self.mlp(self.norm2(x), training=training)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout_rate,
            'use_lsa': self.use_lsa,
        })
        return config

# ============================================
# 6. Vision Transformer
# ============================================
class VisionTransformer(keras.Model):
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
        self.use_spt = use_spt
        self.use_lsa = use_lsa
        
        # Patch Embedding
        if use_spt:
            self.patch_embed = ShiftedPatchEmbedding(img_size, patch_size, embed_dim)
        else:
            self.patch_embed = PatchEmbedding(img_size, patch_size, embed_dim)
        
        n_patches = self.patch_embed.n_patches
        
        # Position Embedding
        self.pos_embed = self.add_weight(
            name='pos_embed',
            shape=(1, n_patches + 1, embed_dim),
            initializer='zeros',
            trainable=True
        )
        self.cls_token = self.add_weight(
            name='cls_token',
            shape=(1, 1, embed_dim),
            initializer='zeros',
            trainable=True
        )
        
        self.pos_drop = layers.Dropout(dropout)
        
        # Transformer Blocks
        self.blocks = [
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, use_lsa)
            for _ in range(depth)
        ]
        
        self.norm = layers.LayerNormalization(epsilon=1e-6)
        self.head = layers.Dense(num_classes, name='classification_head')
    
    def call(self, x, training=False):
        B = tf.shape(x)[0]
        
        x = self.patch_embed(x)
        cls_tokens = tf.tile(self.cls_token, [B, 1, 1])
        x = tf.concat([cls_tokens, x], axis=1)
        x = x + self.pos_embed
        x = self.pos_drop(x, training=training)
        
        for block in self.blocks:
            x = block(x, training=training)
        
        x = self.norm(x)
        x = x[:, 0]
        x = self.head(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'img_size': self.img_size,
            'patch_size': self.patch_size,
            'in_channels': self.in_channels,
            'num_classes': self.num_classes,
            'embed_dim': self.embed_dim,
            'depth': self.depth,
            'num_heads': self.num_heads,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout_rate,
            'use_spt': self.use_spt,
            'use_lsa': self.use_lsa,
        })
        return config

# ============================================
# 7. helper functions
# ============================================
def create_vit_standard(
    img_size=28, patch_size=7, in_channels=1, num_classes=10,
    embed_dim=64, depth=4, num_heads=4, mlp_ratio=2.0, dropout=0.1,
):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, in_channels=in_channels,
        num_classes=num_classes, embed_dim=embed_dim, depth=depth,
        num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout,
        use_spt=False, use_lsa=False,
    )

def create_vit_improved(
    img_size=28, patch_size=7, in_channels=1, num_classes=10,
    embed_dim=64, depth=4, num_heads=4, mlp_ratio=2.0, dropout=0.1,
):
    return VisionTransformer(
        img_size=img_size, patch_size=patch_size, in_channels=in_channels,
        num_classes=num_classes, embed_dim=embed_dim, depth=depth,
        num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout,
        use_spt=True, use_lsa=True,
    )