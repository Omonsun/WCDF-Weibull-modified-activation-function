class Weibull(keras.layers.Layer):
    def __init__(self, shape, scale, **kwargs):
        super().__init__(**kwargs)
        self.shape = shape
        self.scale = scale

    def call(self, inputs):
        inputs = tf.cast(inputs, tf.float32)
        
        # Avoid division by zero or negative scale
        z = tf.math.maximum(inputs / self.scale, 0.0)

        # Weibull CDF: 1 - exp(-(z)^shape)
        weibull_cdf = 1.0 - tf.exp(-tf.pow(z, self.shape))

        # Optional: hard-zero for negative inputs (domain of Weibull CDF is x ≥ 0)
        output = tf.where(inputs < 0, 0.0, weibull_cdf)

        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            "shape": self.shape,
            "scale": self.scale,
        })
        return config