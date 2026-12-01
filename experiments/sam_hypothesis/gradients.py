import flax
import jax
import jax.numpy as jnp


def add(a, b):
    return jax.tree_multimap(lambda x, y: x + y, a, b)


def scale(a, factor):
    return jax.tree_map(lambda x: factor * x, a)


def dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree_leaves(a), jax.tree_leaves(b)))


def norm(a):
    return jnp.sqrt(dot(a, a))


def finite(a):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_leaves(a)]))


def unit(g):
    squared = dot(g, g)
    return jax.lax.cond(squared > 0, lambda _: scale(g, 1 / jnp.sqrt(squared)),
                        lambda _: jax.tree_map(jnp.zeros_like, g), None)


def cross_entropy(logits, labels):
    return -jnp.take_along_axis(jax.nn.log_softmax(logits), labels[:, None], axis=1)[:, 0]


def criterion(module, state, images, labels, key, decay):
    def loss(params):
        with flax.nn.stateful(state) as updated:
            with flax.nn.stochastic(key):
                logits = flax.nn.Model(module, params)(images, train=True)
        data_loss = cross_entropy(logits, labels).mean()
        error = (jnp.argmax(logits, axis=-1) != labels).mean()
        return data_loss + 0.5 * decay * dot(params, params), (updated, data_loss, error)
    return loss


def local_gradients(loss, params, rho, corrected):
    (base_value, (state, base_data, _)), g = jax.value_and_grad(loss, has_aux=True)(params)
    u = unit(g)
    z = add(params, scale(u, rho))
    (probe_value, (_, probe_data, error)), adv = jax.value_and_grad(loss, has_aux=True)(z)
    correction = jax.tree_map(jnp.zeros_like, g)
    if corrected:
        projected = add(adv, scale(u, -dot(u, adv)))
        # The HVP direction is constant; H is evaluated at the original weights.
        projected = jax.tree_map(jax.lax.stop_gradient, projected)
        hv = jax.jvp(jax.grad(lambda p: loss(p)[0]), (params,), (projected,))[1]
        correction = jax.lax.cond(dot(g, g) > 0,
            lambda _: scale(hv, rho / norm(g)),
            lambda _: jax.tree_map(jnp.zeros_like, g), None)
    metrics = dict(base_criterion=base_value, probe_criterion=probe_value,
                   base_data_loss=base_data, probe_data_loss=probe_data,
                   probe_error=error, base_gradient_norm_local=norm(g),
                   adv_gradient_norm_local=norm(adv),
                   applied_correction_norm_local=norm(correction),
                   zero_gradient_local=(dot(g, g) == 0).astype(jnp.float32))
    return adv, correction, g, state, metrics


def make_step(module, config, method):
    groups = config['batch_size'] // config['local_batch_size']

    def step(optimizer, states, images, labels, key, rho, lr):
        params = optimizer.target.params
        zeros = jax.tree_map(jnp.zeros_like, params)
        x = images.reshape((groups, config['local_batch_size'], 32, 32, 3))
        y = labels.reshape((groups, config['local_batch_size']))
        keys = jax.random.split(key, groups)

        def micro(accumulated, inputs):
            state, bx, by, rng = inputs
            loss = criterion(module, state, bx, by, rng, config['weight_decay'])
            adv, correction, _, new_state, metrics = local_gradients(
                loss, params, rho, method == 'cr')
            direction = add(adv, correction)
            metrics['finite'] = finite((direction, new_state, metrics)).astype(jnp.float32)
            return add(accumulated, scale(direction, 1.0 / groups)), (new_state, metrics)

        averaged, (new_states, local_metrics) = jax.lax.scan(micro, zeros, (states, x, y, keys))
        raw_norm = norm(averaged)
        factor = jnp.minimum(1.0, config['clip_norm'] / jnp.maximum(raw_norm, 1e-30))
        clipped = scale(averaged, factor)
        new_optimizer = optimizer.apply_gradient(
            flax.nn.Model(module, clipped), learning_rate=lr)
        metrics = jax.tree_map(jnp.mean, local_metrics)
        metrics.update(raw_gradient_norm=raw_norm, clipped_gradient_norm=norm(clipped),
                       clipped=(raw_norm > config['clip_norm']).astype(jnp.float32),
                       actual_step_norm=norm(add(new_optimizer.target.params, scale(params, -1))),
                       learning_rate=lr,
                       finite=jnp.minimum(metrics['finite'], finite(new_optimizer).astype(jnp.float32)))
        return new_optimizer, new_states, metrics
    return jax.jit(step)


def make_eval(module):
    def evaluate(params, state, images, labels, mask):
        with flax.nn.stateful(state, mutable=False):
            logits = flax.nn.Model(module, params)(images, train=False)
        return dict(loss_sum=(cross_entropy(logits, labels) * mask).sum(),
                    errors=((jnp.argmax(logits, -1) != labels) * mask).sum(), count=mask.sum())
    return jax.jit(evaluate)
