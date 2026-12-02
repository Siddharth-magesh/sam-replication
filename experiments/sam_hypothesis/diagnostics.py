import time

import flax
import jax
import jax.numpy as jnp
import numpy as np

from .gradients import add, scale, dot, norm, unit, criterion, local_gradients, cross_entropy
from .runtime import synchronize


def cosine(a, b):
    denominator = float(norm(a) * norm(b))
    return float(dot(a, b)) / denominator if denominator > 0 else None


def compare(core, params, state, images, labels, key, rho, tau):
    adv, correction, g, _, metrics = synchronize(core(params, state, images, labels, key, np.float32(rho)))
    u = unit(g)
    projected = add(adv, scale(u, -dot(u, adv)))
    delta = metrics['probe_criterion'] - metrics['base_criterion']
    prediction = rho * norm(g)
    return adv, correction, dict(
        gradient_cosine=cosine(adv, add(adv, correction)), base_gradient_norm=float(norm(g)),
        adv_gradient_norm=float(norm(adv)), correction_norm=float(norm(correction)),
        correction_ratio=float(norm(correction)) / max(float(norm(adv)), tau),
        perpendicular_ratio=float(norm(projected)) / max(float(norm(adv)), tau),
        criterion_increase=float(delta), first_order_prediction=float(prediction),
        data_loss_increase=float(metrics['probe_data_loss'] - metrics['base_data_loss']),
        taylor_residual=float(jnp.abs(delta - prediction)) / max(float(prediction), tau),
        zero_gradient=bool(float(norm(g)) == 0))


def diagnostic_suite(module, optimizer, states, images, labels, config, seed, epoch, train_rho):
    started = time.perf_counter()
    params = optimizer.target.params
    tau = config['diagnostic_tau']
    size = config['local_batch_size']
    groups = config['batch_size'] // size
    key = jax.random.PRNGKey(config['split_seed'])
    core = jax.jit(lambda p, s, x, y, k, r: local_gradients(
        criterion(module, s, x, y, k, config['weight_decay']), p, r, True))
    rows = []
    aggregate_adv, aggregate_cr = None, None
    radii = sorted(set(config['diagnostic_radii'] + [train_rho]))
    for rho in radii:
        for group in range(groups):
            bx, by = images[group * size:(group + 1) * size], labels[group * size:(group + 1) * size]
            state = jax.tree_map(lambda x: x[group], states)
            adv, correction, row = compare(core, params, state, bx, by,
                jax.random.fold_in(key, group), rho, tau)
            row.update(epoch=epoch, rho=rho, group=group, seed=seed, mode='train_fixed_realization')
            rows.append(row)
            if rho == train_rho:
                a, c = scale(adv, 1.0 / groups), scale(add(adv, correction), 1.0 / groups)
                aggregate_adv = a if aggregate_adv is None else add(aggregate_adv, a)
                aggregate_cr = c if aggregate_cr is None else add(aggregate_cr, c)
    def clipped(tree):
        return scale(tree, jnp.minimum(1.0, config['clip_norm'] / jnp.maximum(norm(tree), 1e-30)))
    a, c = clipped(aggregate_adv), clipped(aggregate_cr)
    oa = optimizer.apply_gradient(flax.nn.Model(module, a), learning_rate=1.0)
    oc = optimizer.apply_gradient(flax.nn.Model(module, c), learning_rate=1.0)
    da, dc = add(params, scale(oa.target.params, -1)), add(params, scale(oc.target.params, -1))
    aggregate = dict(epoch=epoch, rho=train_rho,
        raw_cosine=cosine(aggregate_adv, aggregate_cr), clipped_cosine=cosine(a, c),
        common_buffer_optimizer_cosine=cosine(da, dc), sam_optimizer_direction_norm=float(norm(da)),
        cr_optimizer_direction_norm=float(norm(dc)))
    first_state = jax.tree_map(lambda x: x[0], states)
    first_key = jax.random.fold_in(key, 0)
    first_loss = criterion(module, first_state, images[:size], labels[:size], first_key, config['weight_decay'])

    def composed(p, stop):
        gradient = jax.grad(lambda w: first_loss(w)[0])(p)
        perturbation = scale(unit(gradient), train_rho)
        if stop:
            perturbation = jax.tree_map(jax.lax.stop_gradient, perturbation)
        return first_loss(add(p, perturbation))[0]

    direct = synchronize(jax.jit(jax.grad(lambda p: composed(p, False)))(params))
    stopped = synchronize(jax.jit(jax.grad(lambda p: composed(p, True)))(params))
    adv, correction, _, _, _ = synchronize(core(params, first_state, images[:size], labels[:size],
                                               first_key, np.float32(train_rho)))
    aggregate['chain_rule_agreement_relative_l2'] = float(norm(add(direct, scale(add(adv, correction), -1)))) / max(float(norm(direct)), tau)
    aggregate['stop_gradient_agreement_relative_l2'] = float(norm(add(stopped, scale(adv, -1)))) / max(float(norm(adv)), tau)
    for name in ('chain_rule_agreement_relative_l2', 'stop_gradient_agreement_relative_l2'):
        if not np.isfinite(aggregate[name]) or aggregate[name] > config['derivative_tolerance']:
            raise FloatingPointError('%s=%g exceeds derivative tolerance %g' %
                                     (name, aggregate[name], config['derivative_tolerance']))
    state = jax.tree_map(lambda x: jnp.mean(x, axis=0), states)

    def eval_loss(p):
        # Rematerialize local evaluation batches to bound second-order activation memory.
        def chunk(x, y):
            with flax.nn.stateful(state, mutable=False):
                logits = flax.nn.Model(module, p)(x, train=False)
            return cross_entropy(logits, y).mean()
        return sum(jax.checkpoint(chunk)(images[i:i + size], labels[i:i + size])
                   for i in range(0, len(images), size)) / (len(images) // size)

    value_grad = jax.jit(jax.value_and_grad(eval_loss))
    base, base_grad = synchronize(value_grad(params))
    radius = config['sharpness_radius']
    best = float(base)
    best_norm = 0.0
    step_size = radius / max(1, config['sharpness_steps']) * 2
    for restart in range(config['sharpness_restarts']):
        if restart == 0:
            delta = jax.tree_map(jnp.zeros_like, params)
        else:
            leaves, structure = jax.tree_flatten(params)
            keys = jax.random.split(jax.random.fold_in(key, restart), len(leaves))
            random = jax.tree_unflatten(structure, [jax.random.normal(k, x.shape) for k, x in zip(keys, leaves)])
            delta = scale(unit(random), radius * (1 - 1e-6))
        for iteration in range(config['sharpness_steps'] + 1):
            value, gradient = synchronize(value_grad(add(params, delta)))
            if not np.isfinite(float(value)):
                raise FloatingPointError('Non-finite sharpness diagnostic.')
            if float(value) > best:
                best, best_norm = float(value), float(norm(delta))
            if iteration != config['sharpness_steps']:
                delta = add(delta, scale(unit(gradient), step_size))
                delta = scale(delta, jnp.minimum(1.0, radius * (1 - 1e-6) / jnp.maximum(norm(delta), 1e-30)))
    geometry = dict(epoch=epoch, mode='eval_frozen_mean_batchnorm', subset_size=len(images),
                    data_loss=float(base), sharpness_lower_bound=max(0, best - float(base)),
                    sharpness_radius=radius, best_perturbation_norm=best_norm,
                    ascent_steps=config['sharpness_steps'], restarts=config['sharpness_restarts'])
    steps = config['lanczos_steps']
    if steps:
        hvp = jax.jit(lambda v: jax.jvp(jax.grad(eval_loss), (params,), (v,))[1])
        leaves, structure = jax.tree_flatten(params)
        keys = jax.random.split(jax.random.fold_in(key, 999), len(leaves))
        q = unit(jax.tree_unflatten(structure, [jax.random.normal(k, x.shape) for k, x in zip(keys, leaves)]))
        basis, alphas, betas = [], [], []
        previous = jax.tree_map(jnp.zeros_like, params)
        beta = 0.0
        for i in range(steps):
            basis.append(q)
            v = add(synchronize(hvp(q)), scale(previous, -beta))
            alpha = float(dot(q, v))
            v = add(v, scale(q, -alpha))
            for direction in basis:
                v = add(v, scale(direction, -dot(direction, v)))
            beta_next = float(norm(v))
            if not np.isfinite(alpha + beta_next):
                raise FloatingPointError('Non-finite Lanczos diagnostic.')
            alphas.append(alpha)
            if beta_next <= tau or i == steps - 1:
                break
            betas.append(beta_next)
            previous, q, beta = q, scale(v, 1.0 / beta_next), beta_next
        tridiagonal = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        eigenvalues = np.linalg.eigvalsh(tridiagonal)
        geometry.update(lanczos_iterations=len(alphas), hessian_ritz_values=eigenvalues.tolist(),
                        largest_algebraic=float(eigenvalues[-1]), smallest_algebraic=float(eigenvalues[0]),
                        largest_absolute=float(np.max(np.abs(eigenvalues))),
                        final_lanczos_residual=beta_next)
    return dict(local=rows, aggregate=aggregate, geometry=geometry,
                elapsed_seconds=time.perf_counter() - started)
