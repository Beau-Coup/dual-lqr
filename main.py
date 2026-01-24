from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt


def step(
    key: jax.Array, state: jax.Array, action: jax.Array, true_a: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    """Take a step
    Parameters
    ----------
        key: jax.Array, random key for RNG
        state: jax.Array (3, ) the state containing (position, mean, variance)
        action: jax.array () the action to take
        true_a: jax.Array (), the true system parameter

    Returns:
    -------
        new_state: jax.Array (3, ) the state containing new action, posterior mean, variance
        cost: jax.Array (), the lqr stage cost
    """

    new_state = jnp.empty_like(state)
    next_pos = jnp.clip(true_a * state[0] + action + jr.normal(key) * 0.5, -10, 10)
    new_state = new_state.at[0].set(next_pos)

    denom = 0.25 + state[2] * state[0] ** 2
    new_state = new_state.at[1].set(
        state[1]
        + (state[2] * state[0]) / denom * (new_state[0] - state[1] * state[0] - action)
    )
    new_state = new_state.at[2].set(
        state[2] - state[2] * state[2] * state[0] * state[0] / denom
    )

    return new_state, state[0] ** 2 + action**2


def to_nearest_index(x):
    ind = (x + jnp.array([10, 4, 0])) * jnp.array([50, 100 / 8, 50])
    ind = jnp.round(ind, decimals=0)
    return ind.astype(int)


def interp(table, x):
    # Find the closest x in coordinates...
    # Find the index of the coordinate...
    # Have to return full array
    ind = to_nearest_index(x)

    return table[tuple(ind)]


@partial(jax.jit, static_argnames=("step_fn", "true_a", "n_iterations", "n_states"))
def value_iteration(
    key: jax.Array, states, actions, step_fn, true_a, n_iterations, n_states
):
    """Perform value iteration
    Parameters:
        states: (n_states, state_dim) jax array of all potential states
        actions: (n_action, action_dim) jax array of all actions

    """
    # costs are always positive, so this is fine
    q_table = jnp.zeros(states.shape[:-1] + actions.shape)

    # im thinking in numpy.
    # Really, I only need to update a single state at a time and then vmap over that function...
    def _state_action_update(key, q_table, state, action):
        next_state, cost = step_fn(key, state, action, true_a)
        # Get the index of the next state
        return cost + 0.99 * jnp.min(interp(q_table, next_state))

    # Update all the actions for a single state
    _action_update = jax.vmap(_state_action_update, in_axes=(0, None, None, 0))
    _var_update = jax.vmap(_action_update, in_axes=(0, None, 0, None))
    _m_update = jax.vmap(_var_update, in_axes=(0, None, 0, None))
    q_update = jax.vmap(_m_update, in_axes=(0, None, 0, None))

    def _step(carry, _):
        # perform a step of VI
        key, q = carry
        key, step_key = jr.split(key)
        step_keys = jr.split(step_key, n_states * actions.shape[0]).reshape(
            q_table.shape
        )

        q_new = q_update(step_keys, q, states, actions)
        delta = jnp.max(jnp.abs(q - q_new))

        return (key, q_new), delta

    (_, final_q), deltas = jax.lax.scan(_step, (key, q_table), length=n_iterations)

    jax.debug.print("debug::Final value delta {}:", deltas[-1])
    return final_q


if __name__ == "__main__":
    a = 1.0

    # Want to sample from a, and the compare to estimate of a
    # from sampling from two different locations.

    # DO RL???
    # value iteration should work in 1d

    # full state vector is x, mean, variance > 0
    nx = 100
    nm = 100
    ns = 100
    x_states = jnp.linspace(-10, 10, nx)
    m_states = jnp.linspace(-4, 4, nm)
    s_states = jnp.linspace(0, 1, ns)

    states = jnp.stack(
        jnp.meshgrid(x_states, m_states, s_states, indexing="ij"), axis=-1
    )
    print(states.shape)

    na = 20
    actions = jnp.linspace(-4, 4, na)

    n_states = nx * nm * ns
    n_iter = 100
    q_table = value_iteration(jr.key(0), states, actions, step, a, n_iter, n_states)

    # Then contour plot the value function and the q function at a particular state
    idx = to_nearest_index(jnp.array([0.5]))

    # Plot the value function at a variance of 1
    print(q_table.shape)
    plt.contourf(q_table[:, :, idx[2]].min(axis=-1))
    plt.show()
