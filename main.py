from typing import Tuple

import jax
import jax.numpy as jnp
import jax.random as jr


def position(state, action):
    pass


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

    # TODO: Clipping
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


def value_iteration(key: jax.Array, states, actions, step_fn, true_a, n_iterations):
    """Perform value iteration
    Parameters:
        states: (n_states, state_dim) jax array of all potential states
        actions: (n_action, action_dim) jax array of all actions

    """
    q_table = jnp.zeros(states.shape + actions.shape) - jnp.inf

    stepper = jax.vmap(step_fn)

    def _step(carry, _):
        # perform a step of VI
        key, q = carry
        key, step_key = jr.split(key)
        step_keys = jr.split(step_key, states.shape[0])

        v = jnp.min(q, axis=-1)

        # The point is to take the best action in each state and apply it to that state
        next_state, cost = stepper(step_keys, states, actions, true_a)

        def _interp(state):
            return jnp.interp

        new_q = cost + 0.99 * v[next_state]

        new_value = jnp.min(new_q, axis=-1)

        delta = jnp.max(jnp.abs(v - new_value))

        return (key, new_q), delta

    (_, final_q), deltas = jax.lax.scan(_step, (key, q_table), length=n_iterations)

    print(f"Final value delta: {deltas[-1]}")
    return final_q


if __name__ == "__main__":
    a = 1.0

    # Want to sample from a, and the compare to estimate of a
    # from sampling from two different locations.

    # DO RL???
    # value iteration should work in 1d

    # full state vector is x, mean, variance > 0
    x_states = jnp.linspace(-10, 10, 1000)
    m_states = jnp.linspace(-2, 2, 100)
    s_states = jnp.linspace(0, 2, 100)

    states = jnp.stack(jnp.meshgrid(*(x_states, m_states, s_states)), axis=-1)

    actions = jnp.linspace(-4, 4, 400)

    # Then contour plot the value function and the q function at a particular state
