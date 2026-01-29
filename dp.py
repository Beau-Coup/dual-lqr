"""
This file performs dynamic programming for finite-time LQR with uncertain system parameters.

It does three things:
1. Recursively computes V_t(x, mu, sigma) from T to 0.
2. Estimates the expected value through random sampling
3. Minimizes a function w.r.t. a variable through brute force (in 1d).

"""

from typing import Callable, List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import optimistix
from clu import metrics
from flax import linen as nn
from flax import struct
from flax.training import train_state


@struct.dataclass
class State:
    position: jax.Array
    mean: jax.Array
    variance: jax.Array

    def __getitem__(self, index):
        if index == 0:
            return self.position
        elif index == 1:
            return self.mean
        elif index == 2:
            return self.variance
        else:
            raise IndexError("Index out of range for State object")

    def __setitem__(self, index, value):
        if index == 0:
            self.position = value
        elif index == 1:
            self.mean = value
        elif index == 2:
            self.variance = value
        else:
            raise IndexError("Index out of range for State object")


class System:
    def __init__(self, key, A, B, S, Q, R, state_bounds, action_bounds):
        self.A = A
        self.B = B
        self.S = S
        self.Q = Q
        self.R = R
        self.a = jr.normal(key)
        self.dim = Q.shape[0]

        self.state_bounds = state_bounds
        self.action_bounds = action_bounds

    def terminal_cost(self, state: State, _) -> jax.Array:
        return state.position.T @ self.S @ state.position

    def stage_cost(self, state: State, action: jax.Array) -> jax.Array:
        return state.position.T @ self.Q @ state.position + action.T @ self.R @ action

    def _compute_ev(self, key, f, action, mean, std, n_samples) -> jax.Array:
        # Going to have to be the ev of the next state, given u? yea
        # Going to have to vamp over u
        samples = (jr.normal(key) + mean) * std

        return f(samples).mean()

    def step(
        self, key: jax.Array, state: State, action: jax.Array, n_samples=1
    ) -> State:
        """Take a step
        Parameters
        ----------
            key: jax.Array, random key for RNG
            state: State, the state containing (position, mean, variance)
            action: jax.array () the action to take

        Returns:
        -------
            new_state: State, the state containing new action, posterior mean, and posterior variance
            cost: jax.Array (), the lqr stage cost
        """

        next_pos = (
            self.a * state.position
            + action
            + jr.normal(key, (n_samples, self.dim)) * 0.5
        )

        denom = 0.25 + state.variance * state.position**2
        next_mean = state.mean + (state.variance * state.position) / denom * (
            next_pos - state.mean * state.position - action
        )
        next_var = jnp.ones(n_samples) * (
            state.variance
            - state.variance * state.variance * state.position * state.position / denom
        )

        return State(position=next_pos, mean=next_mean, variance=next_var)

    def sample_states(self, key: jax.Array, n_points):
        states = jr.uniform(
            key,
            (3, n_points, self.dim),
            minval=self.state_bounds[0],
            maxval=self.state_bounds[1],
        )

        return State(states[0], states[1], states[2])


@struct.dataclass
class Metrics(metrics.Collection):
    accuracy: metrics.Accuracy
    loss: metrics.Average.from_output("loss")  # pyright: ignore


class TrainState(train_state.TrainState):
    metrics: Metrics


def create_train_state(module, rng, learning_rate=1e-2, momentum=None):
    test_input = State(*[jnp.ones((1, 1))] * 3)
    params = module.init(rng, test_input)["params"]
    tx = optax.sgd(learning_rate, momentum)
    return TrainState.create(
        apply_fn=module.apply, params=params, tx=tx, metrics=Metrics.empty()
    )


def train_step(state: TrainState, x, y):
    """Single SGD Step"""

    def loss_fn(params):
        output = state.apply_fn({"params": params}, x).squeeze(-1)
        loss = optax.l2_loss(output, y).mean()
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


@jax.jit
def pred(state, batch):
    out = state.apply_fn({"params": state.params}, batch).squeeze(-1)
    return out


def evaluate(state: TrainState, x, y):
    """Evaluate the model"""

    def _eval_batch(current_loss, b):
        input, label = b
        output = state.apply_fn({"params": state.params}, input).squeeze(-1)
        loss = optax.l2_loss(output, label).mean()
        return current_loss + loss, None

    eval_loss, _ = jax.lax.scan(_eval_batch, jnp.array(0.0), (x, y))

    return eval_loss


class ValueFunction(nn.Module):
    """Just a little value function approximator."""

    @nn.compact
    def __call__(self, x: State):
        out = jnp.stack([x.position, x.mean, x.variance], axis=-1)
        out = nn.Dense(features=64, name="dense1")(out)
        out = nn.relu(out)
        out = nn.Dense(features=128, name="dense2")(out)
        out = nn.relu(out)
        out = nn.Dense(features=32, name="dense3")(out)
        out = nn.relu(out)
        out = nn.Dense(features=1, name="dense4")(out)
        return out


def train_value_function(
    key: jax.Array,
    system: System,
    next_value_fn: Callable[[State], jax.Array],
    states: State,
    num_epochs: int,
    n_expectation_samples: int,
) -> Tuple[Callable[[State], jax.Array], jax.Array]:
    """Create and train a value function based on the next vf."""
    optimizer = optax.adam(1e-2)

    key, subkey = jr.split(key)
    tstate = create_train_state(ValueFunction(), subkey, 0.01, 0.9)

    batch_size = 32

    # Split into train and test
    test_size = jnp.array(0.8 * states.position.shape[0]).astype(int)
    train_states = jax.tree.map(lambda x: x[:test_size], states)
    test_states = jax.tree.map(lambda x: x[test_size:], states)

    optimizer = optimistix.BFGS(1e-3, 1e-5)
    next_fn = jax.vmap(next_value_fn, in_axes=(0))

    # Compute labels of V(s)
    def ground_truth(key, state: State):
        # Find the optimal action for this state

        def _cost(action, key):
            # Draw samples of the next state
            samples = system.step(key, state, action, n_samples=n_expectation_samples)
            ev = next_fn(samples).mean(axis=0)
            return system.stage_cost(state, action) + ev

        # Just generate many actions and test them all
        n_actions = 100
        actions = jnp.expand_dims(jnp.linspace(-10, 10, n_actions), -1)
        key, subkey = jr.split(key)
        keys = jr.split(subkey, n_actions)
        cost_fn = jax.vmap(_cost)
        action_ind = jnp.argmin(cost_fn(actions, keys))

        # The typical solution is not 0 but good start
        sol = optimistix.minimise(_cost, optimizer, actions[action_ind], key)
        return sol.value  # TODO: has to be action_dim, maybe only necessary for 1d

    compute_ground_truth = jax.vmap(ground_truth, in_axes=(0, 0))

    key, subkey = jr.split(key)
    label_keys = jr.split(subkey, train_states.position.shape[0])
    train_labels = compute_ground_truth(label_keys, train_states)

    key, subkey = jr.split(key)
    label_keys = jr.split(subkey, test_states.position.shape[0])
    test_labels = compute_ground_truth(label_keys, test_states)

    test_batched, test_labels = jax.tree.map(
        lambda x: x.reshape((-1, batch_size)), (test_states, test_labels)
    )

    def _run_epoch(c, _):
        key, train_state = c
        # Shuffle
        key, subkey = jr.split(key)
        perm = jr.permutation(subkey, train_states.position.shape[0])
        states, labels = jax.tree.map(lambda x: x[perm], (train_states, train_labels))

        # batch
        states, labels = jax.tree.map(
            lambda x: jnp.reshape(x, (-1, batch_size)), (states, labels)
        )

        # Do sgd on each batch
        def _sgd_step(state, b):
            input, label = b
            state, _ = train_step(state, input, label)

            return state, None

        final_state, _ = jax.lax.scan(_sgd_step, train_state, (states, labels))

        # Evaluate on test sets
        test_loss = evaluate(final_state, test_batched, test_labels)

        return (key, final_state), test_loss

    (key, final_params), test_losses = jax.lax.scan(
        _run_epoch, (key, tstate), length=num_epochs
    )

    def _vf(input: State):
        return pred(final_params, input)

    return _vf, test_losses


def dp(
    key: jax.Array,
    system: System,
    time_horizon: int,
    n_points: int,
    num_epochs: int,
    n_expectation_samples: int,
) -> Tuple[List[Callable], jax.Array]:
    # Recursively compute value functions

    value_fns = [lambda s: system.terminal_cost(s, None)]

    for i in range(time_horizon):
        # What

        # Construct the function that takes in u and returns the cost
        # Can compute / fit Q(s, a) and then compute V(s)
        # Generate n_points of Q(s, a) and then fit the neural network.
        key, subkey = jr.split(key)
        sample_locations = system.sample_states(subkey, n_points)
        key, subkey = jr.split(key)

        value_function, losses = train_value_function(
            key=key,
            system=system,
            next_value_fn=value_fns[i],
            states=sample_locations,
            num_epochs=num_epochs,
            n_expectation_samples=n_expectation_samples,
        )

        # Q(s, a) = stage_cost + expect[value_fn(step(s, a))]
        value_fns.append(value_function)  # pyright: ignore

    return value_fns, losses  # pyright: ignore


if __name__ == "__main__":
    a = 1.0

    # Initialize random key
    key = jr.PRNGKey(0)

    # Define system parameters
    A = jnp.array([[1.0]])
    B = jnp.array([[1.0]])
    S = jnp.array([[1.0]])
    Q = jnp.array([[1.0]])
    R = jnp.array([[1.0]])
    state_bounds = (-10, 10)
    action_bounds = (-3, 3)

    # Create system instance
    system = System(key, A, B, S, Q, R, state_bounds, action_bounds)

    # Training loop parameters
    num_epochs = 100
    batch_size = 32
    time_horizon = 1
    n_expectation_samples = 32

    value_functions, losses = dp(
        key=key,
        system=system,
        time_horizon=time_horizon,
        n_points=batch_size * 32 * 5,
        num_epochs=num_epochs,
        n_expectation_samples=n_expectation_samples,
    )

    for vf in value_functions:
        # Do some plotting
        pass
