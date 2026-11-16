"""Inference-only promotion, native mathematical path, and real CUDA parity."""
import os
from pathlib import Path

import numpy as np
import pytest

from sac_runtime import modsac_inference_v2 as infer


def test_input_is_established_as_float32_before_promotion():
    values = np.full(13, .12345678901234567, dtype=np.float64)
    established, single = infer._observation32(values)
    assert single and established.dtype == np.float32
    assert np.array_equal(established[0], values.astype(np.float32))


@pytest.mark.parametrize('values', [np.zeros(12), np.full(13, np.nan), np.zeros((0, 13)), np.zeros((2, 12))])
def test_bad_observation_rejected(values):
    with pytest.raises(ValueError): infer._observation32(values)


@pytest.fixture
def native():
    torch = pytest.importorskip('torch')
    gym = pytest.importorskip('gymnasium')
    from stable_baselines3 import SAC
    from sac_runtime import modsac_model
    class Env(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-10., 10., shape=(13,), dtype=np.float32)
            self.action_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)
            self.symbol, self.capital, self.protective_stop = 'ETHFDUSD', 200., False
            self.start, self.end, self.costs = '2024-02-21', '2025-04-23', dict(fee=.001,slippage=.0002)
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(13,dtype=np.float32), {}
        def step(self, action):
            return np.zeros(13,dtype=np.float32), 0., False, False, {}
    vendor = Path(os.environ.get('MODSAC_VENDOR',Path(__file__).resolve().parents[1]/
        'results/backtests/eth_fdusd_modsac_sac_30seeds_20261101/vendor/ElegantRL'))
    def create(algorithm,device='cpu'):
        if algorithm == 'sac':
            return SAC('MlpPolicy',Env(),seed=31,device=device,policy_kwargs={'net_arch':[128,128]})
        return modsac_model.create_model(Env(),31,vendor=vendor,device=device)
    return torch,create


@pytest.mark.parametrize('algorithm',['sac','modsac'])
def test_exact_source_roundtrip_and_no_original_mutation(native,algorithm):
    torch,create = native
    source = create(algorithm)
    actor = infer.source_actor(source,algorithm)
    before = infer.tensor_digest(actor)
    policy = infer.create_inference(source,algorithm)
    observations = np.random.default_rng(4).normal(0,.1,(7,13)).astype(np.float32)
    actions = policy.predict(observations)[0]
    assert actions.shape == (7,1) and actions.dtype == np.float32
    assert policy.predict(observations[0])[0].shape == (1,)
    assert policy.raw_actions(observations).dtype == np.float64
    assert infer.tensor_digest(actor) == before and policy.source_unchanged()
    assert all(p.dtype==torch.float32 for p in actor.parameters())
    assert all(p.dtype==torch.float64 and not p.requires_grad for p in policy.inference_actor.parameters())
    assert policy.certificate['promoted_roundtrip_exact']
    for key,value in actor.state_dict().items():
        assert torch.equal(value,policy.inference_actor.state_dict()[key].to(value.dtype))
    assert np.array_equal(policy.predict(observations.astype(np.float64))[0],actions)
    assert policy._raw_model is source
    if algorithm=='sac': assert policy.policy is source.policy and policy.actor is source.actor
    else: assert policy.agent is source.agent
    with pytest.raises(ValueError): policy.predict(observations,deterministic=False)


def test_unsupported_sde_or_source_dtype_is_not_silently_adapted(native):
    torch,create = native
    source = create('sac')
    source.actor.use_sde = True
    with pytest.raises(ValueError):infer.create_inference(source,'sac')
    source.actor.use_sde = False
    source.actor.double()
    with pytest.raises(ValueError):infer.create_inference(source,'sac')


@pytest.mark.parametrize('algorithm',['sac','modsac'])
def test_actual_cuda_native_daily_and_fp64_copies_match(native,algorithm):
    torch,create = native
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    source = create(algorithm,'cuda:0')
    values=np.random.default_rng(21).normal(0,.15,(65,13)).astype(np.float32)
    receipt, arrays = infer.validate_parity(source,algorithm,values)
    assert receipt['passed'] and receipt['original_gpu32_daily_to_cpu64_output_max_error']<=2e-6
    assert receipt['cpu64_gpu64_raw_max_error']<=infer.FLOAT64_TOLERANCE
    assert receipt['source_actor_sha256_before']==receipt['source_actor_sha256_after']
    assert arrays['observations_float32'].dtype==np.float32
    assert arrays['cpu64_daily_actions_raw'].dtype==np.float64
    with pytest.raises(ValueError):
        infer.validate_parity(infer.create_inference(source,algorithm),algorithm,values)
