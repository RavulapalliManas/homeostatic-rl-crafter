"""Small grouped inference and gradient-denominator checks; no optimizer."""
import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from organism.models.event_memory import EventMemory
from organism.models.mantle_branch import forecast_loss
from organism.train.itc_batches import (accumulate_policy_gradients, grouped_infer,
                                        pack_groups, row_memory)


class TinyPolicy(nnx.Module):
    def __init__(self):
        self.weight = nnx.Param(jnp.float32(.3))

    def __call__(self, obs, resets, hidden, memory=None):
        signal = jnp.zeros(obs.shape[:2]) if memory is None else jnp.where(
            memory["valid"], memory["features"][memory["indices"], 0], 0.).sum(-1)
        outputs = []
        for t in range(obs.shape[1]):
            hidden = jnp.where(resets[:, t, None], 0., hidden)
            hidden = .4 * hidden + obs[:, t, :1] + signal[:, t, None]
            outputs.append(hidden[:, 0] * self.weight.value)
        value = jnp.stack(outputs, 1)
        return distrax.Categorical(logits=jnp.stack([value, -value, jnp.zeros_like(value)], -1)), value, hidden

    def loss(self, obs, resets, hidden, action, old_logp, advantage, target, memory=None,
             forecast_targets=None, forecast_mask=None, forecast_coef=.1):
        _, value, _ = self(obs, resets, hidden, memory)
        policy = jnp.square(value-target).mean() + .2 * (value*advantage).mean()
        predictive = jnp.float32(0.)
        if forecast_targets is not None:
            scales = jnp.arange(1, forecast_targets.shape[-1]+1)
            pred = jnp.broadcast_to(value[..., None, None] * scales, forecast_targets.shape)
            predictive = forecast_loss(pred, forecast_targets, forecast_mask)
        return policy + forecast_coef*predictive, dict(policy_loss=policy, predictive_loss=predictive,
                                                       advantage=advantage, target=target)


def fixture():
    batch, time = 5, 3
    obs = jnp.arange(batch*time, dtype=jnp.float32).reshape(batch, time, 1) / 10.
    resets = jnp.zeros((batch, time), bool).at[1, 1].set(True)
    action = jnp.zeros((batch, time), jnp.int32)
    data = (obs, resets, action, jnp.zeros((batch, time)), jnp.linspace(-1., 1., batch*time).reshape(batch,time),
            jnp.full((batch, time), .2))
    indices = np.broadcast_to(np.arange(batch)[:, None, None], (batch,time,2)).copy()
    indices[..., 1] = (indices[..., 1]+1) % 7
    valid = np.ones(indices.shape, bool)
    valid[1, 1:] = False
    valid[2] = False
    memory = dict(features=np.arange(1, 8, dtype=np.float32)[:, None], indices=indices, valid=valid)
    groups = tuple(dict(memory, indices=indices[a:b], valid=valid[a:b]) for a,b in ((0,2),(2,5)))
    targets = jnp.zeros((batch,time,2,4))
    mask = np.zeros(targets.shape, bool)
    mask[0], mask[1,0,0,0], mask[3,:,:,:2], mask[4,-1,-1,-1] = True, True, True, True
    return TinyPolicy(), data, jnp.zeros((batch,1)), memory, groups, targets, mask


@pytest.mark.parametrize("microbatch", [1,2,5])
@pytest.mark.parametrize("grouped", [False,True])
def test_streamed_full_sequence_loss_and_gradients_match_full_minibatch(microbatch, grouped):
    model, data, hidden, memory, groups, targets, mask = fixture()
    def full(m):
        return m.loss(data[0],data[1],hidden,*data[2:],memory=memory,
                      forecast_targets=targets,forecast_mask=jnp.asarray(mask),forecast_coef=.2)
    (expected, expected_metrics), expected_grad = nnx.value_and_grad(full, has_aux=True)(model)
    (actual, metrics), grad = accumulate_policy_gradients(model,data,hidden,memory=groups if grouped else memory,
        forecast_targets=targets,forecast_mask=mask,forecast_coef=.2,microbatch=microbatch)
    np.testing.assert_allclose(actual,expected,rtol=2e-6)
    for x,y in zip(jax.tree.leaves(grad),jax.tree.leaves(expected_grad)):
        np.testing.assert_allclose(x,y,rtol=2e-6)
    for key in expected_metrics:
        np.testing.assert_allclose(metrics[key],expected_metrics[key],rtol=2e-6)
    assert float(model.weight.value) == float(jnp.float32(.3))


def test_naive_row_weighted_masked_losses_fail_known_case():
    model,data,h,memory,_,targets,mask=fixture()
    expected=nnx.grad(lambda m:m.loss(data[0],data[1],h,*data[2:],memory=memory,
        forecast_targets=targets,forecast_mask=jnp.asarray(mask),forecast_coef=.2)[0])(model)
    naive=jnp.float32(0.)
    for row in range(5):
        part=tuple(x[row:row+1] for x in data)
        g=nnx.grad(lambda m:m.loss(part[0],part[1],h[row:row+1],*part[2:],memory=row_memory(memory,row),
            forecast_targets=targets[row:row+1],forecast_mask=jnp.asarray(mask[row:row+1]),forecast_coef=.2)[0])(model)
        naive=naive+g.weight.value/5
    assert not np.allclose(naive,expected.weight.value,rtol=1e-3)


def test_zero_valid_labels_and_no_memory_match_unaugmented_policy():
    model,data,h,_,_,targets,mask=fixture()
    mask[:]=False
    full=nnx.value_and_grad(lambda m:m.loss(data[0],data[1],h,*data[2:]),has_aux=True)(model)
    chunked=accumulate_policy_gradients(model,data,h,forecast_targets=targets,forecast_mask=mask,microbatch=2)
    np.testing.assert_allclose(chunked[0][0],full[0][0],rtol=2e-6)
    np.testing.assert_allclose(chunked[1].weight.value,full[1].weight.value,rtol=2e-6)
    assert float(chunked[0][1]["predictive_loss"]) == 0.


def test_strict_b0_loss_signature_receives_no_new_keywords():
    class B0(TinyPolicy):
        def loss(self,obs,resets,hidden,action,old_logp,advantage,target):
            return super().loss(obs,resets,hidden,action,old_logp,advantage,target)
    _,data,h,_,_,_,_=fixture()
    model=B0()
    expected=nnx.value_and_grad(lambda m:m.loss(data[0],data[1],h,*data[2:]),has_aux=True)(model)
    actual=accumulate_policy_gradients(model,data,h,microbatch=2)
    np.testing.assert_allclose(actual[0][0],expected[0][0],rtol=2e-6)
    np.testing.assert_allclose(actual[1].weight.value,expected[1].weight.value,rtol=2e-6)


def test_grouped_infer_preserves_order_resets_and_one_shared_parameter():
    model,data,h,memory,groups,_,_=fixture()
    direct=model(data[0],data[1],h,memory)
    compiled=nnx.jit(grouped_infer)
    grouped=compiled(model,data[0],data[1],h,jax.tree.map(jnp.asarray,groups))
    for expected,actual in ((direct[0].logits,grouped[0].logits),*zip(direct[1:],grouped[1:])):
        np.testing.assert_allclose(expected,actual,atol=1e-6)
    for bank in (None,memory):
        a=grouped_infer(model,data[0],data[1],h,bank)
        b=model(data[0],data[1],h,**({} if bank is None else dict(memory=bank)))
        np.testing.assert_allclose(a[0].logits,b[0].logits,atol=1e-6)
    assert sum(x.size for x in jax.tree.leaves(nnx.state(model,nnx.Param))) == 1


def test_row_compaction_uses_only_valid_ids_and_keeps_time():
    _,_,_,memory,groups,_,_=fixture()
    original=memory["features"].copy()
    compact=row_memory(groups,4,table_rows=4)
    assert compact["features"].shape == (4,1) and compact["indices"].shape == (1,3,2)
    before=memory["features"][memory["indices"][4],0]
    after=compact["features"][compact["indices"][0],0]
    np.testing.assert_array_equal(before,after)
    empty=row_memory(groups,2)
    assert empty["features"].shape == (1,1) and not empty["valid"].any()
    np.testing.assert_array_equal(empty["indices"],0)
    np.testing.assert_array_equal(original,memory["features"])
    with pytest.raises(MemoryError):
        row_memory(memory,0,table_rows=1)
    with pytest.raises(IndexError):
        row_memory(groups,5)


def test_pack_groups_splits_full_union_and_rejects_future_records():
    records={}
    for row in range(20):
        mem=EventMemory(str(row),capacity=4,recent_capacity=2)
        frames=np.full((2,63,63,3),row+1,np.uint8)
        mem.record_clip(str(row),0,frames,np.array([0]),np.array([1.]),np.zeros(1,bool),np.zeros(1,bool))
        snap=mem.snapshot(1)
        records[str(row)]=mem.read(snap)
    class Journal:
        def view(self,episode,step):
            return records[episode]
    episodes=np.arange(20).astype(str)[:,None]
    groups=pack_groups(Journal(),episodes,np.ones((20,1),int),capacity=4,group_size=16,table_rows=4)
    assert len(groups)==5 and all(g["features"].shape[0]==4 for g in groups)
    actual=[]
    for g in groups:
        for row in range(g["indices"].shape[0]):
            actual.append(g["features"][g["indices"][row,0,0],4*9*9*3])
    np.testing.assert_allclose(actual,np.arange(1,21)/255.,atol=1e-7)
    with pytest.raises(ValueError,match="future"):
        pack_groups(Journal(),episodes[:1],np.zeros((1,1),int))


def test_collector_requires_opt_in_and_uses_group_builder_on_all_read_paths():
    from organism.envs.itc import ITCEnv
    from organism.models.event_replay import EventReplayJournal
    from organism.train.itc_mantle import collect_real,init_collector
    from test_itc_mantle_train import FakeAgent,FakeEnv
    model,env=FakeAgent(),ITCEnv(FakeEnv())
    with pytest.raises(ValueError,match="max_envs"):
        init_collector(model,env,2,num_envs=3,capacity=4)
    state=init_collector(model,env,2,num_envs=3,max_envs=3,capacity=4)
    journal=EventReplayJournal()
    reads=[]
    def builder(journal,state):
        reads.append(state["life_steps"].copy())
        return pack_groups(journal,[[m.episode_id] for m in state["memories"]],
                           state["life_steps"][:,None],capacity=4,group_size=2,table_rows=8)
    rows=collect_real(model,env,2,journal,state,steps=3,policy=grouped_infer,memory_builder=builder)
    assert rows["obs"].shape[:2]==(3,3) and len(reads)==5
    assert any(np.array_equal(r,[2,2,2]) for r in reads)


def test_collector_reuses_step_function_and_rebuilds_on_identity_change():
    from organism.envs.itc import ITCEnv
    from organism.models.event_replay import EventReplayJournal
    from organism.train.itc_mantle import collect_real,init_collector
    from test_itc_mantle_train import FakeAgent,FakeEnv
    model,env=FakeAgent(),ITCEnv(FakeEnv())
    params=np.int32(20)
    state=init_collector(model,env,params,capacity=4)
    journal=EventReplayJournal()
    def advance(environment,parameters):
        rows=collect_real(model,environment,parameters,journal,state,steps=1,memory_enabled=False)
        assert "_step_env_cache" not in rows and not any(callable(x) for x in rows.values())
        return state["_step_env_cache"][2]
    first=advance(env,params)
    assert advance(env,params) is first
    equivalent_params=np.int32(20)
    assert equivalent_params is not params
    changed_params=advance(env,equivalent_params)
    assert changed_params is not first
    equivalent_env=ITCEnv(FakeEnv())
    changed_env=advance(equivalent_env,equivalent_params)
    assert changed_env is not changed_params
    assert advance(equivalent_env,equivalent_params) is changed_env
    reference_state=init_collector(model,env,params,capacity=4)
    reference=collect_real(model,env,params,EventReplayJournal(),reference_state,steps=5,memory_enabled=False)
    np.testing.assert_array_equal(state["obs"],reference_state["obs"])
    np.testing.assert_allclose(state["h"],reference_state["h"],atol=1e-6)
    assert int(state["life_steps"][0]) == int(reference["steps"][0,-1])+1
