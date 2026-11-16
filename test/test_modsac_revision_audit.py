import numpy as np
import pytest

from sac_runtime.modsac_revision_audit import gelu,mathematical_actor


def layer(nout,nin):return {'weight':np.zeros((nout,nin),dtype=np.float32),'bias':np.zeros(nout,dtype=np.float32)}


def state(names):
    result={}
    for name,nout,nin in names:
        result.update({name+'.'+key:value for key,value in layer(nout,nin).items()})
    return result


def test_modsac_independent_forward_preserves_gelu_not_relu_or_extra_normalization():
    values=state([('encoder_s.0',128,13),('encoder_s.2',128,128),('decoder_a_avg.0',1,128)])
    values['encoder_s.0.bias'][0]=-1
    values['encoder_s.2.weight'][0,0]=1
    values['decoder_a_avg.0.weight'][0,0]=1
    output=mathematical_actor(values,'modsac',np.ones((2,13),dtype=np.float32))
    assert output.shape==(2,1)
    np.testing.assert_allclose(output,np.tanh(gelu(-1)),atol=1e-15,rtol=0)
    assert output[0,0]<0 # Relu would incorrectly produce0.


def test_sb3_forward_uses_both_relu_and_tanh_mean():
    values=state([('latent_pi.0',128,13),('latent_pi.2',128,128),('mu',1,128)])
    values['latent_pi.0.bias'][0]=-1
    values['latent_pi.2.weight'][0,0]=1
    values['mu.weight'][0,0]=1
    values['mu.bias'][0]=.5
    np.testing.assert_allclose(mathematical_actor(values,'sac',np.ones(13)),[np.tanh(.5)],atol=0,rtol=0)


def test_input_rounds_to_declared_float32_before_promotion():
    values=state([('latent_pi.0',128,13),('latent_pi.2',128,128),('mu',1,128)])
    values['latent_pi.0.weight'][0,0]=1
    values['latent_pi.2.weight'][0,0]=1
    values['mu.weight'][0,0]=1
    original=np.ones(13,dtype=np.float32)
    unrounded=original.astype(np.float64)+1e-10
    np.testing.assert_array_equal(mathematical_actor(values,'sac',original),mathematical_actor(values,'sac',unrounded))
    with pytest.raises(AssertionError):mathematical_actor(values,'sac',np.ones(14))
