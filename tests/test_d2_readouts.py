import unittest
import torch
from b1_uniattn.model import UniAttnModel
from b1_uniattn.config import model_config
from test_encoder_sharing import settings, sample

class D2ReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_config_isolation(self):
        for seed in (42,43):
            for remote in (False,True):
                for name in ('pool_mh4','mproj_off'):
                    cfg=settings('d2',seed,remote)
                    if name=='pool_mh4':
                        cfg['uni_attn']['m_pool_heads']=4
                    else:
                        cfg['pose_model']['m_proj_mode']=name.split('_')[1]
                    t=cfg['training']
                    t['output_dir']=t['output_dir'].replace('encshare_v1_d2_',f'd2_{name}_v1_')
                    self.assertEqual(cfg,settings('d2_'+name,seed,remote))
        for section,key,value in [('uni_attn','m_pool_heads',True),('uni_attn','m_pool_heads',3),
                                  ('pose_model','m_proj_mode','zero')]:
            cfg=settings('d2')
            cfg[section][key]=value
            with self.assertRaises(ValueError):
                model_config(cfg)

    @torch.no_grad()
    def test_paired_start(self):
        batch=sample()
        eps=torch.randn_like(batch['q_pre'])
        for seed in (42,43):
            torch.manual_seed(seed)
            ref=UniAttnModel(settings('d2',seed)).eval()
            rng=torch.get_rng_state()
            output=ref.predict_pose(batch,4,eps)
            torch.manual_seed(33)
            terms=ref(batch)
            for name in ('pool_mh4','mproj_off'):
                torch.manual_seed(seed)
                net=UniAttnModel(settings('d2_'+name,seed)).eval()
                self.assertTrue(torch.equal(torch.get_rng_state(),rng))
                state=net.state_dict()
                for key,v in ref.state_dict().items():
                    self.assertTrue(torch.equal(state[key],v.expand_as(state[key])),key)
                count=sum(p.numel() for p in net.parameters() if p.requires_grad)
                self.assertEqual(count,6155275+{'pool_mh4':387,'mproj_off':-16512}.get(name,0))
                torch.testing.assert_close(output,net.predict_pose(batch,4,eps),rtol=1e-5,atol=2e-5)
                torch.manual_seed(33)
                torch.testing.assert_close(terms,net(batch),rtol=1e-5,atol=2e-5)

    def test_pooling_gradients_and_permutation(self):
        cond=UniAttnModel(settings('d2_pool_mh4')).condition
        x=torch.randn(2,5,32,128,requires_grad=True)
        v=cond.attention_pool(x)
        self.assertEqual(v.shape,(2,5,128))
        v.square().sum().backward()
        grads=cond.m_attn_score.weight.grad
        self.assertTrue((grads.norm(dim=1)>0).all())
        self.assertTrue((torch.pdist(grads)>0).all())
        with torch.no_grad():
            cond.m_attn_score.weight.add_(.01*grads)
            alpha=cond.m_attn_score(x).softmax(2)
            torch.testing.assert_close(alpha.sum(2),torch.ones(2,5,4))
            v=cond.attention_pool(x)
            expected=torch.cat([(chunk * alpha[...,i:i+1]).sum(2)
                                for i,chunk in enumerate(x.chunk(4,-1))],-1)
            torch.testing.assert_close(v,expected)
            torch.testing.assert_close(v,cond.attention_pool(x[:,:,torch.randperm(32)]))

    def test_nonzero_mproj_forward_and_backward(self):
        x,q=torch.randn(2,2,5,9)
        time=torch.randn(2,5,128)
        m=torch.randn(2,5,128,requires_grad=True)
        for mode in ('off','mean','detach','full'):
            cfg=settings('d2')
            cfg['pose_model']['m_proj_mode']=mode
            flow=UniAttnModel(cfg).pose_flow
            with torch.no_grad():
                torch.nn.init.eye_(flow.m_proj.weight)
                flow.m_proj.bias.fill_(0.31)
            m.grad=None
            y=flow.encode_pose(x,time,m,q)
            base=flow.pose_time_mlp(torch.cat((flow.pose_in(x),time),-1))+flow.vertebra_embedding+flow.pre_pose_proj(q)
            expected=base if mode=='off' else base+.31+(m.mean(1,True) if mode=='mean' else m)
            torch.testing.assert_close(y,expected)
            y.square().sum().backward()
            self.assertEqual(m.grad is None,mode in ('off','detach'))
            self.assertEqual(flow.m_proj.weight.grad is None,mode=='off')
            # Prefix still backpropagates even when the direct route is blocked.
            m.grad=None
            flow(x,torch.rand(2),m,torch.randn(2,128),q).square().mean().backward()
            self.assertGreater(m.grad.norm().item(),0)
