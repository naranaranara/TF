"""R15 detached prefixes + terminal gradient, with joint K1 refinement."""
import hashlib
import json

import numpy as np
import torch
from pgr.models.refiner import BaseRefinerPredictor
from pgr.training.runtime_utils import gradient_summary
from pgr.data import pnas
from pgr.models.gnn import create_model
from pgr.training.pushforward import pushforward_loss, pushforward_terms, update

Q_VALUES = (0,1,3,7,15)
ARCHITECTURE = dict(latent_dim=64, mp_steps=2, node_dim=12, graph_dim=9, output_dim=3,
                    iterations=1, enabled=True, shared_weights=True, zero_output_init=True)
SCHEMA = 'pnas-r15-joint-k1-v1'


def build_joint(source, stats, radius, device, architecture=None):
    base = create_model('proposed_gnn', source['params'], stats, radius, device)
    base.load_state_dict(source['model'], strict=True)
    model = BaseRefinerPredictor(base, architecture or ARCHITECTURE, mode='joint').to(device)
    model.collect_diagnostics = False
    return model


def sample_windows(sequences, rng, q0_probability=.4):
    windows=[]
    for parent, graphs, radius in sequences:
        for start in range(len(graphs)):
            feasible=[q for q in Q_VALUES[1:] if start+q < len(graphs)]
            q=0 if rng.random() < q0_probability or not feasible else rng.choice(feasible)
            windows.append((parent,graphs,start,q,radius))
    rng.shuffle(windows)
    return windows


def train_epoch(model, optimizer, sequences, stats, rng, progress=None, plane=None, *, plane_references=None):
    """One R15 epoch. ``plane`` (dict with weight, sigma_m, band_m, huber_delta) adds the
    near-Si-plane gap term; without it the update is exactly the original R15+K1 loss."""
    model.train()
    losses, pending_losses, base_terms, plane_terms = [], [], [], []
    counts = {q: 0 for q in Q_VALUES}
    windows = sample_windows(sequences, rng)
    order_hash = hashlib.sha256(json.dumps([(parent, start, q) for parent, _, start, q, _ in windows]).encode()).hexdigest()
    for step, (_, graphs, start, q, radius) in enumerate(windows, 1):
        optimizer.zero_grad(set_to_none=True)
        if plane is None:
            loss = 3. * pushforward_loss(pnas, model, graphs, start, q, radius, stats, .5, 1.)
        else:
            base, term = pushforward_terms(pnas, model, graphs, start, q, radius, stats, .5, 1., plane,
                                           plane_references=plane_references)
            loss = 3. * (base + float(plane['weight']) * term)
            base_terms.append(base.detach())
            plane_terms.append(term.detach())
        update(model, optimizer, loss, 2.)
        pending_losses.append(loss.detach())
        counts[q] += 1
        if step == len(windows) or (progress and step % 100 == 0):
            losses.extend(torch.stack(pending_losses).cpu().tolist())
            pending_losses.clear()
            if progress:
                progress(update=step, updates_per_epoch=len(windows), running_loss=float(np.mean(losses)),
                         q_counts=counts.copy())
    result = dict(loss=float(np.mean(losses)), optimizer_updates=len(losses), q_counts=counts,
                  window_order_sha256=order_hash)
    if base_terms:
        result.update(base_objective=float(np.mean(torch.stack(base_terms).cpu().tolist())),
                      plane_term=float(np.mean(torch.stack(plane_terms).cpu().tolist())))
    return result


def preflight(model, source, sequences, stats, device):
    _,graphs,radius=sequences[0]; graph=graphs[0]
    for k,v in model.base.state_dict().items():
        if not torch.equal(v.cpu(),source['model'][k]): raise AssertionError('Wrong PGR initialization')
    with torch.no_grad():
        base=pnas.advance_state(model.base,graph,graph.x,stats,radius)
        initial=pnas.advance_state(model,graph,graph.x,stats,radius)
        if not torch.allclose(base[:,:3],initial[:,:3],atol=1e-10,rtol=1e-5):
            raise AssertionError('Initial refiner is not identity')
    before_base={k:v.detach().clone() for k,v in model.base.state_dict().items()}
    before_ref={k:v.detach().clone() for k,v in model.refiner.state_dict().items()}
    flags=[]
    class ObservedAdapter:
        @staticmethod
        def advance_state(*args):
            flags.append(torch.is_grad_enabled()); return pnas.advance_state(*args)
    optimizer=torch.optim.Adam([dict(params=model.base.parameters(),lr=1e-5),
        dict(params=model.refiner.parameters(),lr=1e-5)],eps=1e-8,weight_decay=0.)
    optimizer.zero_grad(set_to_none=True)
    loss=3.*pushforward_loss(ObservedAdapter,model,graphs,0,15,radius,stats,.5,1.)
    if not torch.isfinite(loss): raise FloatingPointError('Preflight loss')
    loss.backward()
    grad_base=gradient_summary(model.base); grad_refiner=gradient_summary(model.refiner)
    for g in (grad_base,grad_refiner):
        if not g['finite'] or g['norm'] <= 0: raise AssertionError('Missing finite joint gradients')
    torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True); optimizer.step()
    if flags != [False]*15+[True]: raise AssertionError('Wrong R15 physical gradient tail')
    if not any(not torch.equal(v,before_base[k]) for k,v in model.base.state_dict().items()):
        raise AssertionError('Base did not update')
    if not any(not torch.equal(v,before_ref[k]) for k,v in model.refiner.state_dict().items()):
        raise AssertionError('Refiner did not update')
    with torch.no_grad():
        prediction=pnas.advance_state(model,graph,graph.x,stats,radius)
        altered=graph.clone();altered.r_nxtstp=graph.r_nxtstp+1000;altered.y=graph.y+1000
        altered.CPRESS=torch.ones(graph.num_nodes)*1e9;altered.CSTATUS=torch.ones(graph.num_nodes)*2
        perturbed=pnas.advance_state(model,altered,graph.x,stats,radius)
        if not torch.allclose(prediction[:,:3],perturbed[:,:3],atol=1e-10,rtol=1e-5):
            raise AssertionError('Future labels entered joint prediction')
        free=graph.free_dof_mask.to(device);prescribed=graph.prescribed_position_m.to(device)
        if not torch.equal(prediction[:,:3][~free],prescribed[~free]): raise AssertionError('BC violation')
        velocity=(prediction[:,:3]-graph.x[:,:3].to(device))/float(graph.graph_level[1])
        velocity=torch.where(free,velocity,torch.zeros_like(velocity))
        if not torch.equal(velocity,prediction[:,3:6]): raise AssertionError('Velocity update changed')
    return dict(passed=True,device=str(device),q15_physical_steps=16,gradient_tail=1,
        base_gradient=grad_base,refiner_gradient=grad_refiner,base_updated=True,refiner_updated=True,
        target_invariance_after_update=True,prescribed_bc_exact=True,velocity_updated_once=True,
        initialization_discarded=True,loss=float(loss.detach()))
