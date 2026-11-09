#!/usr/bin/env python3
"""Independent graph topology and leave-one-connected-component-out diagnostic.

R02 extension: read-only treatment of source data and all prior model outputs.
A fixed, previously selected 50:50 ExtraTrees/XGB model is re-fitted only for
this separately labeled *post-selection* diagnostic. Model tuning, new sources,
MD, CHGNet and DFT calculations are not carried out.

Run: python transport/analysis/connected_component_checks/code/graph_and_loco.py
"""
from __future__ import annotations
import hashlib, json, math, re, sys
from pathlib import Path
from collections import Counter,defaultdict
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor

R=Path(__file__).resolve().parents[4]
OUT=R/'transport/analysis/connected_component_checks/evidence'
FIG=R/'transport/analysis/connected_component_checks/figures'
OUT.mkdir(exist_ok=True,parents=True);FIG.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(R/'ml/scripts'))
from modeling import FEATURES,XGB_PARAMS,groups_for_scheme,doi_set,SEED
from generate_features import add_features

def shasum(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()

def assertsame(a,b,what):
 assert np.array_equal(a,b),what

def score(y,p):
 return {'r2':float(r2_score(y,p)),'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p)))}

def main():
 targets_path=R/'data/curated/analysis_dataset.csv'
 features_path=R/'ml/results/grouped_validation/analysis_features.csv'
 source_path=R/'data/literature/source_references.csv'
 r02_path=R/'transport/analysis/chemistry_group_checks/evidence/R02_COMPONENT_MEMBERS_107.csv'
 frozen_paths=[targets_path,features_path,source_path,r02_path,R/'ml/scripts/modeling.py',R/'ml/scripts/generate_features.py']
 before={str(p.relative_to(R)):shasum(p) for p in frozen_paths}
 d=pd.read_csv(targets_path)
 existing=pd.read_csv(features_path)
 assert d.shape[0]==107 and d.composition_key.is_unique
 assert existing.shape[0]==107 and existing.composition_key.equals(d.composition_key)
 new=add_features(d)
 for feature in FEATURES:
  assert feature in existing.columns and feature in new.columns
  assert np.allclose(new[feature],existing[feature],atol=1e-10,rtol=1e-11), f'Formula descriptor disagreement {feature}'
 group=np.asarray(groups_for_scheme(d,'chemistry_publication_connected'))
 comp_old=pd.read_csv(r02_path)
 assert np.array_equal(group,comp_old.component_id.to_numpy())
 assert len(set(group))==19 and max(Counter(group).values())==55
 assert d.primary_source_dois.notna().all()
 assert all(re.match(r'^10\.\S+/\S+',token) for value in d.primary_source_dois for token in doi_set(value)), 'Unexpected DOI token: needs manual provenance audit'
 # Full bipartite graph: samples connect to exact chemistry keys and source DOI keys.
 G=nx.Graph()
 for i,row in d.iterrows():
  tn=f'T:{i:03d}'
  G.add_node(tn,kind='target',composition_key=row.composition_key)
  cf='C:'+str(row.chemistry_group)
  G.add_node(cf,kind='chemistry')
  G.add_edge(tn,cf,relation='same chemistry-family key')
  for doi in sorted(doi_set(row.primary_source_dois)):
   dn='D:'+doi
   G.add_node(dn,kind='publication')
   G.add_edge(tn,dn,relation='same source DOI')
 component_graph=[]
 for s in nx.connected_components(G):
  tg={n for n in s if n.startswith('T:')}
  if tg:component_graph.append(tg)
 assert sorted(map(len,component_graph))==sorted(Counter(group).values())
 for i in range(len(d)):
  for j in range(i+1,len(d)):
   assert (group[i]==group[j])==any(f'T:{i:03d}' in c and f'T:{j:03d}' in c for c in component_graph)
 max_group=Counter(group).most_common(1)[0][0]
 large_indices=np.flatnonzero(group==max_group)
 largest_sub={x for x in nx.node_connected_component(G,f'T:{large_indices[0]:03d}')}
 G55=G.subgraph(largest_sub).copy()
 assert sum(n.startswith('T:') for n in largest_sub)==55
 assert sum(n.startswith('C:') for n in largest_sub)==12
 assert sum(n.startswith('D:') for n in largest_sub)==28
 pubnodes=sorted(n for n in G.nodes if n.startswith('D:'))
 chemnodes=sorted(n for n in G.nodes if n.startswith('C:'))
 doctargets={t:sorted(n for n in G.neighbors(t) if n.startswith('T:')) for t in pubnodes}
 multidoi_keys=[(d.composition_key.iloc[i],sorted(doi_set(d.primary_source_dois.iloc[i]))) for i in range(len(d)) if len(doi_set(d.primary_source_dois.iloc[i]))>1]
 cross_chem=[]
 for node in pubnodes:
  chem=sorted({d.chemistry_group.iloc[int(t[2:])] for t in doctargets[node]})
  if len(chem)>1:
   cross_chem.append({'doi':node[2:],'n_targets':len(doctargets[node]),'n_chemistry_keys':len(chem),'chemistries':';'.join(chem),'in_largest':node in G55})
 cross=pd.DataFrame(cross_chem).sort_values(['in_largest','n_chemistry_keys','n_targets'],ascending=False)
 cross.to_csv(OUT/'R02X_MULTICHEMISTRY_PUBLICATION_EDGES.csv',index=False)
 # Does removal of a single token disconnect the 55 target cluster? This is a
 # structural thought experiment ONLY. No DOI or chemistry key is dropped from
 # any actual cross-validation or model fitting.
 impacts=[]
 for node in sorted(n for n in G55.nodes if not n.startswith('T:')):
  sub=G55.copy();sub.remove_node(node)
  components=[sum(t.startswith('T:') for t in comp) for comp in nx.connected_components(sub)]
  sizes=sorted((x for x in components if x),reverse=True)
  assert sum(sizes)==55
  impacts.append({'token_type':'chemistry' if node.startswith('C:') else 'doi',
                  'token':node[2:],'n_adjacent_targets':G55.degree(node),
                  'n_target_components_after_token_removal':len(sizes),
                  'largest_target_component_after_token_removal':sizes[0],
                  'other_target_components':';'.join(map(str,sizes[1:])),
                  'changes_55_target_connectivity':len(sizes)>1})
 impact_df=pd.DataFrame(impacts).sort_values(['changes_55_target_connectivity','n_target_components_after_token_removal','n_adjacent_targets'],ascending=False)
 impact_df.to_csv(OUT/'R02X_SINGLE_TOKEN_CONNECTIVITY_SENSITIVITY_NOT_FOR_SPLITTING.csv',index=False)
 groupsizes=Counter(group)
 labels=[]
 for gid,sub in d.assign(component_id=group).groupby('component_id'):
  names=';'.join(sorted(set(sub.chemistry_group)))
  labels.append({'component_id':int(gid),'n_targets':len(sub),'n_chemistries':sub.chemistry_group.nunique(),'n_dois':len(set().union(*(doi_set(v) for v in sub.primary_source_dois))),
                 'chemistry_keys':names})
 pd.DataFrame(labels).sort_values('n_targets',ascending=False).to_csv(OUT/'R02X_FROZEN_CONNECTED_GROUPS.csv',index=False)
 # LOCO refit of identical 50:50 ET/XGB model on each of the 19 source
 # components, without accessing any outcome from the held-out component.
 X=existing[FEATURES];y=existing.log10_sigma.to_numpy(float)
 predictions=[];components=[]
 for gid in sorted(groupsizes):
  te=np.flatnonzero(group==gid);tr=np.flatnonzero(group!=gid)
  assert len(tr)+len(te)==107 and len(set(d.chemistry_group.iloc[tr]) & set(d.chemistry_group.iloc[te]))==0
  train_dois=set().union(*(doi_set(v) for v in d.primary_source_dois.iloc[tr]))
  test_dois=set().union(*(doi_set(v) for v in d.primary_source_dois.iloc[te]))
  assert not train_dois.intersection(test_dois),'DOI leakage in LOCO'
  # Fixed chosen model settings: not a new nested tuning or unbiased
  # estimate of hyperparameter selection.
  et=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,max_features=.8,
                         max_depth=8,random_state=SEED,n_jobs=1)
  xg=XGBRegressor(random_state=SEED+1,**XGB_PARAMS)
  et.fit(X.iloc[tr],y[tr]);xg.fit(X.iloc[tr],y[tr])
  pe=et.predict(X.iloc[te]);px=xg.predict(X.iloc[te]);pred=.5*(pe+px)
  baseline=float(np.mean(y[tr])); bas=np.full(len(te),baseline)
  component_mae=mean_absolute_error(y[te],pred)
  baseline_mae=mean_absolute_error(y[te],bas)
  components.append({'component_id':int(gid),'n_targets':len(te),'n_train':len(tr),'n_heldout_dois':len(test_dois),
     'n_heldout_chemistry_keys':len(set(d.chemistry_group.iloc[te])),
     'model_mae':float(component_mae),'baseline_mae':float(baseline_mae),'baseline_minus_model_mae':float(baseline_mae-component_mae),
     'model_rmse':float(np.sqrt(mean_squared_error(y[te],pred))),
     'model_r2':float(r2_score(y[te],pred)) if len(te)>1 else float('nan'),
     'held_out_chemistry_keys':';'.join(sorted(set(d.chemistry_group.iloc[te])))})
  for index,pm,etp,xgp in zip(te,pred,pe,px):
   predictions.append({'composition_key':d.composition_key.iloc[index],
    'component_id':int(gid),'n_train':len(tr),'n_test':len(te),'y_true':y[index],
    'y_pred':float(pm),'extra_trees_pred':float(etp),'xgb_pred':float(xgp),'baseline':baseline,
    'residual':float(y[index]-pm),'absolute_error':abs(float(y[index]-pm))})
 print(f'Completed fixed post-selection LOCO fits across {len(components)} groups',flush=True)
 p_df=pd.DataFrame(predictions).sort_values('composition_key'); c_df=pd.DataFrame(components).sort_values('n_targets',ascending=False)
 assert len(p_df)==107 and p_df.composition_key.is_unique and len(c_df)==19
 p_df.to_csv(OUT/'R02X_FIXED_ENSEMBLE_LOCO_OOF_107.csv',index=False)
 c_df.to_csv(OUT/'R02X_LOCO_COMPONENT_METRICS.csv',index=False)
 target=score(p_df.y_true,p_df.y_pred);baseline=score(p_df.y_true,p_df.baseline)
 group_mae=float(c_df.model_mae.mean());group_baseline=float(c_df.baseline_mae.mean());dif=c_df.baseline_minus_model_mae.to_numpy()
 # Bootstrap independent components, not targets. Descriptive uncertainty only:
 # 19 groups; 11 singletons, heavily uneven sampling, and model family selected
 # on this same cohort. Do not call this a confidence interval for new chemistries.
 rng=np.random.default_rng(314159); boot=20000
 ind=rng.integers(0,len(c_df),(boot,len(c_df)))
 boot_diffs=dif[ind].mean(axis=1)
 quant=np.quantile(boot_diffs,[.025,.5,.975])
 p_sign=float(binomtest(int((dif>0).sum()),len(dif),.5,alternative='two-sided').pvalue)
 macro_exc55=c_df[c_df.n_targets!=55]
 subs=c_df[c_df.n_targets>1]
 stat={
 'study':'R02 joint chemistry-publication connected group structure',
 'source':str(targets_path.relative_to(R)),'n_targets':107,'n_components':19,
 'largest_component_n':55,'largest_component_fraction':55/107,
 'largest_component_chemistries':12,'largest_component_dois':28,
 'singleton_components':int(sum(n==1 for n in groupsizes.values())),
 'n_unique_chemistries':len(chemnodes),'n_unique_source_dois':len(pubnodes),
 'multi_doi_target_n':len(multidoi_keys),'multi_chem_doi_n':len(cross),
 'largest_component_single_token_disconnect_count':int(impact_df.changes_55_target_connectivity.sum()),
 'single_token_disconnects_must_not_be_removed_from_validation':True,
 'connected_component_partition_matches_frozen':True,
 'loco_fixed_ensemble_post_selection':{
   'overall_target_weighted_r2':target['r2'],'overall_target_weighted_mae':target['mae'],
   'overall_baseline_mae':baseline['mae'],'group_equal_mae':group_mae,
   'group_equal_baseline_mae':group_baseline,
   'components_model_better_than_baseline':int(sum(dif>0)),
   'components_model_worse_than_baseline':int(sum(dif<0)),
   'components_with_multiple_targets':len(subs),
   'group_equal_mae_without_55':float(macro_exc55.model_mae.mean()),
   'group_equal_baseline_mae_without_55':float(macro_exc55.baseline_mae.mean()),
   'group_equal_mae_non_singleton':float(subs.model_mae.mean()),
   'group_equal_baseline_non_singleton':float(subs.baseline_mae.mean()),
   'component_cluster_bootstrap_baseline_minus_model_mae_quantiles_2p5_50_97p5':list(map(float,quant)),
   'sign_test_two_sided_p_descriptive':p_sign,
   'largest_component_model_mae':float(c_df.query('n_targets==55').model_mae.iloc[0]),
   'largest_component_r2':float(c_df.query('n_targets==55').model_r2.iloc[0]),
  },
 'interpretation':'A fixed-model post-selection diagnostic on the same 107 targets, not nested model selection or new external chemical-family generalization.',
 'prior_nested_repeats_untouched':True,
 'no_chgnet_dft_md_simulations':True,
 'frozen_input_sha256':before,
 }
 # A compact, readable *supporting* topology figure for a journal appendix.
 fig,ax=plt.subplots(figsize=(9.1,5.1),layout='constrained')
 subnodes=sorted(n for n in G55.nodes if not n.startswith('T:'))
 H=nx.Graph()
 for t in sorted(n for n in G55.nodes if n.startswith('T:')):
  nbr=sorted(n for n in G55.neighbors(t) if n in subnodes)
  for i in range(len(nbr)):
   for j in range(i+1,len(nbr)):H.add_edge(nbr[i],nbr[j])
 H.add_nodes_from(subnodes)
 pos=nx.spring_layout(H,seed=314159,iterations=150)
 chemnode=[n for n in H if n.startswith('C:')];doi_node=[n for n in H if n.startswith('D:')]
 nx.draw_networkx_edges(H,pos,alpha=.22,width=.8,ax=ax)
 nx.draw_networkx_nodes(H,pos,nodelist=chemnode,node_color='#3f6e8b',node_size=180,ax=ax,label=f'12 chemistry labels')
 nx.draw_networkx_nodes(H,pos,nodelist=doi_node,node_color='#d6a45b',node_size=54,ax=ax,label=f'28 source DOIs')
 nx.draw_networkx_labels(H,pos,labels={n:n[2:] for n in chemnode},font_size=7.0,ax=ax)
 ax.set_title('The 55-target joint component: chemistry and publication links')
 ax.legend(frameon=False,loc='lower left',fontsize=8)
 ax.axis('off');fig.savefig(FIG/'R02X_55_TARGET_LINK_TOPOLOGY.png',dpi=165);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8.1,4.6),layout='constrained')
 plot=c_df.sort_values(['n_targets','component_id'],ascending=True).reset_index(drop=True)
 yy=np.arange(len(plot))
 ax.barh(yy-.18,plot.model_mae,height=.36,label='Fixed-model LOCO MAE')
 ax.barh(yy+.18,plot.baseline_mae,height=.36,label='Training-mean baseline')
 ax.set_yticks(yy,[f'C{cid} (n={n})' for cid,n in zip(plot.component_id,plot.n_targets)])
 ax.set_xlabel('Mean absolute error (log10 S/cm)')
 ax.set_title('19 independent groups: post-selection LOCO diagnostic')
 ax.legend(frameon=False,loc='lower right',fontsize=7)
 ax.grid(axis='x',alpha=.13)
 fig.savefig(FIG/'R02X_LOCO_GROUP_ERRORS.png',dpi=165);plt.close(fig)
 assert all(shasum(p)==before[str(p.relative_to(R))] for p in frozen_paths),'A frozen file was unexpectedly modified'
 (OUT/'R02X_STATUS.json').write_text(json.dumps(stat,indent=2)+'\n')
 print(json.dumps(stat,indent=2))
 return stat
if __name__=='__main__': main()
