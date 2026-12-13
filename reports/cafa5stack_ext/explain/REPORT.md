# Why the models predict what they predict (cafa5stack.extensions.explain)

3000 cases (200 evaluation proteins), chosen without the ground truth (not read). Method and caveats: module docstring.

## Summary

  model                                                             metric           group       value    lo     hi      n
    gnn                                              mean logit part: base             all     -3.3184   NaN    NaN   8973
    gnn                                          mean logit part: sequence             all      2.6543   NaN    NaN   8973
    gnn                                        mean logit part: network_mp             all      0.2346   NaN    NaN   8973
    gnn                                     mean logit part: network_label             all      0.6082   NaN    NaN   8973
    gnn                                           mean logit part: network             all      0.8428   NaN    NaN   8973
    gnn                  share of cases where the network raises the logit             all      0.7563   NaN    NaN   8973
    gnn                          mean |network| / (|sequence| + |network|)             all      0.3092   NaN    NaN   8973
    gnn                                                  mean network part             BPO      1.0079   NaN    NaN   1000
    gnn                                                  mean network part             CCO      0.9993   NaN    NaN    999
    gnn                                                  mean network part             MFO      0.5187   NaN    NaN    992
    gnn        median neighbours for 50% of the network contribution (n50)       degree Q1      7.0000   NaN    NaN    748
    gnn                                  median share of the top neighbour       degree Q1      0.1109   NaN    NaN    748
    gnn                                                  mean network part       degree Q1      0.5210   NaN    NaN    748
    gnn        median neighbours for 50% of the network contribution (n50)       degree Q2     13.0000   NaN    NaN    748
    gnn                                  median share of the top neighbour       degree Q2      0.0653   NaN    NaN    748
    gnn                                                  mean network part       degree Q2      0.6696   NaN    NaN    748
    gnn        median neighbours for 50% of the network contribution (n50)       degree Q3     20.3333   NaN    NaN    747
    gnn                                  median share of the top neighbour       degree Q3      0.0519   NaN    NaN    747
    gnn                                                  mean network part       degree Q3      0.9279   NaN    NaN    747
    gnn        median neighbours for 50% of the network contribution (n50)       degree Q4     33.3333   NaN    NaN    748
    gnn                                  median share of the top neighbour       degree Q4      0.0391   NaN    NaN    748
    gnn                                                  mean network part       degree Q4      1.2527   NaN    NaN    748
    gnn         deletion: mean logit drop, top-3 minus random-3 neighbours             all      0.2455 0.229 0.2623   2991
    gnn                        deletion: mean logit drop, top-3 neighbours             all      0.2631   NaN    NaN   2991
    gnn                     deletion: mean logit drop, random-3 neighbours             all      0.0176   NaN    NaN   2991
    gnn           check: max |score from the ego graph - full-graph score|             all      0.0000   NaN    NaN   8973
    gnn    check: median |integrated-gradients completeness error| (logit)             all      0.0069   NaN    NaN   8973
    gnn       check: max |integrated-gradients completeness error| (logit)             all      0.1307   NaN    NaN   8973
    gnn                 check: max |label split - stored neighbour shares|             all      0.0000   NaN    NaN   8973
    gnn        median seed agreement of neighbour contributions (Spearman)             all      0.7206   NaN    NaN   2991
    gnn                         share of the positive network contribution      textmining      0.3674   NaN    NaN   8973
    gnn                         share of the positive network contribution shared partners      0.3135   NaN    NaN   8973
    gnn                         share of the positive network contribution        database      0.1546   NaN    NaN   8973
    gnn                         share of the positive network contribution    experimental      0.0959   NaN    NaN   8973
    gnn                         share of the positive network contribution    coexpression      0.0577   NaN    NaN   8973
    gnn                         share of the positive network contribution     cooccurence      0.0053   NaN    NaN   8973
    gnn                         share of the positive network contribution    neighborhood      0.0048   NaN    NaN   8973
    gnn                         share of the positive network contribution          fusion      0.0007   NaN    NaN   8973
    gnn                             retrained vs frozen predictions: pairs   case proteins 225361.0000   NaN    NaN 225361
    gnn                           retrained vs frozen predictions: pearson   case proteins      0.9806   NaN    NaN 225361
    gnn                     retrained vs frozen predictions: mean_abs_diff   case proteins      0.0162   NaN    NaN 225361
    net                        mean number of neighbours carrying the term             all     32.7807   NaN    NaN   3000
    net                         median share of the top carrying neighbour             all      0.1249   NaN    NaN   2793
stacker share of cases where removing this component lowers the score most             gnn      0.3957   NaN    NaN   3000
stacker share of cases where removing this component lowers the score most             net      0.2377   NaN    NaN   3000
stacker share of cases where removing this component lowers the score most           blast      0.2007   NaN    NaN   3000
stacker share of cases where removing this component lowers the score most             knn      0.1297   NaN    NaN   3000
stacker share of cases where removing this component lowers the score most             mlp      0.0363   NaN    NaN   3000
stacker                              mean score drop without the component             mlp      0.0459   NaN    NaN   3000
stacker                              mean score drop without the component             knn      0.0564   NaN    NaN   3000
stacker                              mean score drop without the component           blast      0.1047   NaN    NaN   3000
stacker                              mean score drop without the component             net      0.1472   NaN    NaN   3000
stacker                              mean score drop without the component             gnn      0.2101   NaN    NaN   3000
stacker                                      mean log-odds part (TreeSHAP)             mlp      0.1110   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)             knn      0.0139   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)           blast      0.2656   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)             net      0.8988   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)             gnn      1.1461   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)       agreement      3.2771   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)         protein     -0.0404   NaN    NaN   2000
stacker                                      mean log-odds part (TreeSHAP)            term      0.0965   NaN    NaN   2000
stacker                    check: agreement with stack_all/predictions.tsv             all      1.0000   NaN    NaN   3000

## Cases with the largest network part (GNN)

## STRING channels, exact (integrated gradients over channel scores)

Completeness error (sum of channel parts - message-passing part): median 0.0072, max 0.1350 logit.

aspect             BPO    CCO    MFO    all
category                                   
coexpression     0.062  0.062  0.061  0.062
cooccurence      0.006  0.004  0.006  0.005
database         0.146  0.151  0.168  0.154
experimental     0.096  0.104  0.101  0.100
fusion           0.001  0.001  0.001  0.001
neighborhood     0.005  0.004  0.007  0.005
shared partners  0.299  0.325  0.276  0.302
textmining       0.385  0.348  0.380  0.370

## Faithfulness: removing the top-k neighbours of each method

AOPC = mean over k = 1, 2, 3, 5, 10, 20 of the logit drop as a share of the network part (higher = the ranking finds what the model uses); insertion = keeping only the top k.

      method  cases  aopc_deletion    lo    hi  aopc_insertion
          ig   2086          0.547 0.524 0.573           0.742
       label   2086          0.393 0.378 0.408           0.555
gnnexplainer   2086          0.271 0.257 0.285           0.446
      weight   2086          0.207 0.191 0.225           0.379
      degree   2086          0.110 0.099 0.119           0.181
      random   2086          0.075 0.070 0.081           0.162

## Sanity: model randomisation

Spearman between the neighbours' integrated-gradients attributions of the trained model and of copies with re-initialised layers (cascading from the output). Near 0: the attributions depend on what the model learned.

          level  cases  median_spearman  mean_spearman  median_spearman_weight
         output   1496           -0.003          0.013                   0.039
message passing   1496            0.001          0.005                   0.039
            all   1496            0.003          0.007                   0.039

### Q4VC05 CCO GO:0016514 SWI/SNF complex

Reference score 0.916

* stacker (stacker): stack_all 0.916 from GO:0016514 SWI/SNF complex; largest drops without a component: net +0.390, gnn +0.221, blast +0.030
* gnn: logit +2.09 = base -7.60 + sequence +1.17 + network +7.03 (messages) +1.49 (neighbour labels); 79 neighbours, half of the network part from 13
  * Q15532 (profile): +0.426 (messages +0.365, labels +0.061)
  * Q8NFD5 (profile): +0.263 (messages +0.214, labels +0.050)
  * O14497 (profile): +0.255 (messages +0.209, labels +0.046)
  * Q8WUZ0 (profile): +0.253 (messages +0.183, labels +0.070)
  * Q86U86 (profile): +0.216 (messages +0.169, labels +0.047)
* label propagation: score 0.513, 22 of 64 STRING / 42 shared-partner neighbours carry the term
* kNN: Q4VC05 (cos 1.00, carries), Q9CXE2 (cos 0.99, carries), Q921K9 (cos 0.95, carries)

### P40155 BPO GO:0007031 peroxisome organization

Reference score 0.882

* stacker (stacker): stack_all 0.882 from GO:0016558 protein import into peroxisome matrix; largest drops without a component: net +0.713, gnn +0.435, knn +0.031
* gnn: logit +4.97 = base -6.72 + sequence +3.28 + network +6.05 (messages) +2.35 (neighbour labels); 39 neighbours, half of the network part from 9
  * Q12462 (string, mostly database): +0.334 (messages +0.287, labels +0.047)
  * P80667 (string, mostly textmining): +0.297 (messages +0.249, labels +0.048)
  * P32800 (string, mostly textmining): +0.295 (messages +0.247, labels +0.048)
  * Q04370 (string, mostly textmining): +0.293 (messages +0.245, labels +0.048)
  * Q05568 (string, mostly textmining): +0.285 (messages +0.237, labels +0.048)
* label propagation: score 0.797, 28 of 37 STRING / 21 shared-partner neighbours carry the term
* kNN: P40155 (cos 1.00, carries), O16224 (cos 0.75), Q07951 (cos 0.74)

### P40155 BPO GO:0043574 peroxisomal transport

Reference score 0.882

* stacker (stacker): stack_all 0.882 from GO:0016558 protein import into peroxisome matrix; largest drops without a component: net +0.713, gnn +0.435, knn +0.031
* gnn: logit +4.22 = base -7.41 + sequence +3.56 + network +6.03 (messages) +2.04 (neighbour labels); 39 neighbours, half of the network part from 8
  * Q04370 (string, mostly textmining): +0.338 (messages +0.290, labels +0.048)
  * P32800 (string, mostly textmining): +0.331 (messages +0.283, labels +0.048)
  * Q05568 (profile): +0.330 (messages +0.256, labels +0.074)
  * Q05568 (string, mostly textmining): +0.329 (messages +0.281, labels +0.048)
  * P80667 (string, mostly textmining): +0.299 (messages +0.250, labels +0.048)
* label propagation: score 0.692, 20 of 37 STRING / 21 shared-partner neighbours carry the term
* kNN: P40155 (cos 1.00, carries), O16224 (cos 0.75), Q07951 (cos 0.74)

### Q6NUP7 CCO GO:1903293 phosphatase complex

Reference score 0.882

* stacker (stacker): stack_all 0.882 from GO:0008287 protein serine/threonine phosphatase complex; largest drops without a component: net +0.617, gnn +0.521, blast +0.150
* gnn: logit +1.61 = base -6.93 + sequence +0.48 + network +7.09 (messages) +0.97 (neighbour labels); 97 neighbours, half of the network part from 12
  * Q9NY27 (profile): +0.505 (messages +0.383, labels +0.123)
  * Q6IN85 (profile): +0.382 (messages +0.254, labels +0.128)
  * P62714 (profile): +0.343 (messages +0.284, labels +0.059)
  * Q9P260 (profile): +0.326 (messages +0.326, labels +0.000)
  * P36873 (string, mostly database): +0.313 (messages +0.292, labels +0.022)
* label propagation: score 0.337, 28 of 96 STRING / 9 shared-partner neighbours carry the term
* kNN: Q6NUP7 (cos 1.00, carries), Q385S3 (cos 0.83), Q9P260 (cos 0.81)

### O14198 BPO GO:0006352 DNA-templated transcription initiation

Reference score 0.710

* stacker (stacker): stack_all 0.710 from GO:0006352 DNA-templated transcription initiation; largest drops without a component: net +0.725, gnn +0.481, mlp +0.037
* gnn: logit +3.62 = base -5.87 + sequence +1.86 + network +6.07 (messages) +1.57 (neighbour labels); 63 neighbours, half of the network part from 14
  * Q9USH1 (profile): +0.215 (messages +0.157, labels +0.058)
  * Q9P6Q0 (profile): +0.210 (messages +0.149, labels +0.061)
  * P87306 (profile): +0.204 (messages +0.140, labels +0.064)
  * O14010 (profile): +0.202 (messages +0.143, labels +0.059)
  * O94376 (profile): +0.199 (messages +0.138, labels +0.061)
* label propagation: score 0.532, 22 of 48 STRING / 44 shared-partner neighbours carry the term
* kNN: O14198 (cos 1.00, carries), Q9SJZ6 (cos 0.89, carries), Q9XZT1 (cos 0.81)

### P40155 CCO GO:0042579 microbody

Reference score 0.944

* stacker (stacker): stack_all 0.944 from GO:0042579 microbody; largest drops without a component: net +0.706, gnn +0.650, knn +0.004
* gnn: logit +3.59 = base -5.05 + sequence +1.07 + network +5.18 (messages) +2.39 (neighbour labels); 39 neighbours, half of the network part from 10
  * Q12462 (string, mostly database): +0.306 (messages +0.260, labels +0.046)
  * Q07418 (string, mostly database): +0.242 (messages +0.195, labels +0.046)
  * P80667 (profile): +0.231 (messages +0.143, labels +0.087)
  * P80667 (string, mostly textmining): +0.229 (messages +0.183, labels +0.047)
  * P53112 (string, mostly textmining): +0.221 (messages +0.174, labels +0.047)
* label propagation: score 0.824, 32 of 37 STRING / 21 shared-partner neighbours carry the term
* kNN: P40155 (cos 1.00, carries), Q12134 (cos 0.74), Q07951 (cos 0.74)

### Q9C1X0 BPO GO:0008380 RNA splicing

Reference score 0.900

* stacker (stacker): stack_all 0.900 from GO:0000377 RNA splicing, via transesterification reactions with bulged adenosine as nucleophile; largest drops without a component: net +0.620, gnn +0.459, blast +0.077
* gnn: logit +2.83 = base -4.74 + sequence +0.37 + network +5.97 (messages) +1.23 (neighbour labels); 100 neighbours, half of the network part from 22
  * O59800 (profile): +0.202 (messages +0.165, labels +0.037)
  * P87126 (string, mostly experimental): +0.201 (messages +0.170, labels +0.031)
  * Q9Y7Y2 (profile): +0.200 (messages +0.164, labels +0.036)
  * Q09909 (string, mostly textmining): +0.199 (messages +0.167, labels +0.032)
  * O14102 (string, mostly textmining): +0.193 (messages +0.162, labels +0.031)
* label propagation: score 0.417, 35 of 69 STRING / 44 shared-partner neighbours carry the term
* kNN: Q9VJL9 (cos 0.94, carries), O94620 (cos 0.92, carries), Q18403 (cos 0.87)

### Q4VC05 CCO GO:1904949 ATPase complex

Reference score 0.916

* stacker (stacker): stack_all 0.916 from GO:0016514 SWI/SNF complex; largest drops without a component: net +0.390, gnn +0.221, blast +0.030
* gnn: logit +0.60 = base -5.51 + sequence -1.05 + network +5.65 (messages) +1.51 (neighbour labels); 79 neighbours, half of the network part from 14
  * Q15532 (profile): +0.266 (messages +0.205, labels +0.061)
  * Q8WUZ0 (profile): +0.219 (messages +0.149, labels +0.070)
  * Q86U86 (profile): +0.210 (messages +0.163, labels +0.047)
  * O96019 (profile): +0.202 (messages +0.163, labels +0.039)
  * Q8NFD5 (profile): +0.175 (messages +0.125, labels +0.050)
* label propagation: score 0.520, 23 of 64 STRING / 42 shared-partner neighbours carry the term
* kNN: Q4VC05 (cos 1.00, carries), Q9CXE2 (cos 0.99, carries), Q921K9 (cos 0.95, carries)

### O14198 CCO GO:0016592 mediator complex

Reference score 0.936

* stacker (stacker): stack_all 0.936 from GO:0016592 mediator complex; largest drops without a component: net +0.671, gnn +0.361, knn +0.019
* gnn: logit +2.93 = base -6.98 + sequence +2.81 + network +5.73 (messages) +1.36 (neighbour labels); 63 neighbours, half of the network part from 11
  * O94376 (profile): +0.286 (messages +0.225, labels +0.061)
  * O14010 (profile): +0.285 (messages +0.226, labels +0.059)
  * P87306 (profile): +0.275 (messages +0.211, labels +0.064)
  * Q9USH1 (profile): +0.225 (messages +0.167, labels +0.057)
  * Q09696 (string, mostly database): +0.204 (messages +0.168, labels +0.036)
* label propagation: score 0.469, 18 of 48 STRING / 44 shared-partner neighbours carry the term
* kNN: O14198 (cos 1.00, carries), Q9SJZ6 (cos 0.89, carries), Q9XZT1 (cos 0.81, carries)

### P49756 CCO GO:1990904 ribonucleoprotein complex

Reference score 0.646

* stacker (stacker): stack_all 0.646 from GO:0005681 spliceosomal complex; largest drops without a component: net +0.728, gnn +0.559, mlp +0.121
* gnn: logit +1.63 = base -3.98 + sequence -1.42 + network +5.46 (messages) +1.57 (neighbour labels); 335 neighbours, half of the network part from 30
  * P62314 (profile): +0.138 (messages +0.109, labels +0.029)
  * P62318 (profile): +0.131 (messages +0.101, labels +0.030)
  * P63162 (profile): +0.131 (messages +0.103, labels +0.028)
  * P09234 (profile): +0.130 (messages +0.101, labels +0.029)
  * P62304 (profile): +0.128 (messages +0.100, labels +0.028)
* label propagation: score 0.543, 123 of 326 STRING / 66 shared-partner neighbours carry the term
* kNN: P49756 (cos 1.00), G3V3B0 (cos 0.88), E7ET15 (cos 0.86)

### Q9C1X0 CCO GO:0071014 post-mRNA release spliceosomal complex

Reference score 0.475

* stacker (stacker): stack_all 0.475 from GO:0071014 post-mRNA release spliceosomal complex; largest drops without a component: net +0.546, gnn +0.440, knn +0.082
* gnn: logit +0.41 = base -7.92 + sequence +1.52 + network +5.74 (messages) +1.07 (neighbour labels); 100 neighbours, half of the network part from 21
  * O59800 (profile): +0.163 (messages +0.127, labels +0.037)
  * Q9USZ3 (profile): +0.161 (messages +0.130, labels +0.031)
  * O14036 (profile): +0.158 (messages +0.127, labels +0.031)
  * Q9UU80 (profile): +0.158 (messages +0.120, labels +0.038)
  * Q9Y7Y2 (profile): +0.155 (messages +0.155, labels +0.000)
* label propagation: score 0.368, 29 of 69 STRING / 44 shared-partner neighbours carry the term
* kNN: Q9C1X0 (cos 1.00), Q9VJL9 (cos 0.94), O94620 (cos 0.92, carries)

### Q9C1X0 BPO GO:0006396 RNA processing

Reference score 0.913

* stacker (stacker): stack_all 0.913 from GO:0006396 RNA processing; largest drops without a component: net +0.616, gnn +0.527, blast +0.067
* gnn: logit +3.18 = base -3.88 + sequence +0.33 + network +5.36 (messages) +1.37 (neighbour labels); 100 neighbours, half of the network part from 23
  * Q09909 (string, mostly textmining): +0.182 (messages +0.149, labels +0.032)
  * P87126 (string, mostly experimental): +0.179 (messages +0.148, labels +0.031)
  * O59800 (profile): +0.173 (messages +0.136, labels +0.037)
  * Q09909 (profile): +0.172 (messages +0.131, labels +0.041)
  * Q9Y7Y2 (profile): +0.168 (messages +0.132, labels +0.036)
* label propagation: score 0.464, 40 of 69 STRING / 44 shared-partner neighbours carry the term
* kNN: Q9VJL9 (cos 0.94, carries), O94620 (cos 0.92, carries), Q18403 (cos 0.87)

