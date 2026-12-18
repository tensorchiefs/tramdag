## v1.0.0rc5 (2026-12-18)

### BREAKING CHANGE

- CS or CI over a source with the default net passes
the spec check; a missing n_source fails at the first forward pass.
- the YAML form of a spec writes input_transform in the
options of a network term, not on the node.
- Node takes kinds in place of schema, and node_spec is
now spec. theta_shift(values, reps, n) is now forward(x, n). A
checkpoint of Node.save holds spec and kinds in place of node_spec and
schema. Node.save no longer refuses a node that reads a source.
- a custom term module subclasses TermModule, builds
from (term, kinds) and defines forward(x, n). ShiftModule and
InterceptModule are gone.
- ContinuousNode(input_transform=) is gone; write
CI("x", input_transform="MinMax"), CS(...) or VC(...) instead.
Term.context and Term.network_parents are gone.
- an InputTransform subclass takes the width of the
network input in __init__ and calibrates on the whole tabular input of
one network.
- the wire form writes node: ContinuousNode instead of
kind: continuous; the experiment YAMLs follow. NodeSpec.kind and
Node.kind are gone. pmf, density, shift_curve and the VC propensity
check raise TypeError for a node of the wrong class.
- input_transform takes "MinMax", "Standardize" or an
InputTransform subclass. The callable form fn(x, train) is gone. The
experiment YAMLs follow. ContinuousNode raises AttributeError on an
unknown name.
- transform names are class names: "Bernstein", "Spline",
"Affine". The classes lose their UT suffix, and make_univariate_transform
is gone. The experiment YAMLs follow.
- activation names are torch.nn class names: "ReLU",
"Tanh", "Sigmoid". The experiment YAMLs follow. ACTIVATIONS is gone.
- a wrong net, term or node class fails with Python's
own error when the flow builds it. It no longer raises a TypeError at
construction.
- an unknown kind raises KeyError, not ValueError.
SourceNode("x.y") imports x.y instead of refusing a string.
- ContinuousNode(input_scale=) is input_transform=, also
in the wire form and the experiment YAMLs. Node.represent is
Node.encode_transform. State-dict keys move from
nodes.<n>.input_scale.* to nodes.<n>.input_transform.*.
- Node(name, spec, schema) takes {parent: NodeSpec}.
SourceNode moves to tramdag.spec. nodes.encode, nodes.schema_entry,
Node.entry and sources.load_source are gone. assemble_inputs takes one
dict of readers. A load error does not name the source.
- Node.ut is Node.likelihood, state-dict keys move from
nodes.<n>.ut.* to nodes.<n>.likelihood.*, and Node.marginal_theta is
gone.
- a load that raises gives its own exception, not a
ValueError.
- SourceNode takes no style, and its wire entry holds
kind and load only.
- fit(n_jobs>1, num_workers>0) raises the AssertionError
of multiprocessing instead of a ValueError.
- Node.fit, fit and fit_jointly take no prefetch_factor.
- the footers of the earlier commits miss these changes.
scores.compute_dl_ds takes (nd, values, reps, x). fitting.train_loop
takes readers, sources, num_workers and prefetch_factor. The function
modules.column_transforms goes.
- Node.features goes; encode the parents with
tramdag.nodes.encode.
- ImageSourceNode and SourceNode subclasses go; write
SourceNode(load=load_npy(path)) or SourceNode(load=fn). load gets its
IDs on the CPU. A source wire entry is {"kind": "source", "load": ...,
"style": ...}. plot_dag labels a source "given".
- the terms take no input_transform. Pass
ContinuousNode(input_scale=) to the parent node instead; one node has
one scale for all its network readers. A continuous wire entry carries
input_scale. Term.acting_options takes no schema, and TermModule loses
input_transform, calibrate and _attach_inputs.
- Node.theta_shift takes (values, reps, n) and
TermModule._compute_live_side takes (flow, values, reps, n). The feats
of a term hook hold the representation of each parent and the loaded
sources; only the raw_parents arrive raw.
- an unknown term, source or net name raises Python's
AttributeError or ImportError instead of a ValueError.
- `VaryingCoefficientModule.recenter` is gone; the
post-fit `finalize(feats)` re-centers the head.
- `plot_dag` takes a spec, not a flow, and
`modifiers="node"` is `modifiers_on_edge=False`. `plot_training`
no longer raises a TypeError for a `stops` that is not a bool.
- `intercept_contributions` no longer gives the key
`parents`; split a contribution label at "+" instead.
- `fit(callbacks=)`, `fit_jointly(callbacks=)` and the
values of a per-node dict take a list of Callback instances. A single
Callback, a bare callable or an iterator is no longer accepted.
- `tramdag.scores.node_scores` and
`tramdag.scores.effect_modifier_scan` are gone; call the flow methods
`scores` and `effect_modifier_scan`.
- `tramdag.fitting.NodeFitMixin` is gone; `Node` defines
`fit`, `fit_classical`, `nll` and `row_log_prob` itself.
`tramdag.nodes.seeded` is `tramdag.fitting.seeded`.
- under `init="glorot"` or `init="normal"`, a term
network that is an `nn.Linear` or a subclass of it keeps torch's init.
- `ShiftModule.scored` is gone.
- `Node.theta_shift` without the propensity column of a
centered VC raises a KeyError instead of a RuntimeError. A custom term
module checks its side columns in `_check_side_columns(node_name, df)`.
- `InterceptModule.calibrate_intercept` is gone; an
intercept module calibrates through `calibrate(train_df)` as every
other term module does.
- a custom shift module defines `forward(feats)` instead
of `shift_value(node, feats)`, and a custom intercept module defines
`forward(feats, n)` instead of `theta_value(node, feats, n)`. The hooks
`split_theta`, `finalize` and `score_columns` take no `node`.
- the state dict of a term that reads a source has no
`_input_transform.train_cols` entry for the source column. A term that
transforms no node parent has no `_input_transform` at all. A
checkpoint of a flow with sources from before this change does not
load; re-save it. `Term.context` is a mapping `{name: SourceNode}`.
- a custom InterceptModule no longer assigns
ci_parents; it sets groups when it has parents.
- a custom ShiftModule calls super().__init__(term)
and no longer assigns key or parents.
- VaryingCoefficientModule.l2 is gone; regularizer()
gives the penalty.
- Node.encode is gone; call
tramdag.nodes.encode(values, node.entry).
- Node.levels and Node.encoding are gone; read
Node.entry, "continuous" or the level count.
- tramdag.spec.INPUT_TRANSFORMS is now private.
- a source entry whose options do not fit its class
raises TypeError instead of ValueError.
- Term.options() is gone; use vars(term).
- `I()` has no net, net_kwargs or input_transform
attribute values in its repr and wire form. SI(input_transform=...)
raises TypeError instead of ValueError.
- tramdag.transforms.StandardLogistic is gone. Use
logistic_log_prob(z), sample_logistic(shape, device, generator) and
logistic_icdf(u) instead.
- SourceNode.label is gone. The plot label of a source
still comes from its class name.
- the default networks of CI and VC use MLP(64, 128,
64). Term.assign_network and net_preset go. The flow build raises for
a wrong network keyword.
- Node.net_input is removed; the term module maps its
own inputs.
- `I`, `CI` and `CS` take no `context=` option. Write
the column as a `SourceNode` entry of the spec and name it as a
parent. `sample(context=)` is now `sample(sources=)`, and
`flow.context` is now `flow.sources`, a mapping from name to source.
- `I` and `CS` carry `context` on the wire; strict
loading needs it. Every `I` entry carries `context: []` by the wire
rule.
- `I`, `CI`, `CS`, `VC`: `units`, `activation`,
`batch_norm` move into `net_kwargs`; specs and checkpoints carry `net`
and `net_kwargs`. An rc4 checkpoint loads after this move in its `spec`
entry (a flow) or its `node_spec` entry (a node). `init=` keeps torch's
init for the layers that a custom term holds in its own `nn.Sequential`
or `nn.ModuleList`.
- `modules.ACTIVATIONS` moved to `networks.ACTIVATIONS`.

### Feat

- add a max pool after each CNN block with pool
- let MLP read sources through n_source
- write any node class to the wire form by kind or import path
- load sources in DataLoader workers during a fit
- run validation and queries in chunks of batch_size
- give a source its loader as SourceNode(load=)
- scale network inputs on the node with input_scale
- give MLP its defaults and build term networks in Term
- **spec**: resolve a bare net name in tramdag.networks
- **spec**: make assign_network the public network contract
- pass network options to the network terms as keywords
- **networks**: add CNN for one image source
- **plots**: draw a source as a dashed box with its label
- read sources as parents of CI and CS
- read context columns in intercepts and complex shifts
- give input transforms per input
- take any network class through net= and net_kwargs=

### Fix

- **docs**: keep the module template out of notebook execution
- skip input_transform in strict loading over ordinal parents
- leave the one-hot columns of an ordinal parent raw
- restore the node dtype after fit_classical
- load in a query only the sources that its nodes read
- **transforms**: let the ordinal marginal start read any array
- **flow**: pass the row count to a map that reads no column
- **readouts**: name design columns by the width of each encoding
- **nodes**: keep only the class and encoding of each parent in a checkpoint
- **fitting**: start loading workers only for a fit that reads a source
- **spec**: export SourceNode in the public names of spec
- **nodes**: stage a checkpoint on disk and follow a link at its path
- **fitting**: load the sources of a fit through one seeded DataLoader
- apply the scale guards to network parents and save atomically
- keep a checkpoint on a failed save and finalize on the view
- represent only network parents and name a source load
- run every callback of a generator passed as callbacks
- **notebooks**: call the free intercept with its features
- calibrate parents against the frame order, load in the model dtype
- complete a loaded history with the keys a node starts with
- freeze the input-transform statistics in the model dtype
- **notebooks**: keep the demo CI networks at units=(8, 8)
- let the intercept use the base rule of acting options
- **spec**: name the valid keywords when a net keyword fails
- refuse the base class itself in _import_class
- import terms, sources and nets through one _import_class
- name the source in load, ID and strict-loading errors
- check what a source's load returns
- check the options of a source in strict loading
- keep tuple options of a source through save and load
- refuse a negative or fractional source ID
- **plots**: measure the legend on every matplotlib backend
- refuse a source checkpoint or transform that cannot work
- **plots**: keep the source legend inside a small DAG figure
- sharpen the errors of SI, net paths, net shape and do keys
- check context columns in the intercept and CS only
- serialize a custom term's own net option unchanged
- **readouts**: name the term when shift_curve cannot read it
- **fit**: seed torch's global stream during a seeded fit

### Refactor

- let a default MLP read a source through n_source
- derive the loop label and build the batch view once
- name the validation chunk rule in one helper
- move the read-outs to the (x, n) contract and go green
- give each flow node its inputs with live side columns
- encode each training batch through the kinds it reads
- read a node's inputs through the kinds it reads
- run every term module on (x, n) with NetInput
- move input_transform from the node to the network term
- size the input transforms by the width of a network input
- rewrite utils.py along the module template
- **nodes**: rename _list_readers to _map_parent_encode_transforms
- **nodes**: build the input transform with an explicit if
- **spec**: declare encode on NodeSpec
- **spec**: let _format_option format nested options itself
- **spec**: apply the round 2 review of the node kinds
- **nodes**: make Node.context the mapping of its sources
- **nodes**: call the likelihood module directly
- **transforms**: fold the ordinal functions into OrdinalCutpoints
- **fitting**: let train_loop read the readers and sources of its nodes
- **flow**: run every query chunk through one helper, _map_rows
- **modules**: name side columns in an attribute and call their hooks only
- **nodes**: let tensorize read the levels and sources from the specs
- read the callback nodes by duck typing and the plot label by family
- **nodes**: fit the input transform on the frame the calibration checked
- **spec**: give terms and nodes one plain-data base, PlainData
- write a node entry by its class, as a term entry is
- make each input transform a class with fit and forward
- name a monotone transform by its class
- take an MLP activation as a torch.nn class or its name
- resolve every string option with one helper, resolve_name
- name the network input of a node encode_transform
- encode node values through the node specs
- **nodes**: give each node kind its likelihood module
- drop a no-op array copy and split the import-path test
- name the chunk helpers of the queries by their verb
- **nodes**: refuse a node save in one check
- **sources**: let the error of a failing load through
- **sources**: drop the plot style option of a source
- **fitting**: let a forked fit refuse loading workers itself
- **fitting**: drop the prefetch_factor keyword of the fits
- **nodes**: assemble each batch's inputs once
- resolve term, source and net classes in _resolve_class
- **spec**: refuse network keywords of a term without a net in one branch
- **modules**: keep the sources of a term module in one mapping
- fold the VC recentering into finalize, tidy the docs
- name the query inputs and tidy the review findings
- plainer arguments of plot_dag and plot_training
- draw the DAG arcs from points
- simplify the effect-modifier scan
- simplify the VC lookup and the read-outs
- run the L-BFGS stage of the classical fit in a helper
- drop the special cases of the epoch loop and the jobs
- take callbacks as a list of Callback instances
- make the scores and the scan read-out methods
- start every node history with all its keys
- move the node fit methods into Node
- re-draw the layers of every MLP and the LS weight
- reach the shift modules through node.shifts
- drop the scored flag of the shift modules
- keep the side-column hooks for the propensity only
- set the transform domain in the node calibration
- make the term hooks the module forward
- load a checkpoint with load_state_dict
- index the input-transform columns once
- let the term module load its sources
- derive ci_parents from the intercept groups
- set the parents and the key of a shift in its base
- inline VaryingCoefficientModule.l2 into its regularizer
- drop the one-line Node.encode wrapper
- keep the level count of a node in one attribute
- give only theta and shift from the conditional helper
- drop the levels flag of the flow tensorize helper
- tell a node from a flow by type in the callbacks
- simplify the checks and helpers of spec
- declare the public names of spec
- read the transform of a continuous node from its intercept
- drop the refusal of a source with terms
- let the TypeError of a source rebuild through
- drop Term.options, which was dict(vars(self))
- give a parentless intercept no network
- simplify the transform classes
- turn StandardLogistic into three functions
- move the source plot label into plots
- name five more private helpers by verb and object
- name the private functions and methods by verb and object
- **flow**: build the loaded flow in a named function
- **spec**: place _deserialize_source with the private functions
- **modules**: map the network inputs in the term module
- share the checkpoint steps of Node.load and the flow load
- **modules**: give the VC modifier input from one method
- share node equality and hash in a NodeSpec base class
- make classical a class attribute of Term and LS
- **modules**: build, feed and zero the term networks once
- keep the shared term behaviour in Term
- name the spec, flow, modules and nodes helpers by action
- reword the sources-only transform message, name two tests
- drop the dead no-transform branch for sources
- run the source-reader rules from _check_node
- call a modelled node without parents a root node
- drop the dead context test in shift_curve
- seed the fit inside the train loop
- build networks through networks.MLP

### Perf

- **fitting**: validate in chunks only when a fit reads a source

## v1.0.0rc4 (2026-12-07)

### Feat

- warn when a network reads a large parent without scaling
- return log_prob as a numpy array

### Fix

- **docs**: keep mkdocs-bibtex from reading @pytest as a citation
- point the unscaled-parent warning at the user's call
- say model, not node, in EarlyStopping.on_fit_end
- raise TypeError for a non-string VC propensity
- store a copy of the spec in CausalFlowDAG
- keep load from touching torch's global RNG
- read CausalFlowDAG.device from the parameters
- mark the last epoch best for a node without best_epoch
- raise in FitMixin.warm_start when no node has a VC term
- **plots**: keep scaled nodes inside the axes limits
- **plots**: bend middle-row skip edges up and down by layer parity
- **plots**: scale the node box with the font scale
- **ci**: let a shrinking count pass the ratchet
- require torch 2.6, the first with get_total_norm

### Refactor

- require --n-obs and --mc-n in the generators
- sort the spec with graphlib.TopologicalSorter
- check the VC propensity type at construction
- make the ShiftModule side-column hooks private
- name the callback hook argument model
- spell varying_coefficients out in full
- call Node.log_prob from flow.density
- **experiments**: drop code defaults for seeds, truths, bins
- **experiments**: share the generator CLI and simulate docs
- **experiments**: share the triangle fit steps in helpers

## v1.0.0rc3 (2026-11-03)

### BREAKING CHANGE

- the callable form f(name) of epochs, learning_rate and
callbacks is gone. Use a dict or a defaultdict. A bare callable in
callbacks is now an on_epoch_end hook, as in Node.fit.
- CausalFlowDAG.fit(seed=s) no longer derives a shuffle seed
per node index. Seeded per-node fits give other numbers. A node now fits
as Node.fit with the same seed, independent of the other nodes.
- a seeded construction no longer reseeds torch's global
RNG. Pass seed= to fit, fit_jointly, sample and abduct for a
reproducible run.
- learning_rate now defaults to None. Giving it
together with optimizer= raises ValueError. Before, fit ignored it.
Without both, the default stays Adam at 1e-2. CausalFlowDAG.fit
checks once, before any node fits.
- fit and fit_jointly no longer check epochs, batch_size
and verbose. They no longer refuse a callbacks entry that is a class or
not callable. A Callback instance runs as it is. Anything else becomes
an on_epoch_end hook. They still refuse two weight-restoring callbacks.
CausalFlowDAG.fit still refuses an optimizer instance.

### Feat

- per-node fit arguments as a value or a dict
- one shuffle stream from the fit seed
- CausalFlowDAG.warm_start warm-starts every VC node
- history_frame marks the restored epoch
- **experiments**: VACA uses the reference min/max domain
- seed each random act on its own
- learning_rate and optimizer= exclude each other
- fit_jointly trains all nodes with one optimizer

### Fix

- the missing-validation error names no single fit method
- a per-node dict key that names no node raises
- strict spec loading skips options that cannot act
- warm_start starts its twin from a fixed seed
- EarlyStopping reads each node's validation under fit_jointly

### Refactor

- build the fit optimizer in one place
- drop the class special case of per-node arguments
- drop the re-validation of fit arguments
- delete the diagram generator

## v1.0.0rc2 (2026-11-02)

### BREAKING CHANGE

- outcome is a method. Call flow.outcome() instead of
reading flow.outcome.
- seeded fits differ from earlier versions.
- plot_training takes stops=True instead of a dict. It
reads the stop epochs and the best epochs from the node histories.
- write the transform options of an intercept as
transform_kwargs={"n_coeffs": 5}, not as free keywords.
- node_negative_log_prob, Node.ls_weights and the public
node_log_prob are gone; use nll, Node.ls_coefficients and
Node.row_log_prob.
- Node(name, node_spec, parents) and term modules
module(term, schema) replace the spec argument; callbacks receive the
node; PerNodeEarlyStopping and per_node_adam are gone; optimizer= of
CausalFlowDAG.fit is a factory; the fit_classical report and the
checkpoint layout change, so v1.0.0rc1 checkpoints do not load.

### Feat

- export EarlyStopping and the plot functions from tramdag
- seed each node's initialization from the seed and its name
- **plots**: record each node's best epoch; plot_training marks it
- **flow**: history_frame gives one row per node and epoch
- **nodes**: Node.warm_start sets each VC beta0 from a classical fit
- **flow**: zero_shift_networks starts every CS shift at 0
- **nodes**: Node.parameter_groups gives the parameters by kind
- **spec**: strict loading requires every option that acts on a term
- **flow**: CausalFlowDAG.outcome gives the one node without children
- **spec**: spec_from_dict(strict=True) refuses omitted shaping options
- **callbacks**: EarlyStopping min_epochs and smoothing
- **plots**: ax= and style=, modifiers on the treatment edge, plot_varying_coef
- Node is public and saves and loads on its own
- every node fits itself; the flow fits node by node

### Fix

- density takes a reversed grid; a scan without candidates is empty
- outcome is a method
- a reversed frame tensorizes
- docstrings name transform_kwargs for transform options
- the package exposes no version function
- final review round two
- bound the Newton polish of fit_classical and accept a kink
- **callbacks**: the restore error names min_epochs
- **plots**: plot_training refuses a stops value that is not a bool
- state that fit_classical leaves a float32 model
- fit_classical reaches the optimum and reports a stall
- refuse a do key that is not a parent in pmf and density
- refuse a plot_varying_coef modifier that the term lacks
- check the do keys of pmf and density like sample
- refuse nan and inf in a continuous column
- **plots**: modifier arrows clear every node; three plot edge cases
- **plots**: plot_training keeps spikes, title and legend off the marks
- the effect-modifier scan leaves out descendants of the treatment
- sample(u=) keeps the latents' index
- an ordinal draw takes the model's dtype
- **experiments**: figure titles, captions and colours that misled
- an additive intercept is not a joint term
- n_jobs is Linux only; its tests skip elsewhere
- a centered VC's validation NLL uses the live propensity again
- an unseeded forked fit draws its base seed again
- **notebooks**: the markdown cell marker stands on its own line
- accept a numpy integer as a schema level count
- keep each node's normalized callbacks
- calibrate every node first; name a bad schema entry
- check every node's callbacks before the first node fits
- name a missing schema parent and an optimizer class
- forked fits load callable transforms, evaluate, and check first

### Refactor

- derive converged from stop_reason in fit_classical
- reuse _node_seed and zero shift nets in one loop
- **experiments**: check_data keeps only the comparison
- drop the check mode of the state-dict smoke tool
- take transform options only as transform_kwargs
- drop the comments in the experiment code
- drop the comments in src and tools
- one name per concept on the node and the flow
- the forked fit loads states without the lazy import
- design_matrix encodes the parents through Node.features
- no seed draw for unseeded forked fits
- drop the schema and optimizer-class guards
- **experiments**: fit_paper uses the default Adam and ls_weights
- one LS-weight reader; fewer single-caller helpers
- one schema_entry for the node and the flow's schema
- **experiments**: fit_paper fits node by node
- plot_training marks stops=, not frozen=
- score_columns takes no flow
- Node(name, node_spec, schema) and one own-encoding value
- one tensorize loop for the flow and the node
- each node calibrates itself and keeps its own flag
- a node encodes and tensorizes its own columns
- nodes and term modules read a parent schema, not the spec

## v1.0.0rc1 (2026-10-01)

### BREAKING CHANGE

- a flow saved with any VC term no longer loads, not only
one with a centered term: every VC spec serializes the renamed option,
an uncentered one as center=None. Refit and save again.
- VC(center='<col>') must become VC(propensity='<col>');
a flow saved with a centered VC term no longer loads.
- CausalFlowDAG.calibrate is private (_calibrate). Pass
marginal_init to fit instead of calibrate.
- PerNodeEarlyStopping takes no lr_patience, its patience
is optional, and its min_delta defaults to 0.0 (was 1e-4). EarlyStopping
gains min_delta (0.0 keeps its strict improvement rule).
- PerNodePlateau is gone. PerNodePlateau(patience=p,
freeze=f) becomes PerNodeEarlyStopping(patience=max(4 * p, f),
lr_patience=p) for the same freeze point, now with the best weights
restored; restore_best=False keeps the last ones. step() takes the flow
as its first argument.
- CausalFlowDAG.init_marginals is gone; pass
marginal_init=True to fit or calibrate. Experiment YAMLs use the key
marginal_init instead of init_marginals.
- fit_classical takes no grad_tol argument.
- history["lr"] entries of an untagged optimizer are
dicts, not floats or lists.
- `converged` in the fit_classical report changes meaning
and the report gains `stop_reason`.
- fit_classical(marginal_init=) is gone. It was added in
the previous commit for symmetry and it buys nothing: the route is
full-batch L-BFGS on a concave objective, so it lands on the maximum
likelihood wherever it starts. Measured on the stroke case study over
five seeds and both cohorts, every node's validation NLL moved by at
most 0.003, which is the seed spread, and the fit was marginally slower.
A knob that provably does nothing is one to remove.
- `tramdag.Fn` / `tramdag.FnShift` are gone; a spec or
checkpoint carrying a `term: Fn` entry no longer loads.
- `python -m paper.<script>` is `python -m <script>` from
experiments/, and `python -m check <name>` takes no area.
- code reading `Term.term` reads `Term.name`.
- a spec dict or YAML written with `effect:` no longer
loads; rename the key. Checkpoints saved before this commit need the same
rename inside their spec dict.
- fit(vc_ehat=) removed; VC(center=True) must become
VC(center='<column>'); ShiftTerm.shift_value/score_columns lose the
ehat parameter; side_keys/check_side became side_columns/check_column.
- additive-CI checkpoints re-key —
nodes.*.intercept_nets.* becomes nodes.*.intercept.nets.* (parameters
proven bit-identical under the rename; smoke baseline consciously
re-recorded here; 0.4 is unreleased, refit instead of shimming).
- RestoreBest is gone — use EarlyStopping() (restore
without stopping) or EarlyStopping(patience=N).
- before_fit_callbacks / after_epoch_callbacks /
after_fit_callbacks are gone; RestoreBest.restore no longer exists
(restoration is automatic).
- fit(epochs=) is now required, and every default in the
package states a reason.

### Feat

- **callbacks**: PerNodeEarlyStopping, early stopping per node
- **fit**: the marginal start is an option on calibrate and on fit, off by default
- **exps**: the marginal start is a blueprint switch, on where it holds
- **exps**: reports with sections and captions, the package's plots in every run
- **spec**: a custom term serializes as its import path
- **flow**: log_prob takes a node subset
- **transforms**: a continuous node starts at its empirical marginal
- **conditioners**: optional batch norm, settable from the spec
- **fit**: the optimizer's learning rate is on record, history["lr"]
- tramdag.plots — plot_dag, plot_marginals, plot_training
- **flow**: a frame that lacks a spec column fails by name
- **callbacks**: PerNodePlateau records the epoch each node froze
- **docs**: the class UML joins the generated views
- **exps**: the blueprint — full DAG spec and every training number in YAML
- **carefl**: train on the reference's own rows — the figure gap was the data
- **rc**: step 12 — fn_shift and register_term are the extension points
- **callbacks**: RestoreBest merges into EarlyStopping
- **fit**: one callbacks= kwarg replaces the three hook lists
- Keras-shaped fit — validation_data/-split, verbose; Logger dissolves
- **notebooks**: the demo self-stops — PerNodePlateau over per_node_adam; NN naming
- **experiments**: DGP-truth columns in the CI reports; fit wall time recorded
- **flow**: init_marginals — the calibrated start as an explicit, repeatable step
- **flow**: callback lists around the loop, the recipes ship in tramdag.callbacks
- **flow**: net_input_scaling="minmax" — the reference's scale_df for the nets
- fit(marginal_init=) defaults to True
- density() — the analytic conditional density of a continuous node
- one intercept, first, written or not — the formula is canonical
- the paper's own architecture, stated in the configs, not inherited
- score ordinal counterfactuals against what is actually identifiable
- the two benchmarks are back, running, and their docs resolve again
- clean cut — simulations and data move out of the framework
- paper-aligned SI/CI constructors; transform kwargs pass straight through
- surface the hidden training knobs as optional kwargs
- additive intercepts only via allow_interaction=False
- VC takes modifiers positionally, units= everywhere, one MLP builder
- transformation syntax -- + sums, bare I, allow_interaction, basis on I

### Fix

- **fitting**: warn when fit_classical does not converge
- **callbacks**: the option errors say what to pass
- **notebooks**: the strategy comparison ceiling leaves room for the per-node stop
- **spec**: VC errors say what is supported, not what may come
- **flow**: a frame column of object dtype reads as numbers again
- **fit**: the classical report names the spent evaluation budget
- **fit**: the classical report says why it stopped, and `converged` means it
- **docs**: strict build and hooks pass in CI
- two defects the review of the simplification turned up
- **readouts**: shift_curve builds its grid on the flow's device
- four defects a review reproduced, each with a regression test
- **readouts**: shift_curve copies its grid, like every other entry point
- **docs**: the second consistency pass
- **docs**: a grammar slip in the ADR's revision note
- **docs**: the consistency sweep after the restructure
- **spec,flow,transforms**: five defects the review of today's work turned up
- **docs**: the site renders notebook math and docstring tables
- **docs**: the API cross-references stop overflowing their table column
- **docs**: display math must not wrap an align environment
- **docs**: the PDF build actually runs, and its tables get column widths
- **flow**: an ordinal value must be a level index everywhere
- **plots**: an empty spec and an unfitted flow fail by name
- **plots**: the freeze labels hang from the visible top of the zoomed axis
- **docs**: render the mermaid diagrams — superfences needs the mermaid fence
- **experiments**: CAREFL settles at 3000 @ 0.002 — held-out beats one noisy point
- **experiments**: the triangle net was misread — hidden is (25,25), not [2,25,25,2]
- **experiments**: VACA/CAREFL back to the reference protocols — the visual pass
- **tests**: the state-dict tripwire is Linux-only
- **rc**: review sweep — Term pickles again; the honest-claims fixes
- **callbacks**: refuse a zero start rate, note the scheduler conflict, renderer-proof anchor
- **callbacks**: review round — group-stamped rate restore, stale-val after classical fit, doc dedup
- keras-fit review round — stale-val guards, side-input strictness, trims
- **docs**: exclude hooks.py's __pycache__ from the built site
- **docs**: load MathJax's boldsymbol extension statically
- **ci,docs**: the CI comment table survives cml; math renders on every docs page
- **ci,docs**: final-round findings — group leakage, PDF dedup, py.typed
- **notebooks**: the conf-int helpers were prose — a missing cell marker
- **notebooks**: finish the classical-fit port to the 0.4 fit surface
- **flow**: callbacks fail fast, review-cycle polish across notebooks and docs
- **experiments**: the classical anchor's bounds carry the cross-machine spread
- **flow**: glorot init keeps the VC head's zero start; init="normal"; stricter fit inputs
- **ci**: pass the notebook markdown list to pandoc as an array
- **carefl**: the paper's x_obs is in CAREFL's standardized units, not the SCM's
- a source node is canonical and hashable; specs survive json; the inverse warns
- close the findings of the four-way review against main
- a "why" silenced both edges of the band check, and centers decayed unseen
- ground truth that describes the code, and bounds that can catch a regression
- each experiment takes its architecture from its own reference script
- the restructure had dropped a load-bearing hyperparameter
- the review's findings — CI never ran the area tests, and more
- two silent-then-confusing failures found comparing against main
- ls_coefficients crashed on a node mixing LS and CS terms
- the intro notebook imports logging
- load() closes the ordinal marginal-init guard too
- export ordinal_marginal_init_theta in transforms.__all__
- migrate the last 0.3 call site, unstale the spec docstring
- **ci**: execute notebooks in notebooks/, restrict to the two showcases
- **ci**: install pandoc, it is not preinstalled on the runners
- **ci**: build docs without the target ref's docs group

### Refactor

- **spec**: VC(center=) becomes VC(propensity=)
- **flow**: calibration is private; fit calibrates on its first run
- **callbacks**: EarlyStopping and PerNodeEarlyStopping take the same options
- **callbacks**: PerNodeEarlyStopping steps privately, names follow
- **flow**: calibrate sets the marginal start in its node loop
- **spec**: the term lookup imports a dotted path itself
- the marginal start is the marginal_init flag only
- **fit**: the classical gradient bound is a module constant
- **fit**: history["lr"] is one dict per epoch
- **modules**: a term module is an nn.Module by its base class
- **fit**: fit_classical takes no marginal start
- drop the Fn term
- the paper replications are the only experiments
- CausalFlowDAG reads top to bottom; three small folds
- one spelling per thing across the package; prose follows the code
- a term module is constructed from its term; no build classmethods
- every term sets its name; a term holds its module class; spec imports modules
- a term names its module by import path; no registration stamp
- conditioners.py and terms.py are one module, modules.py
- **spec**: a term's spec checks and its edge ownership are two things
- node-kind branches are Node methods; no private cross-imports
- six mechanisms that existed for one situation each; Node is public
- **spec**: three spellings with one caller each are gone
- required arguments replace None defaults; cells carry a joint flag
- inline the single-use helpers
- delete the dead parameters, branches and probes
- **spec**: a term is its __init__ keywords; no dataclass machinery
- close the four consistency gaps a review named
- delete what is dead, and ask the spec instead of guessing
- **spec**: `I` names its options, and a guard pins their defaults
- **spec**: a term class carries `name`, not `term`
- **spec**: a term serializes as `term:`, not `effect:`
- **spec**: only the paper's symbols alias the term classes
- **spec**: pythonic class names; the term contract slims down
- **spec**: an effect is a Term subclass; the registry is gone
- **spec**: "basis" is the base distribution; the monotone map is the transform
- **spec**: the ordinal basis check is its own helper
- no magic — terms calibrate themselves, the start is always yours
- 1.0 is a clean cut — drop the pre-1.0 loading paths
- **rc**: lean pass + critical test review — both loops' findings
- **rc**: propensities are a column — fit(vc_ehat=) dies
- **rc**: methods stay methods — mixins replace the delegate layer
- **rc**: deletion pass — the audit's cuts, behavior identical
- **rc**: step 13 — options live per effect; the spec closes its gaps
- **rc**: step 11 — the last dispatch sites move onto the registry
- **rc**: step 10 — side inputs are a term contract
- **rc**: step 9 — the intercept slot is a term
- **rc**: step 8 — score columns come from the terms; scan takes column=
- **rc**: step 7b — shift terms own their behavior
- **rc**: step 7a — the effect registry; validators live on their entries
- **rc**: step 6 — the kind branches concentrate; marginal init is a hook
- **rc**: step 5 — read-outs move to readouts.py; shift_curve is public
- **rc**: step 4 — the fitting paths move to fitting.py
- **rc**: step 3 — the node model moves to nodes.py, verbatim
- **rc**: step 2 — node_terms dies; the term list is node.terms
- **rc**: step 1 — purely additive prep
- input_transform review round — keys live where they exist, docs de-drifted
- input_transform= per term replaces the flow-level net scaling
- **experiments**: the tuned protocol — 30-71% less training, every bound kept
- uniform (df, node) queries, loud degenerate data, no utils module
- **experiments**: the R code's do-values, triangle init, and batch 256 for CI
- **experiments**: the paper protocol and the benchmark on the hooks
- **flow**: fit is one loop — optimizer= and callback= hooks, calibrate()
- **experiments**: second review cycle — shared truths, one cs-curve helper
- **experiments**: the review cycle — one fit helper, shared plots, dead code out
- **experiments**: the paper replications follow the paper's R code 1:1
- the follow-up list — no key-set check, one L-BFGS call, a batch_size guard
- dissolve every complexity hotspot; the gates now bind everywhere
- the last of the unreachable code, and a hook that guarded nothing
- one implementation per fact, in src and in the experiments
- drop code that no caller and no branch can reach
- delete what an audit proved dead
- drop two bits of ceremony the review found
- utils takes parsed config, and collects the non-modelling helpers
- one maintained notebook set, no parked directory
- one directory per experiment area, config reader into the framework
- one self-contained script and YAML per experiment
- sweep the orphans of the special-case removal
- progress goes through module loggers, not print
- drop the special cases nothing uses
- terms, not transformation; and one flat formula shape
- one home for the parent encoding and the stroke spec
- delete term(), the string-label term factory
- **flow**: one node accessor, one unknown-node message
- strict zips, and small idiom cleanups in src
- **simulations**: one home for the shared dataset draws and docs
- **experiments**: share the plotting boilerplate
- collapse four small redundancies
- **simulations**: share the generator boilerplate
- **flow**: one tensorizer, one source-proxy builder
- **spec**: one intercept scan, and drop the unused Term.slot
- **spec**: serialize Term.options whole
- pythonic names for every term constructor
- drop every backward-compatibility path
- one _np_dtype property replaces eight dtype dances
- remove the dead names found by the review
- generic Term of effect, parents and options
- pass the VC-only Term settings as options kwargs
- drop Transformation, + sums build plain lists
- def intercept(), keep I as the exported alias
- restore the CLeaR paper replications, drop dead runner helpers
- give the runner scripts argparse CLIs
- read __version__ from package metadata
- remove unused imports
- drop the sys.path hacks in experiments
- drop the unused load_rct alias
- use td.machine_info in perf_machine


- one introduction, a fitting-API notebook, and two new guides
- remove the autoresearch guard, and gate what was ungated
- MkDocs replaces pdoc; the PDF is typeset by pandoc + XeLaTeX

## v0.3.0 (2026-06-19)

### Feat

- **flow**: opt-in calibrated warm-start init for unconditional nodes

### Refactor

- rename warm_start -> marginal_init (pure rename, no logic change)

## v0.1.0 (2026-06-11)
