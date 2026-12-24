import os
"""
Regenerate hrc_fsm_elegant_diagram_cropped.pdf using graphviz for sharp vector output.
Layout: LR (horizontal), without ratio=fill — nodes keep correct proportions.
"""
import graphviz

dot = graphviz.Digraph(
    name='HRC_FSM',
    format='pdf',
    engine='dot',
)

dot.attr(
    rankdir='LR',
    splines='spline',
    nodesep='0.5',
    ranksep='0.9',
    fontname='Helvetica',
    fontsize='11',
    label='Hierarchical Reinforcement Control (HR-C) Process Flow',
    labelloc='t',
    labeljust='c',
    pad='0.4',
    bgcolor='white',
)

# ── Default node style ────────────────────────────────────────────────────
dot.attr('node',
         fontname='Helvetica',
         fontsize='10',
         margin='0.18,0.12',
         penwidth='1.2',
         fixedsize='false',
)

# ── Low-Level Agent subgraph ──────────────────────────────────────────────
with dot.subgraph(name='cluster_low') as ll:
    ll.attr(
        label='Low-Level Agent  (Tactics & Control)',
        style='filled',
        fillcolor='#D6EAF8',
        color='#2874A6',
        penwidth='1.8',
        fontsize='11',
        fontname='Helvetica-Bold',
        margin='12',
    )

    ll.node('recv',
            label='Receive State\n(Obs, Goal WP)',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('apf',
            label='Calculate APF\nForces',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('ppo',
            label='Predict Action\n(PPO Policy)',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('exec',
            label='Execute Action\n(Sail, Rudder, Motor)',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('sim',
            label='Simulate\nEnvironment Step',
            shape='cylinder', style='filled',
            fillcolor='#D5D8DC', color='#717D7E')

    ll.node('rew',
            label='Calculate Reward\n(Progress + Penalties)',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('learn',
            label='Evaluate & Learn\n(PPO Update)',
            shape='box', style='filled,rounded',
            fillcolor='#AED6F1', color='#1A5276')

    ll.node('dec',
            label='Decision\nPoint',
            shape='diamond', style='filled',
            fillcolor='#F9E79F', color='#B7950B')

# ── High-Level Agent subgraph ─────────────────────────────────────────────
with dot.subgraph(name='cluster_high') as hl:
    hl.attr(
        label='High-Level Agent  (Strategy)',
        style='filled',
        fillcolor='#D5F5E3',
        color='#1E8449',
        penwidth='1.8',
        fontsize='11',
        fontname='Helvetica-Bold',
        margin='12',
    )

    hl.node('wp',
            label='Determine Next\nWaypoint  (A*)',
            shape='box', style='filled,rounded',
            fillcolor='#A9DFBF', color='#1E8449')

# ── Edges ─────────────────────────────────────────────────────────────────
edge_kw = dict(color='#2C3E50', penwidth='1.2', arrowsize='0.8')

dot.edge('recv', 'apf',   **edge_kw)
dot.edge('apf',  'ppo',   **edge_kw)
dot.edge('ppo',  'exec',  **edge_kw)
dot.edge('exec', 'sim',   **edge_kw)
dot.edge('sim',  'rew',   **edge_kw)
dot.edge('rew',  'learn', **edge_kw)
dot.edge('learn','dec',   **edge_kw)

dot.edge('sim', 'recv',
         label='Next State',
         style='dashed', constraint='false',
         fontname='Helvetica', fontsize='9',
         color='#717D7E', penwidth='1.0', arrowsize='0.7')

dot.edge('dec', 'recv',
         label='Continue',
         color='#2874A6', penwidth='1.2',
         fontname='Helvetica', fontsize='9',
         constraint='false', arrowsize='0.8')

dot.edge('dec', 'wp',
         label='WP Reached',
         color='#1E8449', penwidth='1.2',
         fontname='Helvetica', fontsize='9',
         minlen='2', arrowsize='0.8')

dot.edge('wp', 'recv',
         label='Target WP',
         color='#1E8449', penwidth='1.2',
         fontname='Helvetica', fontsize='9',
         constraint='false', arrowsize='0.8')

# ── Render ────────────────────────────────────────────────────────────────
out_dir  = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "plot_hrc_architecture")
os.makedirs(out_dir, exist_ok=True)
out_name = 'hrc_architecture_diagram'

dot.render(filename=out_name, directory=out_dir, cleanup=True)
print(f'Saved: {out_dir}/{out_name}.pdf')
