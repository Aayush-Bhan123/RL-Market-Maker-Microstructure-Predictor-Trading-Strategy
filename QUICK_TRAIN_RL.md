# Quick guide: training the RL market-making agent

```bash
source .venv/bin/activate
python scripts/simulator/train_rl.py --episodes 100 --save-path models/rl_mm_agent      # to see it work
python scripts/simulator/train_rl.py --episodes 1000 --save-path models/rl_mm_agent     # a full run
```

On a 2-core cloud machine, 100 episodes took a minute and a half, which is too few for a good agent,
and 1,000 took about 12 minutes. `--use-predictor` nearly doubles that.

The model is saved to `models/rl_mm_agent.zip`. The script then compares it with two quoting rules
that need no training. If it does not beat them, it is not worth using.

To quote with it, start `python scripts/simulator/run_interface.py`, then in another terminal:

```bash
python scripts/run_rl_strategy.py --model-path models/rl_mm_agent.zip
```

The dashboard's RL tab can also load it. How the simulated market works, what the agent sees and how
it does: [docs/RL_AGENT_GUIDE.md](docs/RL_AGENT_GUIDE.md).

**"No module named 'stable_baselines3'"**: run `pip install -r requirements.txt`.
