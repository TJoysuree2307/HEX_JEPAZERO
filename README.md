# HEX_JEPAZERO

HEX_JEPAZERO is an AlphaZero-style agent for 11×11 Hex. During training, two auxiliary predictors use recorded moves to predict features of future boards. The predictor at block 5 predicts a spatial feature map two plies ahead. The predictor at block 10 predicts a pooled board representation six plies ahead. During play, the policy and value heads guide Monte Carlo tree search (MCTS) over legal board positions.

Chun Yin Lam developed the original HexZero agent. Tanuj Joysuree designed and implemented the two JEPA predictors and integrated them into HexZero’s training.

## Run a match

Use Python 3.10 or newer. Install the dependencies in your Python environment, then run an 11×11 game from the repo root.

```bash
python -m pip install -r requirements.txt
python Hex.py
```

The local engine runs original HexZero as Red and the benchmarked JEPA agent as Blue in the same process. Red connects top to bottom, Blue connects left to right, and Blue can swap on its first turn.

## Checkpoints

Both checkpoints use the same HexZero policy/value network and MCTS at play time.

| Agent          | Weights in `agents/HexZero` | Training                                                     |
| -------------- | --------------------------- | ------------------------------------------------------------ |
| `HexZeroAgent` | `hex11_100k.pt`             | Original HexZero                                             |
| `JEPAAgent`    | `jepa_epoch4.pt`            | Block 5 predicts two plies and the final trunk predicts six. |

The JEPA checkpoint was fine-tuned on 256-visit teacher targets. The auxiliary predictors are used during training. The checkpoints store the encoder and policy/value heads used by the game runner.

## Train the models

Edit `ExperimentConfig` near the top of [experiments/hexzero_jepa.py](experiments/hexzero_jepa.py), then run the experiment from the repo root.

```bash
python -m experiments.hexzero_jepa
```

The default output directory is `runs/hexzero_jepa`. Set `resume=True` with the same settings to continue a run, or change `output` to start a new run with different settings.
