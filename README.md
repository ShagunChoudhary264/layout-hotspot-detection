# Layout Hotspot Detection

A small CNN in PyTorch that finds chip layout patterns likely to fail in manufacturing
(lithography hotspots), on the public ICCAD 2012 benchmark.

## Method
- Input: 12 x 12 x 32 DCT features per layout clip, as published in https://github.com/qwepi/SSL
- Hotspots are rare (1.2% of ICCAD-2 test clips), so missed hotspots cost more in the loss.
- Clips are mirrored for augmentation directly on the DCT features, by flipping the block
  order and the sign of odd frequencies. A unit test checks this against mirrored images.
- The decision threshold is chosen on validation clips only, never on test clips.

## Results (test set, mean of 3 seeds)

| Model | ICCAD-2 recall | false alarms | ICCAD-3 recall | false alarms |
|---|---|---|---|---|
| Logistic regression | 95.9% | 1.4% | 97.2% | 8.8% |
| CNN | 96.9% | 0.9% | 98.3% | 6.1% |
| CNN + weighted loss | 96.9% | 2.0% | 98.4% | 7.0% |
| **CNN + weighted loss + mirroring** | **98.5%** | **0.9%** | **98.1%** | **4.5%** |

Weighted loss alone did not help. Mirroring gave the gain. `check_overlap.py` finds no
test clip that is an exact or mirrored copy of a training clip.

## Run
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scikit-learn scipy pytest
git clone https://github.com/qwepi/SSL            # about 1 GB
python -m pytest tests
python train.py --data SSL/benchmarks             # about 15 minutes on 2 CPU cores
```

## Limits
- ICCAD 2012 is an old and fairly easy benchmark; good scores here do not prove the model
  finds new kinds of hotspots.
- Even 1-4% false alarms is many clips on a full chip, so this is a filter before simulation.
