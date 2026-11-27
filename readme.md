# Discretized Quadratic Integrate-and-Fire Neuron Model for Deep Spiking Neural Networks

## Requirements

### Anaconda

If you're using anaconda, we recommend creating an environment by running the command

```bash
conda create -n "SNN" python=3.12
```

### Installing Requirements

After creating your environment, run

```bash
pip install -r requirements.txt
```

## Recreating Results

We have included the batch scripts required to recreate our results within the `sbatch_scripts` folder.

These scripts detail the computational resources and command line arguments used to run each experiment.

Each experiment can be run using the corresponding bash script.

`src/run.sh` also contains various model training configurations.
