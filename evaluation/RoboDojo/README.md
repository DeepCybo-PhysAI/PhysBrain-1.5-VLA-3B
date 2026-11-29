# Evaluate PhysBrain-1.5-VLA-3B on RoboDojo

This guide runs the released policy on the RoboDojo simulation task `stack_blocks` with evaluation seed 0.

## Set up the simulator

Follow the official [RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/) to install the simulator, download its assets, and configure the robot asset paths. The example below uses the native Conda setup. Your RoboDojo checkout should contain both `scripts/robodojo.sh` and `XPolicyLab/model_template.py`.

## Prepare the policy

Follow the [PhysBrain installation instructions](../../README.md#installation) to create the policy environment. Activate it and set the path to your RoboDojo checkout. The model argument accepts a Hugging Face model ID or a local checkpoint bundle directory.

```bash
conda activate physbrain-vla
export ROBODOJO_ROOT=/path/to/RoboDojo
export MODEL=DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo
```

## Run the evaluation

```bash
physbrain-vla eval-robodojo \
  --model "$MODEL" \
  --robodojo-root "$ROBODOJO_ROOT" \
  --policy-env physbrain-vla \
  --eval-env RoboDojo \
  --task stack_blocks \
  --seed 0
```

Set `--eval-env` to the name of your simulator environment if it differs from `RoboDojo`. The launcher installs the adapter under `XPolicyLab/policy/PhysBrainVLA`, starts the policy server in `--policy-env`, and runs the official evaluator in `--eval-env`. It uses the task's native evaluation count. Change `--task` or `--seed` to run another task or seed.

## Inspect the results

Look under `eval_result/RoboDojo/stack_blocks/PhysBrainVLA/arx_x5/` in the RoboDojo checkout. To list result files for this task:

```bash
find "$ROBODOJO_ROOT/eval_result/RoboDojo/stack_blocks" -name '_result.json'
```

Open the run's `_result.json` for episode outcomes and scores. **Success rate** is the fraction of completed episodes that succeeded. **Score** also credits partial task progress. Saved camera videos (`episode_*.mp4`) are in the same run directory. See the [official evaluation guide](https://robodojo-benchmark.com/doc/usage/quick-evaluation/) for full benchmark runs and result aggregation.
