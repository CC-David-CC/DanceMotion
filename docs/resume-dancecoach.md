# Resume DanceMotion and DanceCoach

## Create a contributor workspace

On a replacement machine with Git installed, choose a new directory and run these commands.

```sh
git clone https://github.com/CC-David-CC/DanceMotion.git
cd DanceMotion
git switch -c dancecoach-continue
```

Follow the [CPU quick start](../README.md#start-on-your-own-machine) to install the project environment, reproduce the wrist-model evaluation and train a local baseline. The [MuJoCo replay](../README.md#reproduce-a-physics-trial-on-cpu) checks the physical simulation against archived measurements. Add `--pelvis-head` to compare the experimental controller. Push your branch to a fork or use collaborator access to open a pull request.

## Resume the parent goal

Open the cloned directory as the workspace. Give a new Codex thread this goal:

> Implement plans/dancecoach-parent.md as the persistent parent goal. Deliver /dancecoach/n/ in integer order starting at 0. Keep /dancemotion/ as it is. Track evidence for each child milestone and keep the parent open through the integrated real-room rehearsal.

Read the [parent plan](../plans/dancecoach-parent.md) and [milestone log](../plans/dancecoach-status.md). Recheck current files, published evidence and any live jobs before resuming. The chat thread and its active-goal runtime state are separate from Git. The recorded goal above lets a new thread pick up the objective.

## Research handoff

The current emphasis is typed motion → simulated dancer → synchronized camera captures with ground truth. Keep the generated target, fitted plan and executed motion separately identifiable. Use qualified synthetic data first, then real capture and professional annotation. The integrated observe, discuss, correct, retry and compare rehearsal remains open.

The small-rig knee-dip opening has a reproducible 600 ms CPU comparison. Baseline peak error is 25.226 mm. Pelvis and head feedback gives 15.775 mm with both soles loaded throughout. The 10 mm acceptance target remains open. Test across the baseline and large rigs and across complete independent motions before admitting a controller change to training. This short replay is a contributor exercise and a regression fixture.

## Recovery scope

The public clone supplies the shared source, plans, checkpoints and selected public fixtures. A full working-directory recovery also needs the owner's private snapshot for uncommitted edits, ignored outputs and full-rate experiments. Restore that snapshot into a separate empty directory and verify checksums and Git status. Recover deployment credentials through the owner's separate access process.
